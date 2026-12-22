import os
from functools import lru_cache
import cv2
import numpy as np
from .assets import bisenet, ensure, BIS, digest


def _load_session(path, mtime, cuda):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    if cuda and "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(
            0,
            (
                "CUDAExecutionProvider",
                {
                    "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "HEURISTIC",
                },
            ),
        )
    try:
        model = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
    except Exception:
        if len(providers) == 1:
            raise
        model = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
    return model


# Separate caches let a restoration change keep the active mask networks.
sessions = {
    role: lru_cache(maxsize=1)(_load_session)
    for role in ("bisenet", "xseg", "mesh", "restore")
}


class Network:
    def __init__(self, path, cuda=True, outputs=1, role="bisenet"):
        self.model = sessions[role](
            path, path.stat().st_mtime_ns, cuda and os.getenv("RV_MASK_CPU") != "1"
        )
        self.outputs = [o.name for o in self.model.get_outputs()[:outputs]]
        self.inp = self.model.get_inputs()[0]
        print("[RV]", path.name, self.model.get_providers()[0])

    def run(self, x):
        return self.model.run(
            self.outputs, {self.inp.name: np.ascontiguousarray(x, dtype=np.float32)}
        )


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


@lru_cache(maxsize=8)
def model_digest(path, mtime, size):
    return digest(path)


class BasicMasks:
    net = xseg = device = None
    version = "ellipse"
    standard = True

    def __init__(self, opt):
        self.opt = opt
        z = np.zeros((256, 256), np.float32)
        oval = z.copy()
        cv2.ellipse(oval, (128, 133), (84, 104), 0, 0, 360, 1, -1)
        self.planes = (blur(oval, 7 + opt["edge"]), z, z, np.ones_like(z), z)

    def analyze(self, cache, crops, runner=None, generated=()):
        return [self.planes] * len(crops), []


class Masks:
    def __init__(self, root, hybrid, opt, gpu=False):
        self.opt = opt
        path = bisenet(root)
        self.version = model_digest(path, path.stat().st_mtime_ns, path.stat().st_size)
        self.net = Network(path)
        self.device = None
        if gpu:
            from .accelerator import Transfers, cuda_device

            self.transfer = Transfers()
            self.device = cuda_device(self.net.model)
        self.xseg = (
            Network(ensure(root, "face_parsing/xseg_1.onnx"), role="xseg")
            if hybrid
            else None
        )
        layout = os.getenv("RV_LABELS", "standard").lower()
        if layout not in ("standard", "legacy"):
            raise ValueError("RV_LABELS must be standard or legacy")
        if self.version == BIS:
            layout = "standard"
        else:
            print("[RV] Unverified BiSeNet layout. Check the label map in README.")
        print("[RV] BiSeNet labels:", layout)
        self.standard = layout == "standard"
        self.keep = (
            [1, 2, 3, 4, 5, 10, 11, 12, 13]
            if self.standard
            else [1, 2, 4, 5, 6, 7, 10, 11, 12]
        )
        self.inner = 11 if self.standard else 10
        self.size = tuple(
            n if isinstance(n, int) and n > 0 else 512
            for n in self.net.inp.shape[2:][::-1]
        )
        self.kernel = np.ones((3, 3), np.uint8)

    def input(self, crop):
        rgb = cv2.resize(crop, self.size)[:, :, ::-1].astype(np.float32) / 255
        rgb -= np.float32([0.485, 0.456, 0.406])
        rgb /= np.float32([0.229, 0.224, 0.225])
        return rgb.transpose(2, 0, 1)

    def parse(self, crop, mouth_only=False):
        out = self.net.run(self.input(crop)[None])[0]
        if out.ndim != 4 or out.shape[1] != 19:
            raise ValueError(f"Expected BiSeNet [1,19,H,W], received {out.shape}")
        return self.regions(out[0], mouth_only)

    def regions(self, logits, mouth_only):
        logits = logits.astype(np.float32, copy=False)

        def resize(x):
            return cv2.resize(x, (256, 256), interpolation=cv2.INTER_AREA)

        if self.opt["soft"]:
            # Accept both logits and exports with an embedded softmax.
            if (
                logits.min() < 0
                or logits.max() > 1
                or not np.allclose(logits.sum(0), 1, atol=0.001)
            ):
                logits = np.exp(logits - logits.max(0))
                logits /= logits.sum(0)

            def region(ids):
                return resize(sum(logits[i] for i in ids)).clip(0, 1)
        else:
            labels = logits.argmax(0).astype(np.uint8)

            def region(ids):
                return resize(np.isin(labels, ids).astype(np.float32))

        lips = region([self.inner, self.inner + 1, self.inner + 2])
        # Restrict false mouth detections to the lower aligned face.
        lips[:116] = 0
        if mouth_only:
            return lips
        return np.stack((region(self.keep), region([self.inner]), region([4, 5]), lips))

    def gpu_regions(self, crops, mouth_only):
        from .accelerator import bound
        import torch
        import torch.nn.functional as F

        device = self.device
        x = self.transfer.upload(np.stack(crops), device)
        x = x.permute(0, 3, 1, 2).flip(1).float()
        x = (
            F.interpolate(x, self.size[::-1], mode="bilinear", align_corners=False)
            .round_()
            .div_(255)
        )
        if not hasattr(self, "norm"):
            self.norm = [
                torch.tensor(v, device=device).view(1, 3, 1, 1)
                for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
            ]
        x = x.sub_(self.norm[0]).div_(self.norm[1]).contiguous()
        logits = bound(
            self.net.model,
            {self.net.inp.name: x},
            self.net.model.get_outputs()[0].name,
            (len(crops), 19, *self.size[::-1]),
        )
        if self.opt["soft"]:
            if not hasattr(self, "probabilities"):
                self.probabilities = bool(
                    (logits.min() >= 0)
                    & (logits.max() <= 1)
                    & ((logits.sum(1) - 1).abs().max() < 0.001)
                )
            probs = logits if self.probabilities else logits.softmax(1)

            def region(ids):
                return sum(probs[:, i] for i in ids).clamp_(0, 1)
        else:
            labels = logits.argmax(1)

            def region(ids):
                return sum((labels == i).float() for i in ids)

        planes = [region([self.inner, self.inner + 1, self.inner + 2])]
        if not mouth_only:
            planes.extend([region(self.keep), region([self.inner]), region([4, 5])])
        small = F.interpolate(torch.stack(planes, 1), (256, 256), mode="area")
        small[:, 0, :116] = 0
        data = (
            self.transfer.download(small.mul_(255).round_().byte()).astype(np.float32)
            / 255
        )
        return [row[0] if mouth_only else row[[1, 2, 3, 0]] for row in data]

    def raw(self, crops, runner, mouth_only=False):
        from .accelerator import oom

        def parse_group(group):
            if self.device:
                try:
                    return self.gpu_regions(group, mouth_only)
                except Exception as exc:
                    if oom(exc) and len(group) > 1:
                        raise
                    print("[RV] Mask GPU reduction unavailable", str(exc)[:180])
                    self.device = None
            batch = np.stack([self.input(c) for c in group])
            raw = self.net.run(batch)[0]
            if raw.shape[:2] != (len(group), 19):
                raise ValueError("BiSeNet batch mismatch")
            return [self.regions(r, mouth_only) for r in raw]

        return (
            runner.map("parse", crops, parse_group)
            if runner
            else [self.parse(c, mouth_only) for c in crops]
        )

    def analyze(self, cache, crops, runner=None, generated=()):
        # Store class planes before edge tuning. XSeg only sees original faces.
        requests = [("mask", c, (4, 256, 256)) for c in crops] + [
            ("lips", c, (256, 256)) for c in generated
        ]

        def compute(missing):
            only_lips = all(kind == "lips" for kind, _, _ in missing)
            planes = self.raw([img for _, img, _ in missing], runner, only_lips)
            return [
                p[-1] if kind == "lips" and not only_lips else p
                for (kind, _, _), p in zip(missing, planes)
            ]

        parsed = cache.planes(requests, compute) if cache else compute(requests)

        def visibility(items):
            def run(group):
                data = self.xseg.run(np.stack(group).astype(np.float32) / 255)[0]
                return data.reshape(len(group), 256, 256)

            return (
                runner.map("xseg", items, run)
                if runner
                else [run([c])[0] for c in items]
            )

        vis = [None] * len(crops)
        if self.xseg:
            vis = (
                cache.many("xseg", crops, visibility, (256, 256))
                if cache
                else visibility(crops)
            )
        return [
            self.combine(self.finish_skin(*p), v) for p, v in zip(parsed, vis)
        ], parsed[len(crops) :]

    def many(self, crops, runner, mouth_only=False):
        if mouth_only:
            return self.raw(crops, runner, True)
        return [np.stack(p) for p in self.analyze(None, crops, runner)[0]]

    def finish_skin(self, skin, inner, eyes, lips):
        if self.opt["soft"]:
            skin = np.clip((skin - 0.08) / 0.82, 0, 1)
        alpha = cv2.erode(skin, self.kernel)
        edge = self.opt["edge"]
        if edge:
            distance = cv2.distanceTransform(
                (alpha > 0.45).astype(np.uint8), cv2.DIST_L2, 3
            )
            alpha = blur(alpha, 1.0) * np.clip((distance + 0.5) / edge, 0, 1)
        return alpha, blur(inner, 1.5), blur(eyes, 1.5), lips

    def __call__(self, crop):
        parsed = self.finish_skin(*self.parse(crop))
        visibility = (
            self.xseg.run(crop[None].astype(np.float32) / 255)[0].squeeze()
            if self.xseg
            else None
        )
        return self.combine(parsed, visibility)

    def combine(self, parsed, visibility):
        alpha, inner, eyes, lips = parsed
        if visibility is not None:
            if visibility.shape != (256, 256):
                raise ValueError("Expected XSeg 256x256")
            visible = np.clip(
                (visibility - (0.30 + 0.2 * self.opt["sensitivity"])) / 0.45, 0, 1
            )
            visibility = np.minimum(visible, blur(cv2.erode(visible, self.kernel), 2.0))
            alpha *= visibility
        else:
            visibility = np.ones_like(alpha)
        # Fade at the crop boundary, also when a face extends outside the image.
        edge = np.minimum(np.arange(256), np.arange(255, -1, -1)).astype(np.float32)
        alpha *= np.clip(np.minimum(edge[:, None], edge[None, :]) / 10, 0, 1)
        return alpha.clip(0, 1), inner, eyes, visibility, lips


# Corresponding MediaPipe mesh points, sampled around lids, brows and lips.
GROUPS = (
    [33, 160, 158, 133, 153, 144],
    [362, 385, 387, 263, 373, 380],
    [70, 63, 105, 66, 107],
    [336, 296, 334, 293, 300],
    [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91, 13, 14, 78, 308],
)
XY = np.stack(np.meshgrid(np.arange(256), np.arange(256)), axis=-1).astype(np.float32)


class Balanced:
    def __init__(self, root, gpu=False):
        self.mesh = Network(ensure(root, "rvstudio/mesh.onnx"), gpu, 2, role="mesh")

    cache = None

    def batch(self, originals, swaps, strength, runner, known=None):
        def points(group):
            pts, conf = self.mesh.run(
                np.stack(group)[:, :, :, ::-1].astype(np.float32) / 255
            )
            return [
                xy if c >= 0 and np.isfinite(xy).all() else None
                for xy, c in zip(
                    pts.reshape(len(group), 478, 3)[:, :, :2], conf.reshape(len(group))
                )
            ]

        n = len(originals)
        xy = list(known) if known is not None else [None] * n
        jobs = []
        for i, crop in enumerate(originals):
            if xy[i] is not None:
                if self.cache:
                    self.cache.stats.counts["mesh_reused"] += 1
                continue
            key, value = self.cache.lookup("mesh", crop) if self.cache else (None, None)
            if value is None:
                jobs.append((i, key))
            elif value:
                xy[i] = np.frombuffer(value, np.float32).reshape(478, 2)
        items = [originals[i] for i, _ in jobs] + swaps
        found = (
            runner.map("mesh", items, points)
            if runner
            else [self.points(c) for c in items]
        )
        for (i, key), a in zip(jobs, found):
            xy[i] = a
            if key is not None:
                self.cache.store(
                    key,
                    a.astype(np.float32, copy=False).tobytes()
                    if a is not None
                    else b"",
                )
        return [
            self.warp(a, b, s, strength)
            for a, b, s in zip(xy, found[len(jobs) :], swaps)
        ]

    def points(self, crop):
        pts, confidence, *_ = self.mesh.run(
            crop[None, :, :, ::-1].astype(np.float32) / 255
        )
        xy = pts.reshape(478, 3)[:, :2]
        if confidence.item() < 0 or not np.isfinite(xy).all():
            return None
        return xy

    def __call__(self, original, swapped, strength):
        a, b = self.points(original), self.points(swapped)
        return self.warp(a, b, swapped, strength)

    def warp(self, a, b, swapped, strength):
        if a is None or b is None:
            return swapped
        # Separate nearby upper/lower contours with small kernels. Anchor the
        # displacement locally so differences in identity do not move the head.
        field = np.zeros((256, 256, 3), np.float32)
        for group in GROUPS:
            shifts = b[group] - a[group]
            if np.max(np.linalg.norm(shifts, axis=1)) > 24:
                continue
            shifts -= 0.45 * shifts.mean(0)
            for pt, shift in zip(a[group], shifts):
                x, y = np.rint(pt).astype(int)
                if 0 <= x < 256 and 0 <= y < 256:
                    field[y, x, :2] += shift.clip(-10, 10)
                    field[y, x, 2] += 1
        smooth = blur(field, 4.0)
        offsets = smooth[:, :, :2] / (smooth[:, :, 2:] + 0.0018)
        mapping = XY + offsets * strength
        return cv2.remap(
            swapped, mapping, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
