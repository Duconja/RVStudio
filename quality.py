from contextlib import nullcontext
import cv2
import numpy as np
from .expressions import Network


def boost(swapper, img, face, source, points, size):
    if not hasattr(swapper, "emap") or swapper.input_size[0] != 128:
        raise ValueError("Pixel Boost requires ReActor INSwapper 128.")
    factor = size // 128
    matrix, _ = cv2.estimateAffinePartial2D(np.float32(face.kps), points * factor)
    if matrix is None:
        return img
    crop = cv2.warpAffine(img, matrix, (size, size))
    dst = np.empty_like(crop)
    vec = source.normed_embedding.reshape(1, -1) @ swapper.emap
    vec = (vec / max(np.linalg.norm(vec), 1e-9)).astype(np.float32)
    for y in range(factor):
        for x in range(factor):
            blob = cv2.dnn.blobFromImage(
                crop[y::factor, x::factor], 1.0 / 255, (128, 128), swapRB=True
            )
            pred = swapper.session.run(
                swapper.output_names,
                {swapper.input_names[0]: blob, swapper.input_names[1]: vec},
            )[0]
            dst[y::factor, x::factor] = np.clip(
                pred[0].transpose(1, 2, 0)[:, :, ::-1] * 255, 0, 255
            )
    return cv2.warpAffine(
        dst,
        cv2.invertAffineTransform(matrix),
        (img.shape[1], img.shape[0]),
        dst=img,
        borderMode=cv2.BORDER_TRANSPARENT,
    )


class Restore:
    def __init__(self, root, choice):
        name = choice.lower().replace(" ", "")
        self.auto = name == "adaptive"
        self.net = None
        self.verified = False
        self.model_name = "local sharpening" if self.auto else name
        if name == "off":
            return
        files = [
            f
            for d in ("facerestore_models", "face_restore", "rvstudio")
            for f in (root / d).glob("*.onnx")
        ]
        choices = ["gfpgan", "gpen512", "codeformer"] if self.auto else [name]
        for option in choices:
            for f in files:
                stem = (
                    f.stem.lower().replace("_", "").replace("-", "").replace("bfr", "")
                )
                if option in stem:
                    self.net = Network(f)
                    self.model_name = option
                    return
        if not self.auto:
            raise FileNotFoundError(
                f"Install {choice} ONNX in models/facerestore_models"
            )
        print("[RV] Adaptive uses local detail enhancement. No compatible ONNX found.")

    def prepare(self, frame, kps):
        span = np.linalg.norm(kps[1] - kps[0])
        if self.auto and span < 36:
            return None
        side = self.net.inp.shape[-1] if self.net else 512
        side = side if isinstance(side, int) else 512
        points = np.float32(
            [
                [192.98, 239.95],
                [318.9, 240.19],
                [256.63, 314.02],
                [201.26, 371.41],
                [313.09, 371.15],
            ]
        ) * (side / 512)
        m, _ = cv2.estimateAffinePartial2D(np.float32(kps), points)
        if m is None:
            return None
        crop = cv2.warpAffine(frame, m, (side, side))
        if (
            self.auto
            and cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()
            > 180
        ):
            return None
        return crop, m

    def predict(self, crops):
        model = self.net.model
        blob = cv2.dnn.blobFromImages(
            crops, 1 / 127.5, crops[0].shape[:2], (127.5,) * 3, swapRB=True
        )
        args = {self.net.inp.name: blob}
        for i in model.get_inputs()[1:]:
            args[i.name] = np.full(
                [n if isinstance(n, int) else 1 for n in i.shape],
                0.65,
                np.float64 if "double" in i.type else np.float32,
            )
        return model.run(self.net.outputs, args)[0]

    def many(self, frames, points, strength, runner=None, stats=None):
        if not strength:
            return frames
        out = list(frames)
        jobs = []
        with stats.stage("restore_prepare") if stats else nullcontext():
            for idx, (frame, kps) in enumerate(zip(frames, points)):
                job = self.prepare(frame, kps)
                if job is not None:
                    jobs.append((idx, *job))
        if stats:
            stats.counts["restore_skips"] += len(frames) - len(jobs)
            stats.counts["restore_faces"] += len(jobs)
        if not jobs:
            return out
        crops = [j[1] for j in jobs]
        with stats.stage("restore_infer") if stats else nullcontext():
            if self.net:

                def run(part):
                    if (
                        len(part) > 1
                        and not self.verified
                        and cv2.norm(part[0], part[1], cv2.NORM_INF) < 4
                    ):
                        # Identical samples cannot rule out broadcasting.
                        stats.flags["restore_validation"] = "indistinguishable inputs"
                        raise ValueError(
                            "Cannot validate restoration on identical crops"
                        )
                    pred = self.predict(part)
                    if len(part) > 1 and not self.verified:
                        from .accelerator import verify_pixels

                        ref = np.concatenate([self.predict([c]) for c in part])
                        verify_pixels(pred, ref, 127.5, stats.flags, "restore")
                        self.verified = True
                        stats.flags["restore_validation"] = "passed"
                    return pred

                if runner:
                    if (
                        isinstance(self.net.inp.shape[0], int)
                        or len(self.net.model.get_inputs()) != 1
                    ):
                        runner.limits["restore"] = 1
                        stats.flags["restore_validation"] = "single only"
                    results = runner.map("restore", crops, run)
                else:
                    results = [run([c])[0] for c in crops]
            else:
                results = [
                    cv2.addWeighted(c, 1.5, cv2.GaussianBlur(c, (0, 0), 1.6), -0.5, 0)
                    for c in crops
                ]
        with stats.stage("restore_paste") if stats else nullcontext():
            for (idx, crop, m), result in zip(jobs, results):
                if self.net:
                    result = np.clip(
                        (result.transpose(1, 2, 0)[:, :, ::-1] + 1) * 127.5, 0, 255
                    ).astype(np.uint8)
                mixed = cv2.addWeighted(crop, 1 - strength, result, strength, 0)
                frame = frames[idx]
                # Only a private swap buffer may be changed in place.
                dst = frame if runner else frame.copy()
                inv = cv2.invertAffineTransform(m)
                h, w = crop.shape[:2]
                corners = np.float32([[[0, 0], [0, h], [w, h], [w, 0]]])
                x, y, bw, bh = cv2.boundingRect(cv2.transform(corners, inv))
                x0, y0 = max(0, x - 2), max(0, y - 2)
                x1, y1 = (
                    min(frame.shape[1], x + bw + 2),
                    min(frame.shape[0], y + bh + 2),
                )
                if x1 > x0 and y1 > y0:
                    inv[:, 2] -= (x0, y0)
                    cv2.warpAffine(
                        mixed,
                        inv,
                        (x1 - x0, y1 - y0),
                        dst=dst[y0:y1, x0:x1],
                        borderMode=cv2.BORDER_TRANSPARENT,
                    )
                out[idx] = dst
        return out

    def __call__(self, frame, kps, strength, stats=None):
        return self.many([frame], [kps], strength, stats=stats)[0]


def finish(source, result, alpha, config, stats=None):
    color = float(config.get("color", 0))
    texture = float(config.get("texture", 0))
    if not color and not texture:
        return result
    original = source.astype(np.float32)
    with stats.stage("color") if stats and color else nullcontext():
        if color:
            small = cv2.resize(alpha, (128, 128)) > 0.7
            if small.sum() > 40:
                a = cv2.resize(original, (128, 128))[small]
                b = cv2.resize(result, (128, 128))[small]
                gain = np.clip(a.std(0) / (b.std(0) + 0.001), 0.8, 1.2)
                # Equivalent affine correction. Avoid multiple full-size float64 temporaries.
                scale = gain - 1
                bias = a.mean(0) - b.mean(0) * gain
                correction = cv2.transform(
                    result, np.column_stack((np.diag(scale), bias)).astype(np.float32)
                )
                np.clip(correction, -35, 35, out=correction)
                correction *= color
                result += correction
    with stats.stage("texture") if stats and texture else nullcontext():
        if texture:
            fine = original - cv2.GaussianBlur(original, (0, 0), 1.35)
            result += texture * fine.clip(-12, 12)
    return result
