"""Bounded CPU preparation, grouped inference and ordered compositing."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
import cv2
import numpy as np
from .accelerator import Batches, Swapper
from .expressions import Balanced
from .quality import boost


def back(frame, face, matrix, boosted, stats=None):
    inv = cv2.invertAffineTransform(matrix)
    h, w = frame.shape[:2]
    result = frame.copy()
    if boosted:
        side = face.shape[0]
        pts = cv2.transform(
            np.float32([[[0, 0], [side, 0], [side, side], [0, side]]]), inv
        )
        x, y, dx, dy = cv2.boundingRect(pts)
        x0, y0 = max(0, x - 2), max(0, y - 2)
        x1, y1 = min(w, x + dx + 2), min(h, y + dy + 2)
        if x1 > x0 and y1 > y0:
            inv[:, 2] -= (x0, y0)
            cv2.warpAffine(
                face,
                inv,
                (x1 - x0, y1 - y0),
                dst=result[y0:y1, x0:x1],
                borderMode=cv2.BORDER_TRANSPARENT,
            )
        return result
    # Match ReActor's eroded tile boundary, without full-frame float scratch images.
    corners = cv2.transform(np.float32([[[0, 0], [128, 0], [128, 128], [0, 128]]]), inv)
    x, y, dx, dy = cv2.boundingRect(corners)
    pad = max(24, int(max(dx, dy) * 0.15))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + dx + pad), min(h, y + dy + pad)
    if x1 <= x0 or y1 <= y0:
        return result
    inv[:, 2] -= (x0, y0)
    size = x1 - x0, y1 - y0
    tile = cv2.warpAffine(face, inv, size)
    alpha = cv2.warpAffine(np.full((128, 128), 255, np.float32), inv, size)
    alpha[alpha > 20] = 255
    _, _, mw, mh = cv2.boundingRect((alpha == 255).astype(np.uint8))
    span = int(np.sqrt(max(0, mw - 1) * max(0, mh - 1)))
    k = max(span // 10, 10)
    alpha = cv2.erode(alpha, np.ones((k, k), np.uint8))
    k = max(span // 20, 5) * 2 + 1
    with stats.stage("paste_blur") if stats else nullcontext():
        if k >= 81 and alpha.size >= 800000:
            g = cv2.getGaussianKernel(k, 0, cv2.CV_32F)
            a = cv2.filter2D(alpha, -1, g @ g.T)
            np.clip(a, 0, 255, out=a)
        else:
            a = cv2.GaussianBlur(alpha, (k, k), 0)
    roi = result[y0:y1, x0:x1]
    a /= 255
    weights = cv2.merge((a, a, a))
    fg = cv2.multiply(weights, tile, dtype=cv2.CV_32F)
    cv2.subtract((1.0, 1.0, 1.0, 0.0), weights, dst=weights)
    cv2.multiply(weights, roi, dst=weights, dtype=cv2.CV_32F)
    cv2.add(fg, weights, dst=fg)
    np.clip(fg, 0, 255, out=fg)
    roi[:] = fg
    return result


class BatchEngine:
    def __init__(
        self,
        model,
        identity,
        path,
        points,
        restore,
        masks,
        method,
        strength,
        cache,
        history,
        cfg,
        stats,
        detect,
        blend,
    ):
        self.model, self.identity, self.points = model, identity, points
        self.restore, self.masks, self.method = restore, masks, method
        self.strength, self.cache, self.history = strength, cache, history
        self.cfg, self.stats, self.detect, self.blend = cfg, stats, detect, blend
        self.runner = Batches(cfg, stats)
        self.size = int(cfg.get("boost", 128))
        self.swap = None
        if (
            hasattr(model, "emap")
            and getattr(model, "input_size", (0,))[0] == 128
            and hasattr(model, "session")
        ):
            self.swap = Swapper(model, identity, path, self.runner)
        else:
            print(
                "[RV] ReActor wrapper only, single swaps, other models remain grouped"
            )
            self.runner.limits["swap"] = 1
        self.direct = bool(self.swap and cfg.get("direct", False))
        self.stats.flags["single_paste"] = self.direct
        self.index = self.grace = 0

    def prepare(self, frames):
        rows = []
        for raw in frames:
            image, token = raw if isinstance(raw, tuple) else (raw, None)
            kps = self.detect(image, token) if token is not None else self.detect(image)
            r = SimpleNamespace(frame=image, kps=kps, valid=False)
            rows.append(r)
            if r.kps is None:
                continue
            with self.stats.stage("align"):

                def matrix(scale):
                    m, _ = cv2.estimateAffinePartial2D(r.kps, self.points * scale)
                    return m

                r.m = matrix(2)
                r.sm = (
                    r.m
                    if self.size == 256 or r.m is None
                    else r.m * (self.size / 256)
                    if self.direct
                    else matrix(self.size // 128)
                )
                if any(m is None or not np.isfinite(m).all() for m in (r.m, r.sm)):
                    continue
                r.original = (
                    cv2.warpAffine(image, r.m, (256, 256))
                    if self.size == 256 or self.masks.net or self.method or self.history
                    else None
                )
                r.crop = (
                    r.original
                    if self.size == 256
                    else cv2.warpAffine(image, r.sm, (self.size, self.size))
                )
                r.valid = True
        return rows

    def needs_lips(self, r):
        if not self.cfg.get("smart_dual", False):
            return True
        _, inner, _, visible, lips = r.parsed
        zone = np.s_[145:220, 75:181]
        delta = np.abs(r.candidate[zone].astype(np.float32) - r.original[zone]).mean()
        if (
            inner[zone].sum() > 60
            or (visible[zone] < 0.8).sum() > 20
            or lips.sum() < 60
            or delta > 24
        ):
            self.grace = 3
        self.index += 1
        self.grace = max(0, self.grace - 1)
        return self.grace > 0 or self.index % 4 == 1

    def infer(self, rows):
        active = [r for r in rows if r.valid]
        if not active:
            return rows
        with self.stats.stage("swap"):
            if self.swap:
                faces = self.swap.swap([r.crop for r in active], self.size // 128)
                with self.stats.stage("swap_paste"):
                    for r, face in zip(active, faces):
                        if self.direct:
                            r.swapped = face
                            r.local = cv2.transform(r.kps[None], r.sm)[0]
                            continue
                        r.swapped = back(
                            r.frame, face, r.sm, self.size > 128, self.stats
                        )
                del faces
            else:
                for r in active:
                    if self.size > 128:
                        r.swapped = boost(
                            self.model,
                            r.frame.copy(),
                            r,
                            self.identity,
                            self.points,
                            self.size,
                        )
                    else:
                        r.swapped = self.model.get(r.frame.copy(), r, self.identity)
        if self.cfg.get("restore", "Off") != "Off" and self.cfg.get("visibility", 0.4):
            with self.stats.stage("restore"):
                restored = self.restore.many(
                    [r.swapped for r in active],
                    [r.local if self.direct else r.kps for r in active],
                    self.cfg.get("visibility", 0.4),
                    self.runner,
                    self.stats,
                    source_points=[r.kps for r in active],
                    retain_detail=self.direct and self.cfg.get("photo_detail", False),
                )
                for r, image in zip(active, restored):
                    r.swapped = image
        originals = [r.original for r in active]

        dual = self.masks.opt["dual"] and self.masks.opt["protection"] != "Normal"
        joint = dual and not self.cfg.get("smart_dual", False)
        for r in active:
            r.delta = None
            if self.method or dual:
                if self.direct:
                    r.candidate = (
                        r.swapped
                        if r.swapped.shape[0] == 256
                        else cv2.resize(
                            r.swapped,
                            (256, 256),
                            interpolation=cv2.INTER_AREA
                            if r.swapped.shape[0] > 256
                            else cv2.INTER_LINEAR,
                        )
                    )
                else:
                    r.candidate = cv2.warpAffine(r.swapped, r.m, (256, 256))
        if self.method:
            from .detection import aligned_mesh

            with self.stats.stage("expression"):
                extra = (
                    {"known": [aligned_mesh(r.kps, r.m) for r in active]}
                    if isinstance(self.method, Balanced)
                    else {}
                )
                adapted = self.method.batch(
                    originals,
                    [r.candidate for r in active],
                    self.strength,
                    self.runner,
                    **extra,
                )
                for r, a in zip(active, adapted):
                    r.delta = a.astype(np.float32) - r.candidate
                    if not isinstance(self.method, Balanced):
                        r.delta *= min(1.0, self.strength * 1.25)
                    if dual and isinstance(self.method, Balanced):
                        r.candidate = a
                    elif dual:
                        r.candidate = np.clip(r.candidate + r.delta, 0, 255).astype(
                            np.uint8
                        )
        with self.stats.stage("mask"):
            parsed, generated = self.masks.analyze(
                self.cache,
                originals,
                self.runner,
                [r.candidate for r in active] if joint else (),
            )
            self.stats.flags["gpu_mask_reduction"] = bool(self.masks.device)
            self.stats.flags["joint_parse"] = joint
            for i, r in enumerate(active):
                r.parsed = parsed[i]
                r.generated = generated[i] if joint else r.parsed[-1]
        if dual and not joint:
            required = [r for r in active if self.needs_lips(r)]
            with self.stats.stage("dual_parse"):
                lips = self.cache.many(
                    "lips",
                    [r.candidate for r in required],
                    lambda items: self.masks.many(items, self.runner, True),
                    (256, 256),
                )
                for r, lip in zip(required, lips):
                    r.generated = lip
            self.stats.counts["smart_skips"] += len(active) - len(required)
        return rows

    def finish(self, r):
        if not r.valid:
            if self.history:
                self.history.reset()
            return r.frame, False, None
        with self.stats.stage("finish"):
            result = self.blend(
                r.frame,
                r.swapped,
                r,
                r.m,
                r.original,
                r.parsed,
                r.delta,
                r.generated,
                self.strength,
                self.cfg,
                self.stats,
                self.masks.opt,
                self.history,
                direct=self.direct,
            )
            return result() if callable(result) else result


def grouped(frames, engine, check, pixels):
    # Only the producer touches PyAV. Repeat timestamps share one finalized frame.
    frames = iter(frames)
    stats = getattr(engine, "stats", None)
    last = None
    limit = engine.cfg["batch_size"]

    def prepare():
        nonlocal last, limit
        images = []
        slots = []
        while len(slots) < limit:
            check()
            f = next(frames, None)
            if f is None:
                break
            if f is not last:
                last = f
                raw = pixels(f)
                images.append(raw)
                if len(images) == 1:
                    # Reserve space for three groups, decoded frames and swapped copies.
                    limit = min(
                        limit,
                        max(
                            1,
                            (768 << 20)
                            // (9 * (raw[0] if isinstance(raw, tuple) else raw).nbytes),
                        ),
                    )
                    engine.cfg["effective_batch"] = limit
                slots.append(True)
            else:
                slots.append(False)
        if not slots:
            return [], []
        with stats.stage("prepare_group") if stats else nullcontext():
            return engine.prepare(images), slots

    # Stage a single successor at each boundary to cap memory and preserve order.
    with (
        ThreadPoolExecutor(1, thread_name_prefix="rv-pre") as cpu,
        ThreadPoolExecutor(1, thread_name_prefix="rv-net") as gpu,
    ):

        def dispatch(prepared):
            with stats.stage("inference_wait_for_input") if stats else nullcontext():
                rows, slots = prepared.result()
            if not slots:
                return [], []
            if stats:
                stats.batch("frame_group", len(rows))
            with stats.stage("infer_group") if stats else nullcontext():
                return engine.infer(rows), slots

        pending = gpu.submit(dispatch, cpu.submit(prepare))
        ahead = cpu.submit(prepare)
        result = None
        while True:
            with stats.stage("consumer_wait") if stats else nullcontext():
                rows, slots = pending.result()
            if not slots:
                break
            pending = gpu.submit(dispatch, ahead)
            ahead = cpu.submit(prepare)
            items = iter(rows)
            for unique in slots:
                check()
                if unique:
                    result = engine.finish(next(items))
                yield result
            del rows, items
