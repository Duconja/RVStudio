"""ReActor INSwapper and optional CelebAMask-HQ compositing."""

import os
from .quality import Restore, boost, finish
from .performance import Cache, Track, Stats
import sys

from threading import Lock
from types import SimpleNamespace
import cv2
import numpy as np
import folder_paths
from .paths import find_reactor


from .expressions import Masks, Balanced


def composite(frame, swapped, face, points, masks, method, strength, cfg, stats):
    matrix, _ = cv2.estimateAffinePartial2D(
        np.asarray(face.kps, np.float32), points * 2
    )
    if matrix is None or not np.isfinite(matrix).all():
        return frame, False, None
    original = cv2.warpAffine(frame, matrix, (256, 256))
    with stats.stage("mask"):
        alpha, inner, eyes, visible = masks(original)
    erode = int(cfg.get("erode", 0))
    if erode:
        alpha = cv2.erode(alpha, np.ones((erode * 2 + 1,) * 2, np.uint8))
    feather = float(cfg.get("feather", 0))
    if feather:
        alpha = np.minimum(visible, cv2.GaussianBlur(alpha, (0, 0), feather))
    alpha *= float(cfg.get("opacity", 1))
    if not np.any(alpha > 0.05):
        return frame, True, None
    # Transform only the change introduced by the expression pass. Retain
    # native-resolution ReActor details and untouched background outside it.
    delta = None
    if method is not None and strength > 0:
        base = cv2.warpAffine(swapped, matrix, (256, 256))
        with stats.stage("expression"):
            adapted = method(original, base, strength)
        delta = adapted.astype(np.float32) - base
        if not isinstance(method, Balanced):
            delta *= min(1.0, strength * 1.25)
        alpha *= 1 - np.clip(
            strength * (cfg.get("mouth", 0.95) * inner + cfg.get("eyes", 0.34) * eyes),
            0,
            1,
        )
    inv = cv2.invertAffineTransform(matrix)
    corners = cv2.transform(np.float32([[[0, 0], [256, 0], [256, 256], [0, 256]]]), inv)
    x, y, w, h = cv2.boundingRect(corners)
    left, top = max(x, 0), max(y, 0)
    right, bottom = min(x + w, frame.shape[1]), min(y + h, frame.shape[0])
    if right <= left or bottom <= top:
        return frame, False, None
    inv[:, 2] -= (left, top)
    size = (right - left, bottom - top)
    a = cv2.warpAffine(alpha, inv, size).clip(0, 1)
    roi = np.s_[top:bottom, left:right]
    result = swapped[roi].astype(np.float32)
    if delta is not None:
        result += cv2.warpAffine(delta, inv, size)
    result = finish(frame[roi], result, a, cfg)
    frame[roi] = (
        np.clip(frame[roi] + (result - frame[roi]) * a[..., None], 0, 255)
        .round()
        .astype(np.uint8)
    )
    return (
        frame,
        True,
        (
            roi,
            a,
            cv2.warpAffine(1 - visible, inv, size)
            if cfg.get("preview") == "frame"
            else None,
        ),
    )


def largest(faces):
    return max(faces, key=lambda f: np.prod(f.bbox[2:4] - f.bbox[:2]), default=None)


def prepare(
    source_image,
    face_model,
    mode="Balanced",
    strength=0.8,
    occlusion="Hybrid",
    cfg=None,
    stats=None,
    anchor=None,
):
    cfg = cfg or {}
    stats = stats or Stats()
    if source_image is None and face_model is None:
        raise ValueError("Connect source_image or ReActor FACE_MODEL.")
    path = find_reactor()
    if path not in sys.path:
        sys.path.insert(0, path)
    from scripts import reactor_swapper as reactor
    from reactor_core.inswap import ARCFACE_STD_POINTS
    from pathlib import Path

    root = Path(folder_paths.models_dir)
    weights = Path(
        os.getenv("RV_INSWAPPER", str(root / "insightface" / "inswapper_128.onnx"))
    )
    if not weights.is_file():
        raise FileNotFoundError(
            f"Install ReActor INSwapper at {weights} or set RV_INSWAPPER."
        )
    if face_model is None:
        rgb = source_image[0, ..., :3].detach().cpu().numpy()
        bgr = cv2.cvtColor(
            np.clip(rgb * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR
        )
        face_model = largest(reactor.analyze_faces(bgr))
    if face_model is None or getattr(face_model, "normed_embedding", None) is None:
        raise ValueError(
            "No usable source face. Check the image or ReActor FACE_MODEL."
        )
    swapper = reactor.getFaceSwapModel(str(weights))
    analysis = reactor.getAnalysisModel()
    detector = getattr(analysis, "models", {}).get("detection")
    if detector is not None and detector.__class__.__module__.startswith(
        "reactor_core"
    ):

        def target(img):
            for size in (640, 320):
                boxes, keys = detector.detect(img, input_size=(size, size))
                if len(boxes) and keys is not None:
                    i = np.prod(boxes[:, 2:4] - boxes[:, :2], axis=1).argmax()
                    return SimpleNamespace(kps=keys[i], bbox=boxes[i, :4])
            return None
    else:

        def target(img):
            return largest(analysis.get(img))

    print(f"[RV] Expression {mode} | strength {strength} | occlusion {occlusion}")
    masks = Masks(root, occlusion == "Hybrid")
    method = None
    if strength > 0 and mode == "LivePortrait":
        from .portrait import Portrait

        method = Portrait(root)
    elif strength > 0 and mode == "Balanced":
        method = Balanced(root)
    points = np.array(ARCFACE_STD_POINTS, dtype=np.float32, copy=True)
    points[:, 0] += 8
    # DirectML sessions disallow concurrent Run calls. Keep independent stages separate.
    det_lock, swap_lock = Lock(), Lock()
    providers = getattr(reactor, "providers", [])
    serial = any("Dml" in str(p) or "Tensorrt" in str(p) for p in providers)
    print("[RV] ReActor providers:", providers)

    restore = Restore(root, cfg.get("restore", "Off"))
    factor = int(cfg.get("boost", 128))
    # Keep detection and mask data independent of the reference identity.
    det_files = sorted((root / "insightface" / "models" / "buffalo_l").glob("*.onnx"))
    version = [(f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in det_files]
    cache = Cache(
        f"RV13.1|{version}|{masks.version}|{masks.standard}|{occlusion}|{type(detector)}",
        stats,
        cfg.get("cache", True),
    )
    locked = None
    if anchor is not None:
        x, y = cfg["lock"][:2]
        px, py = x * anchor.shape[1], y * anchor.shape[0]
        candidates = [
            f
            for f in analysis.get(anchor)
            if f.bbox[0] <= px <= f.bbox[2] and f.bbox[1] <= py <= f.bbox[3]
        ]
        if not candidates:
            raise ValueError(
                "No face at lock point. Click inside a visible face or unlock."
            )
        locked = candidates[0].normed_embedding
        if locked is None:
            raise ValueError("ReActor recognition model unavailable.")

    def detect(img):
        with stats.stage("detect"):
            if locked is not None:
                with det_lock:
                    faces = analysis.get(img)
                scores = [
                    (float(np.dot(f.normed_embedding, locked)), i)
                    for i, f in enumerate(faces)
                    if f.normed_embedding is not None
                ]
                score, i = max(scores, default=(-1, 0))
                return np.float32(faces[i].kps) if score >= 0.40 else None

            def calculate():
                if serial or detector is None:
                    with det_lock:
                        face = target(img)
                else:
                    face = target(img)
                return b"" if face is None else np.float32(face.kps).tobytes()

            data = cache.get("detect", img, calculate)
            return (
                np.frombuffer(data, np.float32).reshape(5, 2).copy() if data else None
            )

    def cached_masks(crop):
        def calculate():
            return np.rint(np.stack(masks(crop)) * 255).astype(np.uint8).tobytes()

        data = cache.get("mask", crop, calculate)
        return (
            np.frombuffer(data, np.uint8).reshape(4, 256, 256).astype(np.float32) / 255
        )

    def process(item):
        img, kps = item if isinstance(item, tuple) else (item, detect(item))
        if kps is None:
            return img, False, None
        face = SimpleNamespace(kps=kps)
        raw = img.copy()

        def run():
            if factor > 128:
                return boost(swapper, raw, face, face_model, points, factor)
            return swapper.get(raw, face, face_model)

        with stats.stage("swap"):
            if serial:
                with swap_lock:
                    result = run()
            else:
                result = run()
        if cfg.get("restore", "Off") != "Off":
            with stats.stage("restore"):
                result = restore(result, kps, cfg.get("visibility", 0.4))
        with stats.stage("composite_inclusive"):
            return composite(
                img, result, face, points, cached_masks, method, strength, cfg, stats
            )

    if cfg.get("tracking") and locked is None:
        process.plan = Track(detect)
    process.close = cache.close
    return process
