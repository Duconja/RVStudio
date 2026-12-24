"""ReActor INSwapper and optional CelebAMask-HQ compositing."""

import os
from contextlib import nullcontext
from .detection import Refiner, DEFAULTS, configure, aligned_mesh
from .quality import Restore, boost, finish
from .performance import Cache, Track, Stats
import sys

from threading import Lock
from weakref import proxy
from types import SimpleNamespace
import cv2
import numpy as np
import folder_paths
from .paths import find_reactor


from .expressions import Masks, Balanced, BasicMasks, sessions
from .stability import settings, mouth_guard, History


def composite(
    frame,
    swapped,
    face,
    points,
    masks,
    method,
    strength,
    cfg,
    stats,
    opt,
    parse_lips,
    history,
):
    matrix, _ = cv2.estimateAffinePartial2D(
        np.asarray(face.kps, np.float32), points * 2
    )
    if matrix is None or not np.isfinite(matrix).all():
        return frame, False, None
    original = cv2.warpAffine(frame, matrix, (256, 256))
    with stats.stage("mask"):
        alpha, inner, eyes, visible, lips = masks(original)
    # Transform only the change introduced by the expression pass. Retain
    # native-resolution ReActor details and untouched background outside it.
    delta = None
    if method is not None and strength > 0:
        base = cv2.warpAffine(swapped, matrix, (256, 256))
        with stats.stage("expression"):
            adapted = (
                method.batch(
                    [original], [base], strength, None, [aligned_mesh(face.kps, matrix)]
                )[0]
                if isinstance(method, Balanced)
                else method(original, base, strength)
            )
        delta = adapted.astype(np.float32) - base
        if not isinstance(method, Balanced):
            delta *= min(1.0, strength * 1.25)
    generated = lips
    if opt["dual"] and opt["protection"] != "Normal":
        with stats.stage("dual_parse"):
            if delta is None:
                candidate = cv2.warpAffine(swapped, matrix, (256, 256))
            else:
                candidate = np.clip(base + delta, 0, 255).astype(np.uint8)
            generated = parse_lips(candidate)
    return blend(
        frame,
        swapped,
        face,
        matrix,
        original,
        (alpha, inner, eyes, visible, lips),
        delta,
        generated,
        strength,
        cfg,
        stats,
        opt,
        history,
    )


def blend(
    frame,
    swapped,
    face,
    matrix,
    original,
    parsed,
    delta,
    generated,
    strength,
    cfg,
    stats,
    opt,
    history,
    direct=False,
):
    alpha, inner, eyes, visible, lips = parsed
    if (
        history is None
        and delta is None
        and opt["protection"] == "Normal"
        and not cfg.get("erode")
        and not cfg.get("feather")
    ):
        # All parser variants already include the visibility cap.
        opacity = float(cfg.get("opacity", 1))
        return paste(
            frame,
            swapped,
            matrix,
            None,
            alpha if opacity == 1 else alpha * opacity,
            visible,
            cfg,
            stats,
            direct,
        )
    support = alpha
    erode = int(cfg.get("erode", 0))
    if erode:
        alpha = cv2.erode(alpha, np.ones((erode * 2 + 1,) * 2, np.uint8))
    feather = float(cfg.get("feather", 0))
    if feather:
        alpha = np.minimum(visible, cv2.GaussianBlur(alpha, (0, 0), feather))
    bound = np.minimum(visible, np.minimum(1, support * 3))
    alpha = np.minimum(alpha, bound)
    if delta is not None:
        alpha *= 1 - np.clip(
            strength * (cfg.get("mouth", 0.95) * inner + cfg.get("eyes", 0.34) * eyes),
            0,
            1,
        )
    cap = bound
    if opt["protection"] != "Normal":
        aligned = cv2.transform(face.kps[None], matrix)[0]
        guard = mouth_guard(lips, generated, bound, aligned, opt)
        cap = np.minimum(bound, 1 - guard)
        alpha *= 1 - guard

    def finalize():
        a = alpha
        if history is not None:
            with stats.stage("temporal"):
                a = history.apply(original, face.kps, alpha, cap)
        a = np.minimum(a, cap) * float(cfg.get("opacity", 1))
        return paste(frame, swapped, matrix, delta, a, visible, cfg, stats, direct)

    return finalize if history is not None else finalize()


def paste(frame, swapped, matrix, delta, alpha, visible, cfg, stats=None, direct=False):
    inv = cv2.invertAffineTransform(matrix)
    corners = cv2.transform(np.float32([[[0, 0], [256, 0], [256, 256], [0, 256]]]), inv)
    x, y, w, h = cv2.boundingRect(corners)
    left, top = max(x, 0), max(y, 0)
    right, bottom = min(x + w, frame.shape[1]), min(y + h, frame.shape[0])
    if right <= left or bottom <= top:
        return frame, False, None
    inv[:, 2] -= (left, top)
    size = (right - left, bottom - top)
    with stats.stage("final_warp") if stats else nullcontext():
        a = cv2.warpAffine(alpha, inv, size).clip(0, 1)
        roi = np.s_[top:bottom, left:right]
        if direct:
            transform = inv.copy()
            transform[:, :2] *= 256 / swapped.shape[0]
            result = cv2.warpAffine(
                swapped, transform, size, borderMode=cv2.BORDER_REPLICATE
            ).astype(np.float32)
        else:
            result = swapped[roi].astype(np.float32)
        if delta is not None:
            result += cv2.warpAffine(delta, inv, size)
    result = finish(frame[roi], result, a, cfg, stats)
    with stats.stage("final_blend") if stats else nullcontext():
        original = frame[roi]
        cv2.subtract(result, original, dst=result, dtype=cv2.CV_32F)
        cv2.multiply(result, cv2.merge((a, a, a)), dst=result)
        cv2.add(result, original, dst=result, dtype=cv2.CV_32F)
        np.clip(result, 0, 255, out=result)
        np.rint(result, out=result)
        original[:] = result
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


_active = None


def release_inactive(cfg, mode, occlusion, restore):
    global _active
    import torch

    if not torch.cuda.is_available():
        return
    import gc
    from .accelerator import dynamic_session

    current = {
        "restore": restore if restore != "Off" else None,
        "bisenet": True if occlusion != "Basic" else None,
        "xseg": True if occlusion == "Hybrid" else None,
        "mesh": (
            "gpu"
            if mode == "Balanced"
            and cfg.get("gpu_mesh")
            and cfg.get("processing") == "True Batch"
            else "cpu"
        )
        if mode == "Balanced"
        or (cfg["detection_mode"] != "Legacy" and cfg["refinement"])
        else None,
        "portrait": mode == "LivePortrait",
        "batch": cfg.get("processing") == "True Batch",
    }
    low = torch.cuda.mem_get_info()[0] < cfg.get("reserve", 2048) * 1048576
    if low or current != _active:
        portrait = sys.modules.get(__package__ + ".portrait")
        if portrait and (low or mode != "LivePortrait"):
            portrait.cached.cache_clear()
        if low or cfg.get("processing") != "True Batch":
            dynamic_session.cache_clear()
        for role, pool in sessions.items():
            if (
                low
                or current[role] is None
                or (_active and _active[role] != current[role])
            ):
                pool.cache_clear()
        gc.collect()
        torch.cuda.empty_cache()
        _active = current


def prepare(
    source_image,
    face_model,
    mode="Balanced",
    strength=0.8,
    occlusion="Hybrid",
    cfg=None,
    stats=None,
    anchor=None,
    photo_target=None,
    hair_settings=None,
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
    bgr = reference_face = None
    if face_model is None or (hair_settings and source_image is not None):
        rgb = source_image[0, ..., :3].detach().cpu().numpy()
        bgr = cv2.cvtColor(
            np.clip(rgb * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR
        )
        reference_face = largest(reactor.analyze_faces(bgr))
        if face_model is None:
            face_model = reference_face
    if face_model is None or getattr(face_model, "normed_embedding", None) is None:
        raise ValueError(
            "No usable source face. Check the image or ReActor FACE_MODEL."
        )
    configure(cfg)
    restore_choice = cfg.get("restore", "Off") if cfg.get("visibility", 0.4) else "Off"
    release_inactive(cfg, mode if strength else "Off", occlusion, restore_choice)
    swapper = reactor.getFaceSwapModel(str(weights))
    analysis = reactor.getAnalysisModel()
    detector = getattr(analysis, "models", {}).get("detection")
    native = detector is not None and detector.__class__.__module__.startswith(
        "reactor_core"
    )

    def candidates(img, initial=False):
        if not native:
            return analysis.get(img)
        sizes = (640, 320) if initial and cfg["detection_mode"] == "Legacy" else (640,)
        for size in sizes:
            boxes, keys = detector.detect(img, input_size=(size, size))
            if len(boxes) and keys is not None:
                return [
                    SimpleNamespace(
                        kps=k, bbox=box[:4], det_score=box[4] if len(box) > 4 else None
                    )
                    for k, box in zip(keys, boxes)
                ]
        return []

    print(f"[RV] Expression {mode} | strength {strength} | occlusion {occlusion}")
    opt = settings(cfg)
    batch = cfg.get("processing") == "True Batch"
    if occlusion == "Basic":
        opt["dual"] = False
    masks = (
        BasicMasks(opt)
        if occlusion == "Basic"
        else Masks(
            root, occlusion == "Hybrid", opt, batch and cfg.get("gpu_masks", True)
        )
    )
    hair = None
    if hair_settings and source_image is not None:
        from .hair import HairTransfer
        from .hair_matte import PortraitMatte

        from .hair_segmenter import load as load_hair

        parser = masks if masks.net else Masks(root, False, opt)
        hair = HairTransfer(
            parser,
            bgr,
            reference_face,
            hair_settings,
            load_hair(root),
            PortraitMatte(root),
        )
    history = History(opt["history"]) if opt["temporal"] and opt["history"] else None
    print("[RV] Mask protection", opt)
    method = None
    if strength > 0 and mode == "LivePortrait":
        from .portrait import get_portrait

        method = get_portrait(root, os.getenv("RV_COMPILE") == "1")
    elif strength > 0 and mode == "Balanced":
        method = Balanced(root, batch and cfg.get("gpu_mesh", False))
    points = np.array(ARCFACE_STD_POINTS, dtype=np.float32, copy=True)
    points[:, 0] += 8
    # DirectML sessions disallow concurrent Run calls. Keep independent stages separate.
    det_lock, swap_lock = Lock(), Lock()
    providers = getattr(reactor, "providers", [])
    serial = any("Dml" in str(p) or "Tensorrt" in str(p) for p in providers)
    print("[RV] ReActor providers:", providers)

    restore = Restore(root, restore_choice, cfg)
    factor = int(cfg.get("boost", 128))
    # Swapped lip masks use a separate key based on the actual corrected crop.
    det_files = sorted((root / "insightface" / "models" / "buffalo_l").glob("*.onnx"))
    version = [(f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in det_files]
    cache = Cache(
        f"raw180|{masks.device}|{opt['soft']}|{masks.version}|{masks.standard}",
        stats,
        cfg.get("cache", True),
    )

    if isinstance(method, Balanced):
        method.cache = cache
        cache.mesh_scope = f"mesh180|{method.mesh.model.get_providers()}".encode()

    def make_mesh():
        return method if isinstance(method, Balanced) else Balanced(root, False)

    refiner = Refiner(cfg, stats, points, make_mesh)
    if cfg.get("preview") == "frame":
        stats.debug_template = points
    signature = tuple(cfg[k] for k in DEFAULTS)
    cache.detection_scope = (
        f"det180|{signature}|{version}|{type(detector)}|{providers}".encode()
    )

    if photo_target is not None:
        cache.detection_scope += repr(photo_target).encode()

    def provider(model):
        session = getattr(model, "session", None)
        return (
            session.get_providers()
            if hasattr(session, "get_providers")
            else ["unknown"]
        )

    stats.providers.update(
        detector=provider(detector),
        swap=provider(swapper),
    )
    if masks.net:
        stats.providers["bisenet"] = masks.net.model.get_providers()
    if masks.xseg:
        stats.providers["xseg"] = masks.xseg.model.get_providers()
    stats.flags["restore_model"] = restore.model_name
    if restore.net:
        stats.providers["restore"] = restore.net.model.get_providers()
    if isinstance(method, Balanced):
        stats.providers["mesh"] = method.mesh.model.get_providers()
    elif method:
        stats.providers["portrait"] = str(method.device)
    tracking = bool(
        cfg.get("tracking") and anchor is None and cfg["detection_mode"] != "Enhanced"
    )
    stats.flags.update(
        cache=cache.db is not None,
        tracking=tracking,
        locked=anchor is not None,
        boost=factor,
        expression=mode,
        occlusion=occlusion,
    )
    locked = None
    if anchor is not None:
        x, y = cfg["lock"][:2]
        px, py = x * anchor.shape[1], y * anchor.shape[0]
        matches = [
            f
            for f in analysis.get(anchor)
            if f.bbox[0] <= px <= f.bbox[2] and f.bbox[1] <= py <= f.bbox[3]
        ]
        if not matches:
            raise ValueError(
                "No face at lock point. Click inside a visible face or unlock."
            )
        locked = matches[0].normed_embedding
        if locked is None:
            raise ValueError("ReActor recognition model unavailable.")

    def find(img, initial=False):
        if serial or not native:
            with det_lock:
                return candidates(img, initial)
        return candidates(img, initial)

    def detect(img, token=None):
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
                if score < cfg.get("lock_threshold", 0.40):
                    return None
                data = refiner.resolve(img, faces[i], find)
            else:
                key, data = cache.lookup("detect", img if token is None else token)
                if data is None:
                    faces = find(img, True)
                    if photo_target is None:
                        face = largest(faces)
                    else:
                        from .photos import choose_face

                        face = choose_face(faces, photo_target, img.shape)
                    data = refiner.resolve(img, face, find)
                    if not refiner.disabled:
                        cache.store(key, data)
            kps = refiner.unpack(img, data)
            if hair is not None and (
                hair_settings.get("hair_color") or hair_settings.get("hair_volume")
            ):
                hair.locate(img, kps)
            return kps

    def cached_masks(crop):
        return masks.analyze(cache, [crop])[0][0]

    def parse_lips(candidate):
        def calculate():
            lips = masks.parse(candidate, mouth_only=True)
            return np.rint(lips.clip(0, 1) * 255).astype(np.uint8).tobytes()

        data = cache.get("lips", candidate, calculate)
        return np.frombuffer(data, np.uint8).reshape(256, 256).astype(np.float32) / 255

    def process(item):
        if isinstance(item, tuple) and len(item) == 3:
            img, token, _ = item
            kps = detect(img, token)
        else:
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
        if restore_choice != "Off":
            with stats.stage("restore"):
                result = restore(result, kps, cfg.get("visibility", 0.4), stats)
        with stats.stage("composite_inclusive"):
            return composite(
                img,
                result,
                face,
                points,
                cached_masks,
                method,
                strength,
                cfg,
                stats,
                opt,
                parse_lips,
                history,
            )

    if tracking:
        process.plan = Track(detect)
    if history is not None:

        def finalize(result):
            if callable(result):
                return result()
            history.reset()
            return result

        process.finalize = finalize

    def close():
        cache.close()
        if mode == "LivePortrait":
            import torch

            if (
                torch.cuda.is_available()
                and torch.cuda.mem_get_info()[0] < cfg.get("reserve", 2048) * 1048576
            ):
                from .portrait import cached
                from .accelerator import dynamic_session

                cached.cache_clear()
                dynamic_session.cache_clear()
                print("[RV] Releasing cached networks under memory pressure")

    process.close = close
    if batch:
        from .groups import BatchEngine

        try:
            process.group = BatchEngine(
                swapper,
                face_model,
                weights,
                points,
                restore,
                masks,
                method,
                strength,
                cache,
                history,
                cfg,
                stats,
                getattr(process, "plan", detect),
                blend,
            )
        except BaseException:
            cache.close()
            raise

    # process owns reset. A strong back-reference keeps the full swap
    # pipeline and its per-job buffers alive until cyclic GC runs.
    owner = proxy(process)

    def reset():
        if history:
            history.reset()
        if hasattr(owner, "plan"):
            owner.plan = Track(detect)
            if batch:
                owner.group.detect = owner.plan
        if batch:
            owner.group.index = owner.group.grace = 0

    process.morph = None
    if hair_settings and hair_settings.get("head_morph"):
        from .head import HeadMorph
        from .photos import choose_face

        geometry = hair_settings.get("geometry") if source_image is None else None
        parser = None
        if geometry is not None and geometry.line is not None:
            try:
                parser = masks if masks.net else Masks(root, False, opt)
            except Exception as exc:
                print(f"[RV] Skipping optional hairline: {exc}")
        morph = HeadMorph(
            make_mesh(), points, bgr, reference_face, hair, geometry, parser
        )

        def apply_morph(frame):
            face = choose_face(find(frame, True), photo_target, frame.shape)
            return morph.apply(frame, face.kps if face is not None else None)

        process.morph = apply_morph
    process.hair = hair
    process.reset = reset
    process.stats = stats
    process.frame_keys = cache.db is not None and anchor is None
    return process
