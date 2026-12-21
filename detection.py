"""Frame-local checks for the five landmarks used by ReActor."""

import cv2
import numpy as np
from threading import Lock

DEFAULTS = dict(
    detection_mode="Adaptive",
    detection_sensitivity=0.55,
    crop_margin=0.45,
    refinement=0.65,
)
VIEWS = ("detection", "landmarks", "alignment", "confidence")


def configure(cfg):
    mode = cfg.setdefault("detection_mode", "Adaptive")
    if mode not in ("Legacy", "Adaptive", "Enhanced"):
        raise ValueError("Invalid detection mode")
    for key, value in DEFAULTS.items():
        if key != "detection_mode":
            cfg[key] = min(1.0, max(0.0, float(cfg.get(key, value))))


def geometry(p):
    """Measure geometry in an eye-relative coordinate system, independent of roll."""
    if p.shape != (5, 2) or not np.isfinite(p).all():
        return 1.0
    eye = p[1] - p[0]
    d = float(eye @ eye)
    if d < 9:
        return 1.0
    axis = np.array([eye, [-eye[1], eye[0]]])
    local = (p - p[:2].mean(0)) @ axis.T / d
    nose = local[2]
    mouth = local[3:].mean(0)
    width = local[4, 0] - local[3, 0]
    if mouth[1] < 0.12 or width < 0.06:
        return 1.0
    # A foreshortened face is a reason to check, never a reason to force symmetry.
    return float(
        np.clip(
            max(
                abs(nose[0]) * 1.45,
                abs(mouth[1] - 1.12) * 1.25,
                abs(nose[1] / mouth[1] - 0.55) * 2.1,
                abs(width - 0.82) * 1.3,
                abs(local[4, 1] - local[3, 1]) * 2,
            ),
            0,
            1,
        )
    )


def candidate(face, offset=(0, 0)):
    if face is None or getattr(face, "kps", None) is None:
        return None
    p = np.asarray(face.kps, np.float32) + np.float32(offset)
    box = np.asarray(face.bbox, np.float32)[:4] + np.tile(np.float32(offset), 2)
    if (
        p.shape != (5, 2)
        or not np.isfinite(p).all()
        or not np.isfinite(box).all()
        or np.any(box[2:] <= box[:2])
    ):
        return None
    score = getattr(face, "det_score", None)
    score = float(score) if score is not None and np.isfinite(score) else -1.0
    return p, box, score


def same_face(first, other):
    p, b, _ = first
    q, c, _ = other
    area = np.maximum(0, np.minimum(b[2:], c[2:]) - np.maximum(b[:2], c[:2])).prod()
    iou = area / max(1, np.prod(b[2:] - b[:2]) + np.prod(c[2:] - c[:2]) - area)
    return iou > 0.45 and np.median(np.linalg.norm(p - q, axis=1)) < 0.15 * max(
        b[2:] - b[:2]
    )


def mesh_five(x):
    return np.float32(
        [x[[33, 133]].mean(0), x[[362, 263]].mean(0), x[1], x[61], x[291]]
    )


def quality(item):
    p, _, score = item
    return (score if score >= 0 else 0.75) - 0.2 * geometry(p)


class FacePoints(np.ndarray):
    """Only the actual detected frame carries its original-space mesh."""


def aligned_mesh(kps, matrix):
    xy = getattr(kps, "mesh", None)
    return cv2.transform(xy[None], matrix)[0] if xy is not None else None


class Refiner:
    def __init__(self, cfg, stats, points, mesh_factory):
        configure(cfg)
        self.cfg = cfg
        self.stats = stats
        self.points = points
        self.factory = mesh_factory
        self.mesh = None
        self.lock = Lock()
        self.disabled = False
        self.mode = cfg["detection_mode"]
        stats.flags.update({k: cfg[k] for k in DEFAULTS})

    def landmarks(self, img, p):
        with self.stats.stage("detection_mesh"):
            with self.lock:
                if self.disabled:
                    return None
                try:
                    if self.mesh is None:
                        self.mesh = self.factory()
                    m, _ = cv2.estimateAffinePartial2D(p, self.points * 2)
                    if m is None or not np.isfinite(m).all():
                        return None
                    xy = self.mesh.points(cv2.warpAffine(img, m, (256, 256)))
                    if xy is None:
                        return None
                    return cv2.transform(xy[None], cv2.invertAffineTransform(m))[0]
                except Exception as exc:
                    self.disabled = True
                    self.stats.flags["detection_mesh_unavailable"] = type(exc).__name__
                    print(
                        "[RV] Detection mesh unavailable, keeping detector points:",
                        str(exc)[:180],
                    )
                    return None

    def resolve(self, img, face, redetect):
        first = candidate(face)
        if first is None:
            return b""
        p, box, score = first
        best = first
        s = self.cfg["detection_sensitivity"]
        risk = geometry(p)
        retry = self.mode == "Enhanced" or (
            self.mode == "Adaptive"
            and (risk > 0.67 - 0.52 * s or (0 <= score < 0.58 + 0.38 * s))
        )
        xy = None
        cropped = refined = False
        if retry:
            self.stats.counts["detection_checks"] += 1
            w, h = box[2:] - box[:2]
            pad = np.array([w, h]) * self.cfg["crop_margin"]
            x, y = np.maximum(0, np.floor(box[:2] - pad)).astype(int)
            r, b = np.minimum(img.shape[1::-1], np.ceil(box[2:] + pad)).astype(int)
            if min(r - x, b - y) >= 32:
                try:
                    with self.stats.stage("crop_detection"):
                        faces = redetect(np.ascontiguousarray(img[y:b, x:r]))
                except (ValueError, cv2.error):
                    self.stats.counts["crop_rejected"] += 1
                    faces = []
                for f in faces:
                    other = candidate(f, (x, y))
                    if (
                        other is not None
                        and same_face(first, other)
                        and quality(other) > quality(best)
                    ):
                        best = other
                        cropped = True
            p, box, score = best
            if cropped:
                self.stats.counts["crop_selected"] += 1
            weight = self.cfg["refinement"]
            if weight:
                xy = self.landmarks(img, p)
                if xy is not None:
                    q = mesh_five(xy)
                    span = max(1.0, np.linalg.norm(p[1] - p[0]))
                    error = np.linalg.norm(q - p, axis=1) / span
                    if np.isfinite(error).all() and np.median(error) < 0.19:
                        # Keep uncertain or occluded points at their detector locations.
                        confidence = np.clip((0.32 - error) / 0.17, 0, 1)
                        proposal = p + (q - p) * (weight * confidence[:, None])
                        refined = (
                            bool(confidence.any())
                            and geometry(proposal) <= geometry(p) + 0.12
                        )
                        if refined:
                            p = proposal
                            self.stats.counts["mesh_selected"] += 1
                    if self.cfg.get("preview") == "frame":
                        self.stats.debug_mesh = xy
        # Append the mesh for preview and expression reuse on cache hits.
        return (
            np.concatenate(
                [
                    p.ravel(),
                    first[0].ravel(),
                    box,
                    [score, risk, retry, cropped, refined],
                    xy.ravel() if xy is not None else [],
                ]
            )
            .astype(np.float32)
            .tobytes()
        )

    def unpack(self, img, data):
        if not data:
            return None
        values = np.frombuffer(data, np.float32)
        p = values[:10].reshape(5, 2).copy()
        if values.size == 29 + 478 * 2 and values[28]:
            p = p.view(FacePoints)
            p.mesh = values[29:].reshape(478, 2)
        if self.cfg.get("preview") == "frame":
            self.stats.debug_detection = values[:29]
            self.stats.debug_mesh = (
                values[29:].reshape(478, 2) if values.size > 29 else None
            )
        return p


def draw_views(img, stats, points, side):
    info = getattr(stats, "debug_detection", None)
    width = img.shape[1]
    font = max(0.42, min(1, width / 740))

    def label(frame, text):
        scale = min(font, (width - 8) / max(1, cv2.getTextSize(text, 0, 1, 1)[0][0]))
        cv2.rectangle(frame, (0, 0), (width, int(38 * font + 9)), (23, 26, 30), -1)
        cv2.putText(
            frame,
            text,
            (4, int(28 * font + 4)),
            0,
            scale,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        return frame

    if info is None:
        yield from ((name, label(img.copy(), "No face detected")) for name in VIEWS)
        return
    p = info[:10].reshape(5, 2)
    old = info[10:20].reshape(5, 2)
    box = info[20:24].astype(int)
    score, risk, checked, cropped, refined = info[24:]
    out = img.copy()
    cv2.rectangle(out, tuple(box[:2]), tuple(box[2:]), (230, 190, 60), 2)
    for group, color, radius in [(old, (0, 160, 255), 6), (p, (110, 255, 60), 3)]:
        for point in group:
            cv2.circle(
                out, tuple(np.rint(point).astype(int)), radius, color, -1, cv2.LINE_AA
            )
    yield "detection", label(out.copy(), "Orange = initial   Green = selected")
    method = ("crop" if cropped else "original") + (" + mesh" if refined else "")
    text = f"Score {score:.2f}" if score >= 0 else "Score unavailable"
    yield "confidence", label(out, f"{text} | Geometry risk {risk:.2f} | {method}")
    mesh = img.copy()
    xy = getattr(stats, "debug_mesh", None)
    if xy is not None:
        for a in xy:
            cv2.circle(mesh, tuple(np.rint(a).astype(int)), 1, (60, 245, 240), -1)
    else:
        for a in p:
            cv2.circle(mesh, tuple(np.rint(a).astype(int)), 3, (110, 255, 60), -1)
    yield (
        "landmarks",
        label(mesh, "Face Mesh" if xy is not None else "Five points only"),
    )
    m, _ = cv2.estimateAffinePartial2D(p, points * (side // 128))
    yield (
        "alignment",
        cv2.warpAffine(img, m, (side, side))
        if m is not None
        else label(img.copy(), "Alignment unavailable"),
    )
