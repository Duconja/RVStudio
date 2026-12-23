"""Local outer contour transfer using MediaPipe's weak-perspective XYZ mesh."""

from dataclasses import dataclass
from .model_geometry import Geometry

import cv2
import numpy as np

# Left/right pairs from temples to chin. No inner feature is a moving control.
PAIRS = np.array(
    [
        (103, 332),
        (54, 284),
        (21, 251),
        (162, 389),
        (127, 356),
        (234, 454),
        (93, 323),
        (132, 361),
        (58, 288),
        (172, 397),
        (136, 365),
        (150, 379),
        (149, 378),
        (176, 400),
        (148, 377),
    ]
)
CORE = [
    70,
    63,
    105,
    66,
    107,
    336,
    296,
    334,
    293,
    300,
    33,
    263,
    61,
    291,
    17,
    84,
    314,
    1,
    13,
    14,
]
BROW = [105, 66, 9, 296, 334]
TOP = [67, 109, 10, 338, 297]


@dataclass
class Shape:
    xyz: np.ndarray
    axes: np.ndarray
    scale: float
    widths: np.ndarray
    length: float
    gap: float
    line: object = None


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-6)


def measure(x):
    if x.shape != (478, 3) or not np.isfinite(x).all():
        return None
    # Estimate camera-space axes from stable bilateral landmarks. Undo roll,
    # pitch and yaw before measuring. Ignore jaw points in the pose fit.
    left, right = x[[33, 133, 159, 145]].mean(0), x[[263, 362, 386, 374]].mean(0)
    d = float(np.linalg.norm(right - left))
    if d < 12:
        return None
    horizontal = unit(right - left)
    depth = unit(np.cross(horizontal, x[2] - x[9]))
    vertical = np.cross(depth, horizontal)
    if depth[2] < 0.64 or abs(horizontal[2]) > 0.72 or abs(vertical[2]) > 0.62:
        return None
    basis = np.stack([horizontal, vertical, depth])
    local = (x - (left + right) / 2) @ basis.T / d
    widths = (local[PAIRS[:, 1], 0] - local[PAIRS[:, 0], 0]) / 2
    gap = max(0.0, float(local[14, 1] - local[13, 1]))
    length = float(local[152, 1] - gap)
    if not (1.1 < length < 2.6 and 0.75 < widths[5] < 1.85):
        return None
    return Shape(x, basis, d, widths, length, gap)


def fit(frame, kps, mesh, points):
    m = cv2.estimateAffinePartial2D(np.float32(kps), points * 2, method=cv2.LMEDS)[0]
    if m is None or not np.isfinite(m).all():
        return None
    crop = cv2.warpAffine(frame, m, (256, 256))
    raw, score, *_ = mesh.mesh.run(crop[None, :, :, ::-1].astype(np.float32) / 255)
    if not score.item() > 0:
        return None
    x = raw.reshape(478, 3).copy()
    inv = cv2.invertAffineTransform(m)
    x[:, :2] = cv2.transform(x[None, :, :2], inv)[0]
    x[:, 2] *= np.linalg.norm(inv[0, :2])
    shape = measure(x)
    if shape is None:
        return None
    from .detection import mesh_five

    if np.linalg.norm(mesh_five(x[:, :2]) - kps, axis=1).mean() > 0.24 * shape.scale:
        return None
    return shape


def hairline(shape, hair):
    """Sample only visible skin-to-hair transitions above the eyebrows."""
    if hair is None:
        return None
    origin = np.float32([hair.roi[1].start, hair.roi[0].start])
    start = shape.xyz[BROW]
    ray = shape.xyz[TOP] - start
    ray /= np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-5)
    steps = np.linspace(0, 1.22, 100, dtype=np.float32)
    pts = start[:, None, :] + ray[:, None, :] * steps[None, :, None] * shape.scale
    mask = cv2.remap(
        hair.mask,
        np.ascontiguousarray(pts[:, :, :2] - origin, dtype=np.float32),
        None,
        cv2.INTER_LINEAR,
    )
    hit = (
        (mask[:, :-3] > 0.55)
        & (mask[:, 1:-2] > 0.55)
        & (mask[:, 2:-1] > 0.55)
        & (mask[:, 3:] > 0.55)
    )
    ix = hit.argmax(1)
    height = steps[ix]
    good = (height > 0.26) & (height < 1.1) & (mask[:, :15].max(1) < 0.35)
    if good.sum() < 3:
        return None
    return pts[np.arange(5), ix, :2], height, good, ray[:, :2]


def profile(shape):
    """Symmetric vertical and depth profile in units of 3D eye separation."""
    if isinstance(shape, Geometry):
        return shape.profile
    center = shape.xyz[[33, 133, 159, 145, 263, 362, 386, 374]].mean(0)
    mid = shape.xyz[PAIRS].mean(1)
    local = (mid - center) @ shape.axes.T / shape.scale
    # Remove the estimated opening of the jaw before comparing anatomy.
    local[:, 1] -= shape.gap * np.clip((np.arange(len(mid)) - 7) / 6, 0, 1)
    return local[:, 1:]


# Taper the cheek constraint toward the temples and jaw angle.
CHEEK_WEIGHT = np.float32([0, 0, 0, 0.15, 0.62, 1, 1, 1, 1, 0.85, 0.55, 0.22, 0, 0, 0])


def cheek_limit(a, b):
    # Per side, in eye-spacing units. Expression in either photo can
    # change the apparent contour even after pose normalization.
    t = np.clip((max(a.gap, b.gap) - 0.025) / 0.18, 0, 1)
    return 0.080 - 0.054 * t * t * (3 - 2 * t)


def contour_change(a, b):
    change = np.clip(b.widths - a.widths, -0.16, 0.16)
    limit = cheek_limit(a, b)
    # Soft knee leaves small edits and all narrowing unchanged.
    excess = np.maximum(change - 0.5 * limit, 0)
    softened = 0.5 * limit * np.tanh(excess / (0.5 * limit))
    return change - CHEEK_WEIGHT * (excess - softened)


def controls(a, b):
    change = contour_change(a, b)
    vertical, depth = (profile(b) - profile(a)).T
    opening = np.clip(1 - 3 * max(a.gap, b.gap), 0, 1)
    length = np.clip(b.length - a.length, -0.19, 0.19) * opening
    # The tangential component moves features along the jaw. Reduce it so the
    # strongest displacement follows the silhouette rather than pulling skin.
    anchors = []
    for i, pair in enumerate(PAIRS):
        jaw = np.clip((i - 6) / 5, 0, 1)
        down = np.clip(vertical[i], -0.18, 0.18) * (0.26 + 0.74 * jaw) * opening
        forward = np.clip(depth[i], -0.06, 0.06) * 0.45
        for side, idx in zip((-1, 1), pair):
            weight = np.clip(1 - max(0, side * a.axes[0, 2] - 0.18) * 1.4, 0.2, 1)
            delta = np.float32([side * change[i], down, forward]) @ a.axes[:, :2]
            anchors.append((a.xyz[idx, :2], delta * weight))
    anchors.append((a.xyz[152, :2], length * a.axes[1, :2]))
    if a.line is not None and b.line is not None:
        xy, ha, ok, ray = a.line
        valid = ok & b.line[2]
        if valid.sum() >= 3:
            delta = b.line[1] - ha
            median = np.median(delta[valid])
            for j in np.flatnonzero(valid):
                amount = np.clip(
                    np.clip(delta[j], median - 0.075, median + 0.075), -0.15, 0.15
                )
                anchors.append((xy[j], amount * ray[j]))
    return np.float32([v[0] for v in anchors]), np.float32(
        [v[1] for v in anchors]
    ) * a.scale


def proportions(shape):
    # Distances measured along the head's vertical axis in eye-spacing units.
    if isinstance(shape, Geometry):
        return shape.proportions
    x = shape.xyz
    eyes = x[[33, 133, 159, 145, 263, 362, 386, 374]].mean(0)
    nose, lip, lower, chin = (x[[2, 13, 17, 152]] - eyes) @ shape.axes[1] / shape.scale
    return np.float32([nose, lip, chin - lower])


def shifts(a, b):
    nose, lip, chin = proportions(a)
    rn, rl, rc = proportions(b)
    if not (
        0.3 < nose < 1.1
        and 0.3 < rn < 1.1
        and 0.1 < lip - nose < 0.65
        and 0.1 < rl - rn < 0.65
        and 0.16 < chin < 0.85
        and 0.16 < rc < 0.85
    ):
        return 0.0, 0.0
    confidence = np.clip(1 - 3 * max(a.gap, b.gap), 0.0, 1.0)
    length = np.clip(b.length - a.length, -0.19, 0.19)
    # Blend measured lip height with the amount needed to preserve the
    # reference lower-lip-to-chin distance. Limit expression-driven changes.
    lips = 0.5 * (rl - lip) + 0.5 * (length + chin - rc)
    lips = np.clip(lips, 0.66 * length - 0.052, 0.66 * length + 0.052)
    lips = np.clip(lips, -0.155, 0.155)
    tip = np.clip(0.65 * (rn - nose) + 0.35 * 0.45 * lips, -0.08, 0.08)
    tip = np.clip(tip, lips - 0.095, lips + 0.095)
    return float(tip * confidence), float(lips * confidence)


def interior(shape, offset, factor, sx, sy, nose, lips):
    # Interpolate translations between eyes, nose and mouth in the destination
    # grid. All lip landmarks travel together, including the mouth interior.
    axis = shape.axes[1, :2]
    x = shape.xyz[:, :2]
    origin = x[[33, 133, 263, 362]].mean(0)
    d = shape.scale
    v = (
        (sx / factor + offset[0] - origin[0]) * axis[0]
        + (sy / factor + offset[1] - origin[1]) * axis[1]
    ) / d
    n = (x[1] - origin) @ axis / d + nose * (axis @ axis)
    upper = ((x[[0, 61, 291]] - origin) @ axis).min() / d + lips * (axis @ axis)

    def smooth(u):
        t = np.clip(u, 0, 1)
        return t * t * (3 - 2 * t)

    return nose * smooth((v - 0.14) / max(0.18, n - 0.14)) + (lips - nose) * smooth(
        (v - n) / max(0.16, upper - n - 0.03)
    )


def warp(frame, a, b, strength=1.0):
    points, delta = controls(a, b)
    delta *= strength
    nose, lips = shifts(a, b)
    nose *= strength
    lips *= strength
    d = a.scale
    if max(np.linalg.norm(delta, axis=1).max(), abs(lips) * d, abs(nose) * d) < 0.5:
        return frame, None
    h, w = frame.shape[:2]
    x0, y0 = np.maximum(0, np.floor(points.min(0) - 0.8 * d).astype(int))
    x1, y1 = np.minimum([w, h], np.ceil(points.max(0) + 0.8 * d).astype(int))
    if x1 <= x0 or y1 <= y0:
        return frame, None
    roi = np.s_[y0:y1, x0:x1]
    # Inverse displacement at the desired outline, computed on a local grid.
    factor = min(1.0, 96 / d)
    size = np.maximum(2, np.rint(np.array([x1 - x0, y1 - y0]) * factor).astype(int))
    sy, sx = np.indices(size[::-1], dtype=np.float32)
    field = np.zeros((*sx.shape, 2), np.float32)
    weights = np.zeros_like(sx)
    nearest = np.full_like(sx, np.inf)
    for p, move in zip(points, delta):
        x, y = (p + move - [x0, y0]) * factor
        r2 = ((sx - float(x)) ** 2 + (sy - float(y)) ** 2) / (factor * d) ** 2
        np.minimum(nearest, r2, out=nearest)
        weight = np.exp(-r2 / (2 * 0.185**2))
        field += weight[:, :, None] * move
        weights += weight
    # Independently fade by distance so dense chin controls do not cause
    # an abrupt edge and isolated hairline controls retain their amplitude.
    fade = np.clip((0.73 - np.sqrt(nearest)) / 0.64, 0, 1)
    field *= (fade * fade * (3 - 2 * fade) / np.maximum(weights, 1e-6))[:, :, None]
    field = cv2.GaussianBlur(field, (0, 0), max(0.75, 0.048 * d * factor))
    core = np.zeros_like(sx, dtype=np.uint8)
    protected = a.xyz[CORE, :2].copy()
    axis = a.axes[1, :2]
    protected[np.isin(CORE, [61, 291, 17, 84, 314, 13, 14])] += lips * d * axis
    protected[np.array(CORE) == 1] += nose * d * axis
    hull = cv2.convexHull(np.int32(np.rint((protected - [x0, y0]) * factor)))
    cv2.fillConvexPoly(core, hull, 1)
    dist = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5) / (factor * d)
    t = np.clip((dist - 0.04) / 0.40, 0, 1)
    blend = (t * t * (3 - 2 * t))[:, :, None]
    translation = interior(
        a, (float(x0), float(y0)), factor, sx, sy, nose, lips
    ).astype(np.float32)
    field = field * blend + (1 - blend) * translation[:, :, None] * (d * axis)
    # Smooth abrupt local changes before applying the final safety limit.
    # Keep the eye region fixed and move the mouth as a unit.
    for _ in range(3):
        dy, dx = np.gradient(field, axis=(0, 1))
        local = np.sqrt((dx**2 + dy**2).sum(2)) * factor
        if local.max() <= 0.72:
            break
        limiter = np.minimum(1.0, 0.68 / np.maximum(local, 1e-6))
        field *= cv2.GaussianBlur(limiter, (0, 0), max(1.0, 0.06 * d * factor))[
            :, :, None
        ]
    # Limit local shear and prevent folding near fixed facial features.
    dy, dx = np.gradient(field, axis=(0, 1))
    slope = np.sqrt((dx**2 + dy**2).sum(2)).max() * factor
    field *= min(1.0, 0.74 / max(float(slope), 1e-6))
    patch = frame[roi]
    field = cv2.resize(field, patch.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    magnitude = np.linalg.norm(field, axis=2)
    active = magnitude > 0.04
    if not active.any():
        return frame, None
    yy, xx = np.indices(magnitude.shape, dtype=np.float32)
    moved = cv2.remap(
        patch,
        xx - field[:, :, 0],
        yy - field[:, :, 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    result = frame.copy()
    result[roi][active] = moved[active]
    print(
        f"[RV] Head Morph peak {magnitude.max():.1f}px, hairline controls {len(points) - 31}"
    )
    return result, (roi, np.where(active, np.minimum(magnitude, 1), 0))


class HeadMorph:
    def __init__(self, mesh, points, source, face, hair, geometry=None, parser=None):
        self.mesh, self.points, self.hair = mesh, points, hair
        self.parser = parser
        if geometry is not None:
            self.reference = geometry
            return
        self.reference = (
            fit(source, face.kps, mesh, points) if face is not None else None
        )
        if self.reference is None:
            print("[RV] Unreliable reference geometry. Skipping Head Morph.")
            return
        ref = hair.reference
        if ref is not None and hair.segmenter is not None:
            from .hair_segmenter import extend

            ref = extend(hair.segmenter, source, ref)
        self.reference.line = hairline(self.reference, ref)

    def apply(self, frame, kps):
        if kps is None or self.reference is None:
            return frame, None
        shape = fit(frame, kps, self.mesh, self.points)
        if shape is None:
            print("[RV] Unreliable target geometry. Skipping Head Morph.")
            return frame, None
        if self.reference.line is not None:
            if self.hair is not None:
                self.hair.locate(frame, kps)
                shape.line = hairline(shape, self.hair.target)
            elif self.parser is not None:
                from .hair import analyze

                shape.line = hairline(shape, analyze(self.parser, frame, kps))
        target = proportions(self.reference)
        before = proportions(shape)
        for strength in (1.0, 0.55):
            result, region = warp(frame, shape, self.reference, strength)
            if region is None:
                return frame, None
            check = fit(result, kps, self.mesh, self.points)
            if check is None:
                continue
            # Reuse the fitted mesh. Allow for landmark jitter and test
            # adjacent pairs together to reduce sensitivity to individual landmarks.
            growth = check.widths[5:9] - shape.widths[5:9]
            if (
                np.max((growth[:-1] + growth[1:]) / 2)
                > cheek_limit(shape, self.reference) + 0.025
            ):
                continue
            after = proportions(check)

            # Recheck the lower face before the swap. Retry from the original
            # pixels if either segment exceeds both input proportions.
            def segments(p):
                return np.float32([p[1] - p[0], p[2]])

            error = np.abs(segments(after) - segments(target))
            if np.all(error <= np.abs(segments(before) - segments(target)) + 0.052):
                print(f"[RV] Head Morph proportion check {strength:.0%}")
                return result, region
        print("[RV] Unreliable lower face proportions. Skipping Head Morph.")
        return frame, None
