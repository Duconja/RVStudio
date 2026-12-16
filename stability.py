"""Per-render mask protection in aligned 256 px face coordinates."""

import cv2
import numpy as np

PRESETS = {
    "Fast": dict(
        dual=False,
        protection="Adaptive",
        margin=3,
        sensitivity=0.6,
        temporal=False,
        history=0.4,
        soft=True,
        edge=2,
    ),
    "Balanced": dict(
        dual=True,
        protection="Adaptive",
        margin=5,
        sensitivity=0.75,
        temporal=True,
        history=0.55,
        soft=True,
        edge=4,
    ),
    "Quality": dict(
        dual=True,
        protection="Adaptive",
        margin=7,
        sensitivity=0.85,
        temporal=True,
        history=0.7,
        soft=True,
        edge=6,
    ),
}


def settings(cfg):
    name = cfg.get("stability", "Balanced")
    if name not in PRESETS:
        raise ValueError("Unknown stability preset")
    result = {key: cfg.get(key, default) for key, default in PRESETS[name].items()}
    for key, limit in (
        ("margin", 20),
        ("edge", 16),
        ("history", 0.95),
        ("sensitivity", 1),
    ):
        result[key] = min(limit, max(0, float(result[key])))
    result["margin"] = int(result["margin"])
    if result["protection"] not in ("Normal", "Adaptive", "Preserve Original"):
        raise ValueError("Unknown mouth protection mode")
    return result


def expand(mask, radius):
    if not radius:
        return mask
    size = 2 * radius + 1
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))


def mouth_guard(original, generated, visible, points, opt):
    if opt["protection"] == "Normal":
        return np.zeros_like(original)
    # The mouth may disappear from both parsing results under an object.
    anchor = np.zeros_like(original)
    center = np.rint(points[3:5].mean(0)).astype(int)
    width = min(54, max(18, int(np.linalg.norm(points[3] - points[4]) * 0.64)))
    # Isolated parser errors on hair or clothing must not stretch the hull.
    vicinity = np.zeros_like(anchor)
    cv2.ellipse(vicinity, tuple(center), (width + 38, 60), 0, 0, 360, 1, -1)
    original = original * vicinity
    generated = generated * vicinity
    cv2.ellipse(anchor, tuple(center), (width, int(width * 0.55)), 0, 0, 360, 1, -1)
    union = np.maximum(original, generated)
    zone = expand(np.maximum(anchor, union), 4)
    if opt["protection"] == "Adaptive":
        # Measure a localized obstruction, including thin foreground objects.
        blocked = float(cv2.blur((1 - visible) * zone, (7, 7)).max())
        threshold = 0.55 - 0.5 * opt["sensitivity"]
        mismatch = 0.0
        if opt["dual"]:
            area = float(union.sum())
            if area > 50:
                mismatch = float(np.abs(original - generated).sum()) / area
        risk = max(
            (blocked - threshold) / 0.18,
            (mismatch - (0.88 - 0.45 * opt["sensitivity"])) / 0.2,
        )
        amount = min(1.0, max(0.0, risk))
        if amount == 0:
            return np.zeros_like(original)
    else:
        amount = 1.0
    # Fill the gap between displaced lip contours and include the mouth cavity.
    core = np.maximum(union, anchor)
    pts = cv2.findNonZero((core > 0.4).astype(np.uint8))
    if pts is not None:
        cv2.fillConvexPoly(core, cv2.convexHull(pts), 1)
    core = expand(core, opt["margin"])
    return amount * np.maximum(core, cv2.GaussianBlur(expand(core, 2), (0, 0), 2))


GRID = np.stack(np.meshgrid(np.arange(256), np.arange(256)), axis=-1).astype(np.float32)


class History:
    """Only called in presentation order. Keep one crop, never blend RGB."""

    def __init__(self, weight):
        self.weight = weight
        self.reset()

    def reset(self):
        self.prev = None
        self.alpha = None
        self.keys = None

    def apply(self, crop, keys, alpha, cap):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if self.prev is not None:
            span = max(1.0, float(np.linalg.norm(keys[1] - keys[0])))
            if (
                np.linalg.norm(keys - self.keys, axis=1).mean() < span * 0.7
                and cv2.absdiff(gray, self.prev).mean() < 32
            ):
                flow = cv2.calcOpticalFlowFarneback(
                    gray, self.prev, None, 0.5, 3, 15, 2, 5, 1.1, 0
                )
                mapping = GRID + flow

                def warp(x):
                    return cv2.remap(
                        x,
                        mapping,
                        None,
                        cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )

                diff = cv2.absdiff(gray, warp(self.prev)).astype(np.float32)
                confidence = np.clip(1 - cv2.blur(diff, (5, 5)) / 28, 0, 1)
                confidence[np.sum(flow * flow, axis=2) > 24**2] = 0
                prior = warp(self.alpha)
                # Immediate foreground protection, gradual release. Never
                # restore pixels rejected by the current occlusion/edge cap.
                alpha = alpha + (prior - alpha) * confidence * self.weight
        self.prev = gray
        self.keys = keys.copy()
        self.alpha = np.minimum(alpha, cap).clip(0, 1)
        return self.alpha.copy()
