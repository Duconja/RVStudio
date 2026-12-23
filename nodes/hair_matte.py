"""Limit hair edits to the portrait alpha, preserving background between curls."""

from functools import lru_cache

import cv2
import numpy as np

from .assets import ensure

KEY = "face_parsing/modnet.onnx"


@lru_cache(maxsize=1)
def _session(path, mtime_ns):
    from .expressions import _load_session

    return _load_session(path, mtime_ns, False)


def _predict(model, rgb, side):
    h, w = rgb.shape[:2]
    scale = side / max(h, w)
    size = tuple(max(32, round(n * scale / 32) * 32) for n in (w, h))
    resized = cv2.resize(
        rgb, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )
    tensor = np.ascontiguousarray(
        (resized * 2 - 1).transpose(2, 0, 1)[None], dtype=np.float32
    )
    alpha = model.run(None, {model.get_inputs()[0].name: tensor})[0][0, 0]
    if not np.isfinite(alpha).all():
        raise ValueError("Invalid portrait alpha")
    return cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR).clip(0, 1)


def foreground(model, rgb):
    # Coarse context resolves the subject. Fine predictions recover narrow
    # openings. Do not let a coarse solid region paint over a fine gap.
    coarse = _predict(model, rgb, 512)
    fine = _predict(model, rgb, 832)
    alpha = np.minimum(fine, fine * 0.7 + coarse * 0.3)
    # Refine edges on the original pixel grid using a guided filter. Only
    # reduce coverage, never grow the mask back into clear background.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    radius = max(2, min(8, round(max(rgb.shape[:2]) / 260)))

    def mean(a):
        return cv2.blur(a, (2 * radius + 1,) * 2)

    lum = mean(gray)
    avg = mean(alpha)
    slope = (mean(gray * alpha) - lum * avg) / (
        np.maximum(0, mean(gray * gray) - lum * lum) + 0.0005
    )
    guided = mean(slope) * gray + mean(avg - slope * lum)
    return np.clip((np.minimum(alpha, guided) - 0.065) / 0.89, 0, 1)


def apply_matte(model, rgb, mask):
    alpha = foreground(model, rgb)
    core = mask > 0.7
    if core.any() and alpha[core].mean() < 0.18:
        raise ValueError("Portrait matte does not overlap hair")
    return mask * alpha


class PortraitMatte:
    def __init__(self, root):
        self.root = root
        self.disabled = False

    def refine(self, rgb, mask):
        if not self.disabled:
            try:
                path = ensure(self.root, KEY)
                model = _session(path, path.stat().st_mtime_ns)
                return apply_matte(model, rgb, mask)
            except Exception as exc:
                self.disabled = True
                print(
                    f"[RV] MODNet unavailable ({exc}). Using semantic hair mask for this batch."
                )
        return mask
