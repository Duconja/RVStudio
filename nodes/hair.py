"""Optional, reference-guided hair adjustments for still photos."""

from dataclasses import dataclass, replace

import cv2
import numpy as np


class PhotoAddons:
    CATEGORY = "RV Studio"
    RETURN_TYPES = ("RV_PHOTO_SETTINGS",)
    RETURN_NAMES = ("additional_settings",)
    FUNCTION = "settings"
    DESCRIPTION = "Use a photo for hair. Head Morph uses the photo first, then geometry from RV Identity Builder."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "hair_color": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Match hair tone from reference_image while retaining local shading.",
                    },
                ),
                "hair_volume": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Gently adjust crown height and side volume towards the reference. Keeps the existing haircut.",
                    },
                ),
                "head_morph": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Match visible jaw, chin, temples and hairline using a 3D face mesh. Uses reference_image or RV model geometry. Extreme angles may be skipped.",
                    },
                ),
            }
        }

    def settings(self, hair_color, hair_volume, head_morph=False):
        return (
            {
                "hair_color": hair_color,
                "hair_volume": hair_volume,
                "head_morph": head_morph,
            },
        )


@dataclass
class Hair:
    roi: tuple
    mask: np.ndarray
    protected: np.ndarray
    tone: np.ndarray
    extent: np.ndarray
    center: np.ndarray
    distance: float
    axis: np.ndarray


def analyze(parser, frame, kps):
    # Parse a wider crop than the 256px swap mask. Normalize dimensions by eye spacing.
    eyes = np.float32(kps[:2])
    axis = eyes[1] - eyes[0]
    d = float(np.linalg.norm(axis))
    if not np.isfinite(d) or d < 10:
        return None
    axis /= d
    down = np.float32([-axis[1], axis[0]])
    center = eyes.mean(0)
    h, w = frame.shape[:2]
    side = round(5.8 * d)
    origin = np.rint(center - side / 2).astype(int)
    left, top = origin
    right, bottom = origin + side
    roi = np.s_[max(0, top) : min(h, bottom), max(0, left) : min(w, right)]
    patch = frame[roi]
    if not patch.size:
        return None
    # Pad in model space, even for a face at the image boundary.
    factor = 512 / side
    matrix = np.float32(
        [[factor, 0, -min(left, 0) * factor], [0, factor, -min(top, 0) * factor]]
    )
    crop = cv2.warpAffine(patch, matrix, (512, 512), borderMode=cv2.BORDER_REPLICATE)
    out = parser.net.run(parser.input(crop)[None])[0]
    if out.ndim != 4 or out.shape[1] != 19:
        raise ValueError("Hair requires a 19-class BiSeNet parser.")
    labels = cv2.resize(
        out[0].argmax(0).astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST
    )
    yy, xx = np.indices(labels.shape, dtype=np.float32)
    u = (xx - 256) / (d * factor)
    v = (yy - 256) / (d * factor)
    x = u * axis[0] + v * axis[1]
    y = u * down[0] + v * down[1]
    valid = (
        (xx >= -left * factor)
        & (yy >= -top * factor)
        & (xx < (w - left) * factor)
        & (yy < (h - top) * factor)
    )
    hair = (labels == (17 if parser.standard else 13)) & valid
    # Exclude detached hair belonging to other people and ignore hair length below the jaw.
    _, ids = cv2.connectedComponents(hair.astype(np.uint8))
    near = hair & (abs(x) < 1.48) & (y > -1.85) & (y < 0.63)
    counts = np.bincount(ids[near], minlength=int(ids.max()) + 1)
    hair &= (counts[ids] > 75) & (abs(x) < 2.48) & (y < 2.42) & (y > -2.65)
    core = cv2.erode(hair.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if core.sum() < 250:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    tone = np.median(lab[core], axis=0).astype(np.float32)
    cap = core & (y < 0.55)
    if cap.sum() < 150:
        return None
    extent = np.float32([np.percentile(abs(x[cap]), 96), np.percentile(-y[cap], 96)])
    # Do not infer volume on an axis where the visible hair is cropped.
    edge = hair & (
        cv2.erode(
            valid.astype(np.uint8),
            np.ones((7, 7), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        == 0
    )
    if (edge & (abs(x) > 1) & (y < 0.5)).any():
        extent[0] = np.nan
    if (edge & (y < -0.8) & (abs(x) < 1)).any():
        extent[1] = np.nan

    def project(mask):
        return cv2.warpAffine(
            mask.astype(np.float32),
            matrix,
            patch.shape[1::-1],
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        )

    # Fade the analysis-window boundaries rather than drawing a line across long hair.
    taper = np.minimum.reduce(
        [
            (2.48 - abs(x)) / 0.45,
            (2.42 - y) / 0.68,
            (y + 2.65) / 0.32,
            (2.86 - np.maximum(abs(u), abs(v))) / 0.25,
        ]
    )
    mask = project(hair * np.clip(taper, 0, 1))
    # A clipped hair sample is still hair. Protect only actual non-hair classes
    # so an expanded MediaPipe matte does not inherit the rectangular crop.
    protected = project((labels != 0) & (labels != (17 if parser.standard else 13)))
    return Hair(
        roi,
        mask,
        protected,
        tone,
        extent,
        center - [max(0, left), max(0, top)],
        d,
        axis,
    )


def _volume_delta(value, minimum, maximum):
    # Keep ordinary changes linear. Ease larger expansions toward the cap
    # in units of eye separation, independent of image resolution.
    knee = maximum * 2 / 3
    if value <= knee:
        return max(value, minimum)
    return knee + (maximum - knee) * np.tanh((value - knee) / (maximum - knee))


def _volume(image, target, reference):
    delta = reference.extent - target.extent
    delta = np.where(np.isfinite(delta) & (abs(delta) > 0.045), delta, 0)
    if not delta.any():
        return image, np.zeros_like(target.mask)
    # Local inverse warp fades out on both sides of the outer silhouette.
    d = target.distance
    m = target.mask
    y, x = np.indices(m.shape, dtype=np.float32)
    u = (x - float(target.center[0])) / d
    v = (y - float(target.center[1])) / d
    cos, sin = target.axis
    u, v = cos * u + sin * v, -sin * u + cos * v

    # Fade to zero at skin and ears. A destination near those edges may
    # only sample a fraction of the intervening hair, never the other side.
    def smooth(t):
        t = np.clip(t, 0, 1)
        return t * t * (3 - 2 * t)

    free = (target.protected < 0.18).astype(np.uint8)
    distance = cv2.distanceTransform(free, cv2.DIST_L2, 5)
    reach = max(1, round(0.25 * d))
    field = cv2.dilate(
        m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
    )
    field = cv2.GaussianBlur(field, (0, 0), max(1.0, 0.24 * d))
    field *= smooth((2.5 - v) / 1.3) * smooth((3.25 - np.maximum(abs(u), abs(v))) / 0.8)
    dx = (
        np.tanh(u * 1.35)
        * smooth((abs(u) - 0.32) / 1.35)
        * _volume_delta(delta[0], -0.21, 0.18)
    )
    dy = -smooth((-v - 0.55) / 1.15) * _volume_delta(delta[1], -0.16, 0.14)
    move = np.stack([cos * dx - sin * dy, sin * dx + cos * dy], axis=-1) * d
    move *= (field * smooth(distance / (0.74 * d)))[:, :, None]
    move = cv2.GaussianBlur(move, (0, 0), max(1.0, 0.115 * d))
    radius = np.maximum(distance - 1.0, 0.0) * 0.55
    move *= np.minimum(1.0, radius / np.maximum(np.linalg.norm(move, axis=2), 1e-5))[
        :, :, None
    ]
    my_grad, mx_grad = np.gradient(move, axis=(0, 1))
    slope = np.sqrt((my_grad**2 + mx_grad**2).sum(axis=2)).max()
    move *= min(1.0, 0.62 / max(1e-6, float(slope)))
    mx = x - move[:, :, 0]
    my = y - move[:, :, 1]

    def warp(a):
        return cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Resample fine strands and their immediate surroundings together.
    # A soft portrait alpha used again as a blend would leave ghost curls.
    # The displacement already fades continuously outside the hair.
    # Cutting it off a second time at the alpha edge can sever a strand.
    affected = (1 - target.protected) * (1 - warp(target.protected))
    affected *= np.clip(np.hypot(mx - x, my - y), 0, 1)
    return warp(image), affected


class HairTransfer:
    def __init__(self, parser, source, face, options, segmenter=None, matte=None):
        self.matte = matte
        self.segmenter = segmenter
        self.parser = parser
        self.options = options
        self.reference = analyze(parser, source, face.kps) if face is not None else None
        self.target = None
        if self.reference is None:
            print("[RV] No usable reference hair. Skipping hair adjustments.")

    def locate(self, frame, kps):
        self.target = (
            analyze(self.parser, frame, kps)
            if self.reference is not None and kps is not None
            else None
        )

        if self.target is not None and self.segmenter is not None:
            from .hair_segmenter import extend

            self.target = extend(self.segmenter, frame, self.target)

    def apply(self, output, mask):
        target = self.target
        if target is None:
            return
        dst = output[target.roi]
        alpha = mask[target.roi]
        original = dst[..., :3].copy()
        # Refine only the final target. Head geometry and the reference
        # measurements must keep their original semantic masks.
        if self.matte is not None:
            target = replace(target, mask=self.matte.refine(original, target.mask))
        image = original.copy()
        coverage = np.zeros_like(alpha)
        if self.options.get("hair_color"):
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2Lab)
            change = (self.reference.tone - target.tone) * np.float32([100 / 255, 1, 1])
            lab += np.clip(change, [-40, -28, -28], [40, 28, 28]) * 0.85
            lab[..., 0] = lab[..., 0].clip(0, 100)
            color = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
            matte = cv2.GaussianBlur(
                target.mask, (0, 0), max(1, target.distance * 0.018)
            )
            coverage = (
                np.minimum(matte, target.mask)
                if self.segmenter is not None
                else matte * target.mask
            )
            image += (color - image) * coverage[..., None]
        if self.options.get("hair_volume"):
            warped, area = _volume(image, target, self.reference)
            image += (warped - image) * area[..., None]
            coverage = np.maximum(coverage, area)
        # Keep swapped skin, eyes, and other protected classes intact.
        protect = (1 - alpha) * (1 - target.protected)
        dst[..., :3] = original + (image - original) * protect[..., None]
        np.maximum(alpha, coverage * protect, out=alpha)
