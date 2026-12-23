"""Lightweight camera finishes for ComfyUI RGB images. All processing is in float."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Look:
    # Grain amplitudes in 8-bit levels at strength 0.5. Other values are gains.
    grain: float
    chroma: float = 0
    size: float = 1
    detail: float = 0
    contrast: float = 0
    saturation: float = 0
    warmth: float = 0
    fade: float = 0
    vignette: float = 0
    fringe: float = 0
    glow: float = 0
    hdr: float = 0
    flash: float = 0
    mono: bool = False


LOOKS = {
    "DSLR": Look(1.65, 0.32, detail=0.15, contrast=0.12, warmth=0.012, vignette=0.105),
    "Phone": Look(1.35, 0.45, detail=0.45, saturation=0.065, hdr=0.16, vignette=0.025),
    "Phone HDR": Look(1.1, 0.32, detail=0.55, saturation=0.12, hdr=0.39),
    "Digital Compact": Look(
        3.1,
        1.55,
        detail=0.34,
        contrast=0.2,
        saturation=0.1,
        warmth=-0.026,
        vignette=0.125,
        fringe=0.52,
    ),
    "Direct Flash": Look(
        2.7,
        0.8,
        detail=0.24,
        contrast=0.23,
        warmth=-0.014,
        vignette=0.17,
        flash=0.2,
        fringe=0.24,
    ),
    "High ISO": Look(
        6.2, 3.6, detail=-0.12, saturation=-0.06, fade=0.012, vignette=0.09
    ),
    "35mm Film": Look(
        3.7,
        0.7,
        1.35,
        detail=-0.17,
        contrast=0.18,
        warmth=0.035,
        fade=0.03,
        vignette=0.13,
        glow=0.24,
    ),
    "16mm Film": Look(
        5.8,
        1.1,
        2.1,
        detail=-0.29,
        contrast=0.22,
        saturation=-0.09,
        warmth=0.026,
        fade=0.04,
        vignette=0.19,
        fringe=0.38,
        glow=0.36,
    ),
    "Instant Film": Look(
        3.4,
        0.9,
        1.65,
        detail=-0.32,
        saturation=-0.17,
        warmth=0.048,
        fade=0.075,
        vignette=0.185,
        fringe=0.3,
        glow=0.35,
    ),
    "Cinema": Look(
        2.4,
        0.4,
        1.35,
        detail=-0.1,
        contrast=0.24,
        saturation=-0.09,
        warmth=0.044,
        fade=0.019,
        vignette=0.14,
        glow=0.33,
    ),
    "B&W Film": Look(
        4.2, size=1.45, contrast=0.32, fade=0.014, vignette=0.145, mono=True
    ),
    "Grain Only": Look(3.8, size=1.3),
}


def _blur(plane, radius):
    # Downsample for large radii so wide local tone mapping stays inexpensive.
    h, w = plane.shape
    step = max(1, int(radius / 2))
    if step == 1:
        return cv2.GaussianBlur(plane, (0, 0), radius)
    small = cv2.resize(
        plane, (max(1, w // step), max(1, h // step)), interpolation=cv2.INTER_AREA
    )
    small = cv2.GaussianBlur(small, (0, 0), radius / step)
    return cv2.resize(small, (w, h))


def _lens(rgb, luma, look, amount, scale):
    h, w = rgb.shape[:2]
    if look.fringe:
        # Slightly different red and blue magnification around the optical axis.
        delta = look.fringe * amount * scale / (max(h, w) * 0.5)
        for channel, sign in ((0, 1), (2, -1)):
            matrix = cv2.getRotationMatrix2D(
                ((w - 1) / 2, (h - 1) / 2), 0, 1 + sign * min(delta, 0.05)
            )
            rgb[..., channel] = cv2.warpAffine(
                rgb[..., channel], matrix, (w, h), borderMode=cv2.BORDER_REPLICATE
            )
    if look.flash or look.vignette:
        x = (np.arange(w, dtype=np.float32) - (w - 1) / 2) / w
        y = (np.arange(h, dtype=np.float32) - (h - 1) / 2) / h
        r2 = 2 * (y[:, None] ** 2 + x**2)
        gain = 1 - look.vignette * amount * r2**2
        if look.flash:
            # Preserve highlight detail as the simulated flash falls off.
            gain += look.flash * amount * np.exp(-4 * r2) * (1 - luma**4)
        rgb *= gain[..., None]


def _develop(rgb, y, look, amount, scale):
    # Work on luminance so sharpening doesn't sharpen colour noise.
    tone = y.copy()
    if look.detail:
        edges = y - _blur(y, 0.85 * scale)
        tone += look.detail * amount * np.clip(edges, -0.115, 0.115)
    if look.hdr:
        local = _blur(y, 16 * scale)
        tone += look.hdr * amount * (0.53 - local) * (4 * y * (1 - y))
    if look.contrast:
        tone += look.contrast * amount * y * (1 - y) * (2 * y - 1)
    if look.fade:
        tone += look.fade * amount * (1 - 1.65 * y)

    rgb -= y[..., None]
    rgb *= max(0, 1 - amount) if look.mono else 1 + look.saturation * amount
    rgb += tone[..., None]
    if look.warmth:
        # Split the tint between cooler shadows and warmer highlights.
        tint = look.warmth * amount * (y - 0.28)
        rgb[..., 0] += tint
        rgb[..., 2] -= tint
    if look.glow:
        bright = np.maximum(y - 0.7, 0)
        spill = np.maximum(_blur(bright, 6 * scale) - bright, 0)
        rgb += spill[..., None] * (look.glow * amount * np.float32([1, 0.53, 0.3]))


def _grain(rgb, y, look, amount, scale, index):
    h, w = y.shape
    # Use a private stream so comparisons at different strengths keep the same grain.
    rng = np.random.default_rng(76543 + index)

    def field(size):
        size = max(1.0, size)
        shape = max(1, round(h / size)), max(1, round(w / size))
        noise = rng.standard_normal(shape, dtype=np.float32)
        if shape != (h, w):
            noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
        return noise

    # Suppress grain in clipped whites and deep blacks. Add coarser sensor
    # colour noise mostly in shadows, keeping its contribution to luma small.
    envelope = (0.2 + 3.2 * y * (1 - y)) * (amount / 255)
    grain = field(look.size * scale)
    grain *= look.grain * envelope
    rgb += grain[..., None]
    if look.chroma:
        envelope *= look.chroma * (1.6 - 1.3 * y)
        for channel, weight in ((0, 0.297), (2, 0.101)):
            noise = field(2 * scale)
            noise *= envelope
            rgb[..., channel] += noise
            rgb[..., 1] -= weight * noise


def _finish(rgb, look, strength, index):
    # 0.5 gives the calibrated profile, 1.0 triples the effect.
    amount = strength * (1 + 2 * strength)
    scale = min(3.0, max(0.8, min(rgb.shape[:2]) / 1080))
    np.clip(rgb, 0, 1, out=rgb)
    y = cv2.transform(rgb, np.float32([[0.2126, 0.7152, 0.0722]]))
    if look is not LOOKS["Grain Only"]:
        _develop(rgb, y, look, amount, scale)
        _lens(rgb, y, look, amount, scale)
    _grain(rgb, y, look, amount, scale, index)
    np.clip(rgb, 0, 1, out=rgb)


class CameraRealism:
    """Studio FX. The original ComfyUI registration key stays stable for saved graphs."""

    profiles = LOOKS
    default_effect = "DSLR"
    finish = staticmethod(_finish)
    effect_tip = "Pick a camera or film look. Grain Only adds texture without changing the colour grade. Off bypasses processing."

    CATEGORY = "RV Studio"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    DESCRIPTION = (
        "Finish a photo or image batch with a camera or film look. No model required."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": (
                    "IMAGE",
                    {
                        "tooltip": "A photo or batch, ideally after resizing or face restoration."
                    },
                ),
                "effect": (
                    ["Off", *cls.profiles],
                    {
                        "default": cls.default_effect,
                        "tooltip": cls.effect_tip,
                    },
                ),
                "strength": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "round": 0.05,
                        "display": "slider",
                        "tooltip": "0 preserves the original. Start at 0.50 for a natural finish. 1.00 exaggerates the effect.",
                    },
                ),
            }
        }

    def apply(self, image, effect, strength):
        import torch

        if effect == "Off" or strength == 0:
            return (image,)
        if not 0 <= strength <= 1 or effect not in self.profiles:
            raise ValueError("Choose a camera effect and a strength from 0 to 1.")
        if (
            image.ndim != 4
            or image.shape[-1] not in (3, 4)
            or not image.is_floating_point()
        ):
            raise ValueError(
                "RV Studio expects a floating-point RGB or RGBA IMAGE batch."
            )

        if len(image) > 1:
            from comfy.model_management import throw_exception_if_processing_interrupted

        result = torch.empty_like(image, memory_format=torch.contiguous_format)
        for i, frame in enumerate(image.detach()):
            if len(image) > 1:
                throw_exception_if_processing_interrupted()
            target = result[i, ..., :3]
            # Standard CPU RGB tensors can be processed directly in the output.
            if (
                target.device.type == "cpu"
                and target.dtype == torch.float32
                and target.is_contiguous()
            ):
                target.copy_(frame[..., :3])
                rgb = target
            else:
                rgb = frame[..., :3].to(
                    device="cpu",
                    dtype=torch.float32,
                    copy=True,
                    memory_format=torch.contiguous_format,
                )
            self.finish(rgb.numpy(), self.profiles[effect], float(strength), i)
            if rgb is not target:
                target.copy_(rgb)
        if image.shape[-1] == 4:
            result[..., 3].copy_(image.detach()[..., 3])
        return (result,)
