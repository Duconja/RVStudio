"""Simulated phone optics, sensor, image processing and sharing compression."""

from dataclasses import dataclass
from zlib import crc32

import cv2
import numpy as np

from .camera import CameraRealism


@dataclass(frozen=True)
class Phone:
    # Values at the slider midpoint, in working pixels and 8-bit noise units.
    resolution: float
    jpeg: int
    noise: float
    softness: float
    denoise: float
    sharpen: float
    exposure: float = 0
    warmth: float = 0
    color: float = 0
    vignette: float = 0
    motion: float = 0
    distortion: float = 0
    flash: float = 0
    smooth_skin: float = 0
    sharing: bool = False


PHONES = {
    "Casual Phone": Phone(
        0.72,
        86,
        3,
        0.40,
        0.25,
        0.26,
        exposure=0.035,
        warmth=0.013,
        color=0.036,
        vignette=0.05,
        motion=0.13,
    ),
    "Budget Android": Phone(
        0.60,
        74,
        5,
        0.58,
        0.54,
        0.58,
        exposure=0.055,
        warmth=-0.029,
        color=0.105,
        vignette=0.085,
        motion=0.21,
    ),
    "Old iPhone": Phone(
        0.69,
        82,
        3.8,
        0.50,
        0.27,
        0.32,
        exposure=0.048,
        warmth=0.047,
        color=0.052,
        vignette=0.09,
        motion=0.16,
    ),
    "Front Camera": Phone(
        0.63,
        79,
        3.6,
        0.63,
        0.39,
        0.15,
        exposure=0.075,
        warmth=0.019,
        color=-0.065,
        vignette=0.062,
        motion=0.12,
        distortion=0.014,
        smooth_skin=0.47,
    ),
    "Low Light Phone": Phone(
        0.78,
        81,
        13,
        0.54,
        0.38,
        0.31,
        exposure=-0.32,
        warmth=-0.062,
        color=-0.09,
        vignette=0.13,
        motion=0.36,
    ),
    "Phone Flash": Phone(
        0.79,
        85,
        4.2,
        0.37,
        0.23,
        0.43,
        exposure=-0.15,
        warmth=-0.042,
        vignette=0.18,
        flash=0.46,
    ),
    "Social Media": Phone(0.70, 77, 0, 0.24, 0.09, 0.36, color=0.043, sharing=True),
    "Messenger": Phone(0.49, 60, 0, 0.34, 0.18, 0.11, sharing=True),
    "Digital Zoom": Phone(0.38, 77, 4.4, 0.42, 0.35, 0.78, color=0.024, motion=0.23),
    "Cheap Webcam": Phone(
        0.43,
        62,
        8,
        0.81,
        0.22,
        0.2,
        exposure=-0.067,
        warmth=-0.075,
        color=-0.16,
        vignette=0.16,
        motion=0.28,
        distortion=0.009,
    ),
}


def _jpeg(rgb, quality):
    # OpenCV's default JPEG sampling is 4:2:0. Request it explicitly where supported.
    flags = [cv2.IMWRITE_JPEG_QUALITY, quality]
    if hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR_420"):
        flags += [
            cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
            cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420,
        ]
    bgr = cv2.cvtColor(np.rint(rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    ok, data = cv2.imencode(".jpg", bgr, flags)
    if not ok:
        raise RuntimeError("Could not encode the simulated camera JPEG.")
    decoded = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255


def _capture(rgb, p, amount, scale, rng):
    h, w = rgb.shape[:2]
    x = (np.arange(w, dtype=np.float32) - (w - 1) / 2) / w
    y = (np.arange(h, dtype=np.float32) - (h - 1) / 2) / h
    radius = 2 * (x**2 + y[:, None] ** 2)
    if p.distortion:
        factor = 1 - p.distortion * amount * radius
        rgb = cv2.remap(
            rgb,
            x * w * factor + (w - 1) / 2,
            y[:, None] * h * factor + (h - 1) / 2,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    gain = (2 ** (p.exposure * amount)) * (1 - p.vignette * amount * radius**2)
    if p.flash:
        gain += p.flash * amount * np.exp(-5 * radius)
    tint = amount * (p.warmth + rng.uniform(-0.006, 0.006))
    rgb *= gain[..., None]
    rgb *= np.float32([1 + tint, 1, 1 - tint])
    # A weak lens is softer towards the corners.
    soft = cv2.GaussianBlur(rgb, (0, 0), max(0.55, p.softness * scale * amount))
    blend = np.minimum(
        1, (p.softness * scale * amount / 0.55) ** 2 * (0.85 + 0.6 * radius)
    )
    rgb += (soft - rgb) * blend[..., None]
    if p.motion:
        # Short horizontal or diagonal exposure, centred to avoid shifting the frame.
        theta = rng.uniform(0, np.pi)
        direction = np.float32([np.cos(theta), np.sin(theta)])
        kernel = np.zeros((3, 3), np.float32)
        dx, dy = np.rint(direction).astype(int)
        kernel[1 + dy, 1 + dx] = kernel[1 - dy, 1 - dx] = 0.5
        smear = min(0.85, p.motion * amount)
        rgb = cv2.addWeighted(rgb, 1 - smear, cv2.filter2D(rgb, -1, kernel), smear, 0)
    np.clip(rgb, 0, 1, out=rgb)
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Read noise is more visible in shadows. Colour speckles span several pixels.
    amplitude = p.noise * amount / 255 * (1.55 - 1.16 * luma)
    rgb += (rng.standard_normal((h, w), dtype=np.float32) * amplitude)[..., None]
    for c in (0, 2):
        noise = rng.standard_normal((max(1, h // 3), max(1, w // 3)), dtype=np.float32)
        rgb[..., c] += cv2.resize(noise, (w, h)) * amplitude * 0.86
    return rgb


def _process(rgb, p, amount):
    denoise = min(0.92, p.denoise * amount)
    # Smooth low-contrast detail while keeping strong edges for the sharpening pass.
    smooth = cv2.bilateralFilter(rgb, 5, 0.11 + 0.065 * amount, 1.45)
    if p.smooth_skin:
        red, green, blue = cv2.split(rgb)
        warm = np.clip(12 * (red - blue), 0, 1) * np.clip(14 * (red - green), 0, 1)
        denoise = np.minimum(0.97, denoise + p.smooth_skin * amount * warm)[..., None]
    rgb += (smooth - rgb) * denoise
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detail = y - cv2.GaussianBlur(y, (0, 0), 0.95)
    rgb += (np.clip(detail, -0.095, 0.095) * p.sharpen * amount)[..., None]
    if p.color:
        rgb += (rgb - y[..., None]) * (p.color * amount)
    return np.clip(rgb, 0, 1, out=rgb)


def _finish_phone(rgb, p, strength, index):
    h, w = rgb.shape[:2]
    amount = strength * (1 + 2 * strength)
    scale = min(2.0, max(0.8, min(w, h) / 1024))
    np.clip(rgb, 0, 1, out=rgb)
    # Preserve a clean copy for gradual fade-in of discrete resampling and JPEG.
    if p.sharing:
        # These profiles simulate recompression of an existing camera JPEG.
        work = _jpeg(rgb, 95)
    else:
        sample = rgb[:: max(h // 32, 1), :: max(w // 32, 1)]
        seed = crc32((sample * 255).astype(np.uint8).tobytes())
        rng = np.random.default_rng([seed, index])
        work = _capture(rgb.copy(), p, amount, scale, rng)
    ratio = max(0.16, p.resolution**amount)
    size = (max(1, round(w * ratio)), max(1, round(h * ratio)))
    work = cv2.resize(work, size, interpolation=cv2.INTER_AREA)
    work = _process(work, p, amount)
    quality = max(18, round(100 - (100 - p.jpeg) * amount**0.86))
    work = _jpeg(work, quality)
    work = cv2.resize(work, (w, h), interpolation=cv2.INTER_CUBIC)
    weight = min(1.0, strength * 2)
    cv2.addWeighted(rgb, 1 - weight, work, weight, 0, dst=rgb)
    np.clip(rgb, 0, 1, out=rgb)


class PhoneCameraFX(CameraRealism):
    DESCRIPTION = "Simulate phone capture or sharing compression on an image or batch, keeping the original size."
    profiles = PHONES
    default_effect = "Casual Phone"
    effect_tip = "Choose a phone camera, digital zoom or sharing compression. Off preserves the input exactly."
    finish = staticmethod(_finish_phone)
