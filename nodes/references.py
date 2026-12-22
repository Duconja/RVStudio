"""Sample a video timeline and export a matched set of original and swapped photos."""

from array import array
from bisect import bisect_right
import json
import mmap
import os
import shutil
from pathlib import Path
import re
import tempfile
from uuid import uuid4

import av
import folder_paths
import numpy as np
from PIL import Image


def photo_buffer(shape):
    """Keep large CPU batches pageable, including on Windows. Torch owns the mapping."""
    import torch

    size = int(np.prod(shape))
    if size * 4 < 256 * 1024**2:
        return torch.empty(tuple(shape), dtype=torch.float32, device="cpu")

    directory = folder_paths.get_temp_directory()
    Path(directory).mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(directory).free < size * 4 + 128 * 1024**2:
        raise RuntimeError(
            "Insufficient ComfyUI temp space. Reduce the frame count or free disk space."
        )
    with tempfile.TemporaryFile(dir=directory) as file:
        if hasattr(os, "posix_fallocate"):
            import errno

            try:
                os.posix_fallocate(file.fileno(), 0, size * 4)
            except OSError as exc:
                if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP):
                    raise
        file.truncate(size * 4)
        mapping = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_WRITE)
    return torch.frombuffer(mapping, dtype=torch.float32).view(tuple(shape))


def timeline(path, check):
    # Container frame counts can be absent or wrong. Index presentation times,
    # not decoded pixels. Keep only selected RGB frames on the second pass.
    times = array("d")
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("This file contains no video stream.")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        period = 1 / float(stream.average_rate or 25)
        origin = None
        for frame in container.decode(stream):
            check()
            t = frame.time
            if t is not None and origin is None:
                origin = t - len(times) * period
            if t is None or (times and t - origin <= times[-1]):
                times.append(times[-1] + period if times else 0)
            else:
                times.append(t - origin)
            last_duration = float(
                (getattr(frame, "duration", 0) or 0) * stream.time_base
            )
    if not times:
        raise ValueError("No video frames could be decoded.")
    return times, times[-1] + (last_duration if last_duration > 0 else period)


def select_frames(times, duration, count, center):
    count = min(count, len(times))
    previous = -1
    for i in range(count):
        t = duration * (i + (0.5 if center else 0)) / count
        # Reserve one distinct frame for every remaining interval, even for VFR.
        pos = bisect_right(times, t + 1e-8) - 1
        previous = min(max(pos, previous + 1), len(times) - count + i)
        yield previous


def reference_detector():
    """Use ReActor's cached detector without loading a swapper or computing embeddings."""
    import sys
    from types import SimpleNamespace
    from .paths import find_reactor
    from .engine import largest

    path = find_reactor()
    if path not in sys.path:
        sys.path.insert(0, path)
    from scripts import reactor_swapper

    analysis = reactor_swapper.getAnalysisModel()
    detector = getattr(analysis, "models", {}).get("detection")

    def detect(bgr):
        if detector is None:
            return largest(analysis.get(bgr))
        boxes, points = detector.detect(bgr, input_size=(640, 640))
        if points is None or not len(boxes):
            return None
        return largest(
            SimpleNamespace(bbox=box[:4], kps=p) for box, p in zip(boxes, points)
        )

    return detect


def assess_frame(rgb, detect):
    """Return rejection reason and a fallback rank for the largest face."""
    import cv2
    from .detection import candidate, geometry

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    face = candidate(detect(bgr))
    if face is None:
        return "no_face", 0.0
    points, box, _ = face
    h, w = rgb.shape[:2]
    x, y, r, b = np.clip(box, 0, [w, h, w, h]).astype(int)
    if r <= x or b <= y:
        return "no_face", 0.0
    # Use the inner face at a fixed scale so sharp backgrounds cannot mask blur.
    gray = cv2.cvtColor(bgr[y:b, x:r], cv2.COLOR_BGR2GRAY)
    crop = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)[14:-14, 16:-16]
    sharpness = float(cv2.Laplacian(crop, cv2.CV_32F).var())
    risk = geometry(points)
    if risk >= 0.88:
        return "extreme_angle", 1.0 - risk + min(sharpness / 32, 1) * 0.25
    if sharpness < 32:
        return "blur", 1 + sharpness / 32
    return "accepted", 2.0


def picked_frames(frames, indices, ends, detect, check):
    i = 0
    best = None
    for n, frame in enumerate(frames):
        check()
        if n < indices[i]:
            continue
        rgb = frame.to_ndarray(format="rgb24")
        if detect is None:
            yield n, rgb, {}
        else:
            reason, rank = assess_frame(rgb, detect)
            if best is None or rank > best[0]:
                best = (rank, n, rgb, reason)
            if reason != "accepted" and n + 1 < ends[i]:
                continue
            _, picked, image, status = best
            if status != "accepted":
                print(
                    f"[RV] Reference {i + 1}: no suitable frame, using frame {picked} ({status})."
                )
            yield picked, image, dict(selection=status, checked=n - indices[i] + 1)
            best = None
        i += 1
        if i == len(indices):
            return


class ExtractReferences:
    CATEGORY = "RV Studio"
    FUNCTION = "extract"
    OUTPUT_NODE = True
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("images_to_save", "for_faceswap", "swapped_prefix")
    OUTPUT_TOOLTIPS = (
        "Optional extra Save Image connection. Originals are already saved.",
        "Connect to Image FaceSwap → original_photo.",
        "Connect to Save Image → filename_prefix for paired exports.",
    )
    DESCRIPTION = "Export evenly spaced PNG frames from the full video into output/references. Both image sockets share one chronological batch."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": (
                    "RV_VIDEO",
                    {
                        "tooltip": "Full clip from RV Load Video or a completed RV video render."
                    },
                ),
                "count": (
                    "INT",
                    {
                        "default": 10,
                        "min": 1,
                        "max": 100,
                        "tooltip": "One frame per interval. Short clips return at most one copy of each frame.",
                    },
                ),
                "sampling": (
                    ["Interval start", "Interval center"],
                    {
                        "tooltip": "For 10 frames, sample 0%, 10%, …, 90% or 5%, 15%, …, 95%."
                    },
                ),
                "advanced_selection": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Check the largest face for blur and extreme pose. Search forward until the interval ends. If none pass, keep the best available frame.",
                    },
                ),
            }
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def extract(
        self, video, count=10, sampling="Interval start", advanced_selection=False
    ):
        from comfy.model_management import (
            throw_exception_if_processing_interrupted as check,
        )
        from comfy.utils import ProgressBar

        if not 1 <= count <= 100 or sampling not in (
            "Interval start",
            "Interval center",
        ):
            raise ValueError("Select 1–100 frames and a supported sampling mode.")
        path = Path(video[0] if isinstance(video, tuple) else video)
        print("[RV] Indexing reference frames:", path.name)
        times, duration = timeline(path, check)
        indices = list(
            select_frames(times, duration, count, sampling == "Interval center")
        )
        print(
            f"[RV] {duration:.3f}s, {len(times)} frames. Exporting {len(indices)} of {count} requested references."
        )
        detect = reference_detector() if advanced_selection else None
        ends = []
        if advanced_selection:
            # Respect both the time boundary and the next reserved sample on VFR clips.
            from bisect import bisect_left

            for i, start in enumerate(indices):
                boundary = bisect_left(times, duration * (i + 1) / len(indices) - 1e-8)
                limit = indices[i + 1] if i + 1 < len(indices) else len(times)
                ends.append(min(limit, max(start + 1, boundary)))
        bar = ProgressBar(len(indices))
        output = Path(folder_paths.get_output_directory()).resolve()
        root = output / "references"
        root.mkdir(exist_ok=True, parents=True)
        if root.resolve().parent != output:
            raise ValueError("References folder must be inside ComfyUI output.")
        stem = re.sub(r"[^\w-]+", "_", path.stem)[:40].strip("_") or "video"
        dest = root / f"{stem}_{uuid4().hex[:10]}"
        sub = dest.relative_to(output).as_posix()
        rows = []
        previews = []
        with tempfile.TemporaryDirectory(dir=root) as temp:
            staging = Path(temp) / "run"
            originals = staging / "original"
            originals.mkdir(parents=True)
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                for n, rgb, details in picked_frames(
                    container.decode(stream), indices, ends, detect, check
                ):
                    i = len(rows)
                    if not i:
                        batch = photo_buffer((len(indices), *rgb.shape))
                    if tuple(batch.shape[1:]) != rgb.shape:
                        raise ValueError(
                            "Video resolution changed. Export a fixed-resolution clip first."
                        )
                    np.divide(rgb, 255, out=batch[i].numpy(), dtype=np.float32)
                    name = f"{i + 1:03d}_frame_{n:08d}.png"
                    Image.fromarray(rgb).save(originals / name, compress_level=2)
                    rows.append(
                        dict(
                            file=name,
                            frame_index=n,
                            seconds=round(times[n], 6),
                            **details,
                        )
                    )
                    previews.append(
                        dict(filename=name, subfolder=sub + "/original", type="output")
                    )
                    bar.update_absolute(i + 1)
                    if len(rows) == len(indices):
                        break
            if len(rows) != len(indices):
                raise ValueError(
                    "Video ended before all requested frames were decoded."
                )
            check()
            manifest = dict(
                video=path.name, sampling=sampling, requested=count, frames=rows
            )
            if advanced_selection:
                manifest["advanced_selection"] = True
            (staging / "frames.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            staging.rename(dest)
        print("[RV] Saved references:", dest)
        return {
            "ui": {"images": previews},
            "result": (batch, batch, sub + "/swapped/Photo"),
        }
