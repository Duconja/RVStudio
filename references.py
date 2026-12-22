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
            }
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def extract(self, video, count=10, sampling="Interval start"):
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
                for n, frame in enumerate(container.decode(stream)):
                    check()
                    i = len(rows)
                    if n != indices[i]:
                        continue
                    rgb = frame.to_ndarray(format="rgb24")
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
                        dict(file=name, frame_index=n, seconds=round(times[n], 6))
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
            (staging / "frames.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            staging.rename(dest)
        print("[RV] Saved references:", dest)
        return {
            "ui": {"images": previews},
            "result": (batch, batch, sub + "/swapped/Photo"),
        }
