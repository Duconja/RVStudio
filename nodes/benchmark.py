"""Use the same decoded sample and a cold analysis cache for every candidate."""

import hashlib
import json
import time
import tempfile
import statistics
import os
from contextlib import closing
from .library import storage, atomic
from .pipeline import ordered, open_input, samples, render
from .performance import Stats
from .accelerator import oom, reclaim


def profile(cfg, mode, mask):
    import torch, onnxruntime

    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    params = [
        "180",
        gpu,
        torch.__version__,
        onnxruntime.__version__,
        onnxruntime.get_available_providers(),
        os.cpu_count(),
        mode,
        mask,
        *[
            cfg.get(k)
            for k in (
                "detection_mode",
                "detection_sensitivity",
                "crop_margin",
                "refinement",
                "boost",
                "restore",
                "dual",
                "soft",
                "temporal",
                "tracking",
                "smart_dual",
                "direct",
                "reserve",
                "restore_io",
                "sharpness",
                "min_span",
                "visibility",
                "adaptive",
            )
        ],
    ]
    return hashlib.sha256(json.dumps(params).encode()).hexdigest()[:20]


def apply_profile(cfg, key):
    if cfg.get("tuned") != key:
        return
    try:
        data = json.loads((storage() / ("profile-" + key + ".json")).read_text())
        for k in ("gpu_masks", "gpu_mesh", "lp_limit"):
            if k in data["best"]:
                cfg[k] = data["best"][k]
    except (KeyError, TypeError, OSError, ValueError):
        pass


def benchmark(source, start, cfg, key, mode, make, check, report):
    import torch

    with open_input(source, cfg) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate
        seconds = (
            float(stream.duration * stream.time_base)
            if stream.duration
            else (container.duration or 0) / 1e6
        )
        n = min(16, max(1, int((seconds - start) * float(rate))))
        resolution = [stream.width, stream.height]
        frames = list(samples(container, stream, start, rate, n, check))
    if len(frames) < 2:
        raise ValueError("Choose an earlier frame for the benchmark.")
    n = len(frames)
    table = []
    cuda = torch.cuda.is_available()

    def measure(opts):
        check()
        trial = dict(cfg, cache=False, frames=n, preview="", resolution=resolution)
        trial.update(opts)
        trial.pop("model_limits", None)
        trial.pop("effective_batch", None)
        size = trial["batch_size"]
        stats = Stats()
        process = None
        try:
            process = make(trial, stats)

            def run(data):
                with closing(ordered(iter(data), process, size, check)) as results:
                    return sum(int(found) for _, found, _ in results)

            run(frames[: min(size, len(frames))])
            durations = []
            hit_counts = []
            stats.reset()
            for _ in range(2):
                if hasattr(process, "reset"):
                    process.reset()
                if cuda:
                    torch.cuda.synchronize()
                t = time.perf_counter()
                hit_counts.append(run(frames))
                if cuda:
                    torch.cuda.synchronize()
                durations.append(time.perf_counter() - t)
                stats.sample()
            hits = min(hit_counts)
            elapsed = statistics.median(durations)
            if not hits:
                raise ValueError("Benchmark found no face. Choose a visible face.")
            row = dict(
                opts,
                fps=round(len(frames) / elapsed, 3),
                hits=hits,
                runs_fps=[round(n / d, 3) for d in durations],
                timings=stats.report(2 * n, trial, log=False),
                limits=trial.get("model_limits"),
                effective=trial.get("effective_batch", size),
            )
            table.append(row)
            print(
                "[RV] Benchmark",
                {k: v for k, v in row.items() if k != "timings"},
                flush=True,
            )
            report({"trial": row})
        except Exception as e:
            if not oom(e):
                raise
            print("[RV] Benchmark candidate out of memory", opts)
            reclaim()
        finally:
            if process:
                process.close()

    measure(dict(processing="Legacy", batch_size=2))
    for size in (2, 4, 8, 16):
        if size <= n:
            measure(
                dict(
                    processing="True Batch",
                    batch_size=size,
                    gpu_masks=cuda,
                    gpu_mesh=False,
                    lp_limit=2,
                )
            )

    def best(batch=False):
        eligible = [r for r in table if not batch or r["processing"] == "True Batch"]
        if not eligible:
            raise RuntimeError("No usable benchmark configuration.")
        return max(eligible, key=lambda r: (r["hits"], r["fps"]))

    if cuda and any(r["processing"] == "True Batch" for r in table):
        variants = [("gpu_masks", False)]
        if mode == "Balanced":
            variants.append(("gpu_mesh", True))
        if mode == "LivePortrait":
            variants.extend([("lp_limit", 1), ("lp_limit", 4)])
        for k, v in variants:
            opts = {
                a: b
                for a, b in best(True).items()
                if a
                in ("processing", "batch_size", "gpu_masks", "gpu_mesh", "lp_limit")
            }
            opts[k] = v
            measure(opts)
    result = {"best": best(), "trials": table, "frames": len(frames), "key": key}
    # Verify the winner with actual decode, audio and encode. Keep it separate
    # from the processing-only ranking and never add a file to the output folder.
    winner = {
        k: v
        for k, v in result["best"].items()
        if k in ("processing", "batch_size", "gpu_masks", "gpu_mesh", "lp_limit")
    }
    final = dict(cfg, cache=False, preview="", export=dict(cfg.get("export", {})))
    final.update(winner)
    stats = Stats()

    class Progress:
        def __init__(self, total):
            pass

        def update_absolute(self, i):
            pass

    with tempfile.TemporaryDirectory() as temp:
        render(
            source,
            temp,
            start,
            n / float(rate),
            0,
            winner["batch_size"],
            lambda: make(final, stats),
            check,
            Progress,
            final,
            stats,
        )
    result["end_to_end"] = final["stats"]
    atomic(storage() / ("profile-" + key + ".json"), json.dumps(result).encode())
    return result
