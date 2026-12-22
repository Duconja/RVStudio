"""Offline INSwapper graph and batch probe. Never changes the installed model."""

from collections import Counter
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np

try:
    import torch  # Load the CUDA DLLs before ORT on Windows.
except ImportError:
    torch = None
import onnxruntime as ort
import onnx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'nodes'))
from accelerator import dynamic_session, verify_pixels, oom


def fingerprint(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def graph_info(path):
    model = onnx.load(str(path), load_external_data=False)
    g = model.graph
    # Only report small integer shape constants. Never export model weights.
    shapes = {}

    def shape(name, t):
        if (
            t.data_type == onnx.TensorProto.INT64
            and len(t.dims) == 1
            and t.dims[0] <= 8
            and t.data_location != onnx.TensorProto.EXTERNAL
        ):
            shapes[name] = tuple(onnx.numpy_helper.to_array(t).tolist())

    for t in g.initializer:
        shape(t.name, t)
    axes = Counter()
    for node in g.node:
        if node.op_type == "Constant":
            for a in node.attribute:
                if a.name == "value":
                    shape(node.output[0], a.t)
        if node.op_type in ("Reshape", "Expand", "Tile"):
            axes[f"{node.op_type} {shapes.get(node.input[1], 'computed')}"] += 1
    return dict(
        ops=Counter(n.op_type for n in g.node),
        shapes=axes,
        opsets=[entry.version for entry in model.opset_import],
    )


def run(path, output, limit, cpu):
    if path.resolve() == output.resolve() or output.suffix.lower() != ".json":
        raise ValueError("Choose a separate JSON output")
    data = {
        "sha256": fingerprint(path),
        "bytes": path.stat().st_size,
        "ort": ort.__version__,
        "onnx": onnx.__version__,
        "trials": [],
    }

    def save():
        output.write_text(json.dumps(data, indent=2), encoding="utf8")

    save()
    data["graph"] = graph_info(path)
    save()
    cuda = not cpu and "CUDAExecutionProvider" in ort.get_available_providers()
    providers = (
        ("CUDAExecutionProvider", "CPUExecutionProvider")
        if cuda
        else ("CPUExecutionProvider",)
    )
    if cuda and torch is not None and torch.cuda.is_available():
        data["gpu"] = torch.cuda.get_device_name(0)

    def sample_memory(record):
        if cuda and torch is not None and torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(0)
            record["device_used_MiB"] = (total - free) // 1048576
            record["device_free_MiB"] = free // 1048576

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.log_severity_level = 3
    session = ort.InferenceSession(
        str(path), sess_options=opts, providers=list(providers)
    )
    if session.get_providers()[0] != providers[0]:
        raise RuntimeError(
            "Requested provider unavailable. Check ONNX Runtime and CUDA libraries."
        )
    data["provider"] = providers[0]
    data["inputs"] = [i.shape for i in session.get_inputs()]
    data["outputs"] = [i.shape for i in session.get_outputs()]
    print(data, flush=True)
    save()
    inputs = session.get_inputs()
    image, source = sorted(inputs, key=lambda i: -len(i.shape))
    if image.shape[1:] != [3, 128, 128] or source.shape[1:] != [512]:
        raise ValueError("Expected INSwapper 128 and 512-dimensional identity")
    rng = np.random.default_rng(162)
    images = rng.random((limit, 3, 128, 128), dtype=np.float32)
    ids = rng.standard_normal((limit, 512), dtype=np.float32)
    ids /= np.linalg.norm(ids, axis=1, keepdims=True)
    ids[1::2] = ids[::2]

    def infer(sess, start, n):
        return sess.run(
            None,
            {
                image.name: images[start : start + n],
                source.name: ids[start : start + n],
            },
        )[0]

    def measure(sess, n):
        times = []
        for _ in range(3):
            start = time.perf_counter()
            infer(sess, 0, n)
            times.append(1000 * (time.perf_counter() - start) / n)
        return round(statistics.median(times), 3)

    print("Measuring original single calls...", flush=True)
    ref = np.concatenate([infer(session, i, 1) for i in range(limit)])
    data["original_ms_per_tile"] = measure(session, 1)
    sample_memory(data)
    save()
    del session
    gc.collect()
    for fixed in (False, True):
        for n in (2, 4, 8, 16):
            if n > limit:
                break
            row = {
                "variant": "fixed" if fixed else "dynamic",
                "batch": n,
                "passed": False,
            }
            data["trials"].append(row)
            print(row["variant"], n, flush=True)
            save()
            session = None
            try:
                session = dynamic_session(
                    path, path.stat().st_mtime_ns, providers, "0", n if fixed else 0
                )
                if session.get_providers()[0] != providers[0]:
                    raise RuntimeError("Provider changed")
                actual = infer(session, 0, n)
                sample_memory(row)
                verify_pixels(actual, ref[:n], 255, row, "swap")
                row["ms_per_tile"] = measure(session, n)
                row["speedup"] = round(
                    data["original_ms_per_tile"] / max(row["ms_per_tile"], 0.001), 3
                )
                row["passed"] = True
            except Exception as e:
                row["error"] = str(e).replace(str(path), "<model>")[:380]
            finally:
                del session
                if fixed:
                    dynamic_session.cache_clear()
                gc.collect()
                print(row, flush=True)
                save()
            if "error" in row and oom(RuntimeError(row["error"])):
                break
        dynamic_session.cache_clear()
        gc.collect()
    valid = [r for r in data["trials"] if r["passed"] and r["speedup"] > 1]
    data["fastest_verified"] = max(valid, key=lambda r: r["speedup"], default=None)
    data["complete"] = True
    save()
    print("Report:", output.resolve())


if __name__ == "__main__":
    root = ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        type=Path,
        nargs="?",
        default=Path(
            os.getenv(
                "RV_INSWAPPER",
                str(
                    root.parent.parent / "models" / "insightface" / "inswapper_128.onnx"
                ),
            )
        ),
    )
    parser.add_argument("--output", type=Path, default=root / "inswapper_report.json")
    parser.add_argument("--max-batch", type=int, choices=[2, 4, 8, 16], default=16)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    run(args.path, args.output, args.max_batch, args.cpu)
