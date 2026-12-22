"""Bounded model batches, device buffers and safe ONNX fallbacks."""

import cv2
import weakref
import hashlib
from threading import Lock
from functools import lru_cache
import numpy as np


def oom(exc):
    return isinstance(exc, MemoryError) or any(
        s in str(exc).lower()
        for s in (
            "out of memory",
            "failed to allocate",
            "cuda_error_out_of_memory",
            "cudamalloc",
            "bad_alloc",
            "cuda failure 2:",
        )
    )


def reclaim():
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Batches:
    def __init__(self, cfg, stats):
        import torch

        size = min(cfg["batch_size"], cfg.get("frames", 32))
        cuda = torch.cuda.is_available()
        free = torch.cuda.mem_get_info()[0] // 1048576 if cuda else 0
        self.reserve = cfg.get("reserve", 2048)
        self.adaptive = cuda and cfg.get("adaptive", True)
        budget = max(1, free - self.reserve) if self.adaptive else 65536
        self.costs = {
            "swap": 200,
            "parse": 480,
            "mesh": 128,
            "portrait": 1600,
            "restore": 3600 if cfg.get("restore") == "GPEN 1024" else 1800,
            "xseg": 280,
        }
        if hasattr(stats, "flags"):
            stats.flags["reserve_mib"] = self.reserve if self.adaptive else 0
        self.limits = cfg["model_limits"] = {
            "swap": min(
                32,
                size * (cfg.get("boost", 128) // 128) ** 2,
                max(1, budget // 200) if cuda else 16,
            ),
            "parse": min(2 * size, 8, max(1, budget // 480) if cuda else 4),
            "xseg": min(size, 8, max(1, budget // 280) if cuda else 4),
            "mesh": min(2 * size, 16),
            "restore": min(
                size, 2, max(1, budget // self.costs["restore"]) if cuda else 2
            ),
            "portrait": min(
                size,
                min(4, max(1, int(cfg.get("lp_limit", 2)))),
                max(1, budget // 1600) if cuda else 2,
            ),
        }
        self.stats = stats
        print(
            "[RV] True Batch limits", self.limits, "free MiB", free if cuda else "CPU"
        )

    def map(self, name, items, run):
        out = []
        if self.adaptive and len(items) > 1 and self.limits[name] > 1:
            import torch

            budget = torch.cuda.mem_get_info()[0] // 1048576 - self.reserve
            limit = max(1, budget // self.costs[name])
            if limit < self.limits[name]:
                self.limits[name] = limit
                self.stats.counts[name + "_vram_reductions"] += 1
        while len(out) < len(items):
            part = items[len(out) : len(out) + self.limits[name]]
            try:
                with self.stats.stage("batch_" + name):
                    result = run(part)
                    if len(result) != len(part):
                        raise ValueError("Unexpected output batch size")
            except Exception as exc:
                if len(part) == 1:
                    raise
                if not oom(exc) and name == "portrait":
                    raise
                self.limits[name] = max(1, len(part) // 2) if oom(exc) else 1
                if hasattr(self.stats, "flags"):
                    self.stats.flags[name + "_last_retry"] = str(exc)[:180]
                    if name == "restore" and not oom(exc):
                        self.stats.flags["restore_validation"] = "failed"
                self.stats.counts[name + "_retries"] += 1
                if oom(exc):
                    self.stats.counts["oom_retries"] += 1
                print("[RV]", name, "retry batch", self.limits[name], str(exc)[:180])
            else:
                if hasattr(self.stats, "batch"):
                    self.stats.batch(name, len(part))
                out.extend(result)
                self.stats.counts[name + "_items"] += len(part)
                continue
            reclaim()
        return out


class Transfers:
    """One owner per inference lane. Synchronize at ORT and host-read boundaries."""

    def __init__(self):
        self.buffers = {}
        self.streams = {}

    def upload(self, x, device, slot=0):
        import torch

        src = torch.from_numpy(np.ascontiguousarray(x))
        if device.type != "cuda":
            return src
        if device not in self.streams:
            self.streams[device] = torch.cuda.Stream(device=device)
        stream = self.streams[device]
        buf, event = self.buffers.get(slot, (None, None))
        if event is not None and not event.query():
            event.synchronize()
        if buf is None or buf.numel() < src.numel() or buf.dtype != src.dtype:
            buf = torch.empty(src.numel(), dtype=src.dtype, pin_memory=True)
        view = buf[: src.numel()].view_as(src)
        view.copy_(src)
        with torch.cuda.stream(stream):
            tensor = view.to(device, non_blocking=True)
            event = stream.record_event()
        self.buffers[slot] = (buf, event)
        current = torch.cuda.current_stream(device)
        current.wait_event(event)
        tensor.record_stream(current)
        return tensor

    def download(self, tensor):
        import torch

        if not tensor.is_cuda:
            return tensor.numpy()
        buf, _ = self.buffers.get("out", (None, None))
        if buf is None or buf.numel() < tensor.numel() or buf.dtype != tensor.dtype:
            buf = torch.empty(tensor.numel(), dtype=tensor.dtype, pin_memory=True)
            self.buffers["out"] = (buf, None)
        view = buf[: tensor.numel()].view_as(tensor)
        view.copy_(tensor, non_blocking=True)
        torch.cuda.current_stream(tensor.device).synchronize()
        return view.numpy().copy()


def cuda_device(session):
    import torch

    if (
        torch.cuda.is_available()
        and session.get_providers()[0] == "CUDAExecutionProvider"
    ):
        return torch.device(
            "cuda",
            int(
                session.get_provider_options()["CUDAExecutionProvider"].get(
                    "device_id", 0
                )
            ),
        )


def bound(session, inputs, output, shape):
    import torch

    device = next(iter(inputs.values())).device
    io = session.io_binding()
    for name, x in inputs.items():
        assert x.is_contiguous() and x.dtype == torch.float32
        io.bind_input(
            name, "cuda", device.index, np.float32, tuple(x.shape), x.data_ptr()
        )
    y = torch.empty(shape, device=device, dtype=torch.float32)
    io.bind_output(output, "cuda", device.index, np.float32, tuple(shape), y.data_ptr())
    torch.cuda.current_stream(device).synchronize()
    session.run_with_iobinding(io)
    io.synchronize_outputs()
    return y


@lru_cache(maxsize=1)
def dynamic_session(path, stamp, providers, device_id, fixed=0):
    """Change only batch axes and per-sample reshape constants in a private copy."""
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper

    graph_model = onnx.load(str(path), load_external_data=False)
    g = graph_model.graph
    if any(i.data_location == onnx.TensorProto.EXTERNAL for i in g.initializer):
        raise ValueError("External weights require original session")
    for item in [*g.input, *g.output]:
        if item.name in {i.name for i in g.initializer}:
            continue
        axis = item.type.tensor_type.shape.dim[0]
        if fixed:
            axis.dim_value = fixed
        else:
            axis.dim_param = "rv_batch"
    del g.value_info[:]
    constants = {i.name: i for i in g.initializer}
    for node in g.node:
        if (
            node.op_type == "Constant"
            and node.attribute
            and node.attribute[0].name == "value"
        ):
            constants[node.output[0]] = node.attribute[0].t
        if node.op_type == "Reshape" and node.input[1] in constants:
            shape = numpy_helper.to_array(constants[node.input[1]])
            if (
                shape.ndim == 1
                and len(shape) == 4
                and shape[0] == 1
                and tuple(shape[2:]) == (1, 1)
                and (shape[1] > 1 or shape[1] == -1)
            ):
                name = "rv_shape_" + str(len(g.initializer))
                g.initializer.append(
                    numpy_helper.from_array(
                        np.array([fixed, *shape[1:]], np.int64), name
                    )
                )
                node.input[1] = name
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    providers = [
        (p, {"device_id": device_id}) if p == "CUDAExecutionProvider" else p
        for p in providers
    ]
    return ort.InferenceSession(
        graph_model.SerializeToString(), sess_options=opts, providers=providers
    )


_validated = weakref.WeakKeyDictionary()
_validation_lock = Lock()


def verify_pixels(actual, ref, scale, flags, key):
    """Compare each sample independently, before quantization or clipping."""
    flags[key + "_shapes"] = [list(ref.shape), list(actual.shape)]
    if actual.shape != ref.shape or not (
        np.isfinite(actual).all() and np.isfinite(ref).all()
    ):
        raise ValueError(key + " shape mismatch or nonfinite output")
    errors = (
        np.abs(actual.astype(np.float32) - ref.astype(np.float32)).reshape(len(ref), -1)
        * scale
    )
    mean = float(errors.mean(axis=1).max())
    p99 = float(np.percentile(errors, 99, axis=1).max())
    peak = float(errors.max())
    flags[key + "_error_8bit"] = dict(
        mean=round(mean, 5), p99=round(p99, 5), peak=round(peak, 5)
    )
    # A single outlier could reject an otherwise subpixel-equivalent CUDA batch.
    if mean > 0.15 or p99 > 1 or peak > 2:
        raise ValueError(
            f"{key} verification failed (8-bit mean={mean:.4f}, p99={p99:.4f}, max={peak:.4f})"
        )


class Swapper:
    def __init__(self, model, identity, path, runner):
        self.runner = runner
        self.model = model
        self.session = self.original = model.session
        self.names = model.input_names
        self.output = model.output_names[0]
        latent = np.dot(identity.normed_embedding.reshape(1, -1), model.emap)
        self.vec = (latent / max(np.linalg.norm(latent), 1e-9)).astype(np.float32)
        self.vectors = np.repeat(self.vec, 32, axis=0)
        self.gpu_vec = None
        self.transfer = Transfers()
        self.validated = False
        providers = tuple(self.session.get_providers())
        print("[RV] INSwapper", providers, [i.shape for i in self.session.get_inputs()])
        if runner.limits["swap"] > 1 and any(
            i.shape[0] == 1 for i in self.session.get_inputs()
        ):
            try:
                if providers[0] not in (
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ):
                    raise ValueError("Unsupported dynamic provider")
                device = (
                    self.session.get_provider_options()
                    .get("CUDAExecutionProvider", {})
                    .get("device_id", "0")
                )
                self.session = dynamic_session(
                    path, path.stat().st_mtime_ns, providers, device
                )
                if self.session.get_providers()[0] != providers[0]:
                    raise ValueError("Provider changed")
            except Exception as e:
                self.fallback(e)
        self.device = cuda_device(self.session)
        self.signature = (tuple(providers), hashlib.sha256(self.vec).digest())
        with _validation_lock:
            self.validated = _validated.get(self.session) == self.signature
        if hasattr(runner.stats, "flags"):
            runner.stats.flags["swap_validation"] = (
                "cached"
                if self.validated
                else ("failed" if "swap_fallback" in runner.stats.flags else "not run")
            )
            runner.stats.flags["swap_cuda_binding"] = bool(self.device)

    def fallback(self, reason):
        print("[RV] INSwapper using original batch 1:", str(reason)[:200])
        if self.session is not self.original:
            dynamic_session.cache_clear()
        self.session = self.original
        self.runner.limits["swap"] = 1
        if hasattr(self.runner.stats, "flags"):
            self.runner.stats.flags["swap_fallback"] = str(reason)[:150]
            self.runner.stats.flags.update(
                swap_validation="failed", swap_cuda_binding=False
            )
        self.device = None

    def raw(self, session, blob):
        return session.run(
            [self.output], dict(zip(self.names, (blob, self.vectors[: len(blob)])))
        )[0]

    def validate(self, faces=None):
        # Distinct inputs catch accidental broadcasting of the first face.
        probes = np.random.default_rng(16).random((2, 3, 128, 128), dtype=np.float32)
        flags = getattr(self.runner.stats, "flags", {})
        flags["swap_probe"] = "synthetic"
        if faces:
            # Avoid out-of-distribution noise for normal inference. A rotated
            # copy keeps the samples distinct even for adjacent identical frames.
            crop = faces[0]
            pair = cv2.dnn.blobFromImages(
                [crop, cv2.rotate(crop, cv2.ROTATE_180)],
                1 / 255,
                (128, 128),
                swapRB=True,
            )
            if np.mean(np.abs(pair[0] - pair[1])) > 0.03:
                probes = pair
                flags["swap_probe"] = "crop and rotation"
        ref = np.concatenate([self.raw(self.original, p[None]) for p in probes])
        actual = self.raw(self.session, probes)
        verify_pixels(actual, ref, 255, flags, "swap")
        self.validated = True
        with _validation_lock:
            _validated[self.session] = self.signature
        flags["swap_validation"] = "passed"
        print("[RV] Verified INSwapper batch against two single calls")

    def predict(self, faces):
        n = len(faces)
        if (n > 1 or self.session is not self.original) and not self.validated:
            try:
                with self.runner.stats.stage("swap_validate"):
                    self.validate(faces)
            except Exception as e:
                self.fallback(e)
                if n > 1:
                    raise ValueError("Cannot validate dynamic INSwapper") from e
        if self.device:
            try:
                import torch

                if self.gpu_vec is None:
                    self.gpu_vec = torch.from_numpy(self.vectors).to(self.device)
                x = self.transfer.upload(np.stack(faces), self.device)
                x = x.permute(0, 3, 1, 2).flip(1).contiguous().float().div_(255)
                y = bound(
                    self.session,
                    {self.names[0]: x, self.names[1]: self.gpu_vec[:n]},
                    self.output,
                    (n, 3, 128, 128),
                )
                return self.transfer.download(
                    y.mul_(255).clamp_(0, 255).byte().flip(1).permute(0, 2, 3, 1)
                )
            except Exception as exc:
                if oom(exc) and n > 1:
                    raise
                print("[RV] swap I/O binding disabled", str(exc)[:160])
                self.device = None
                self.runner.stats.flags["swap_cuda_binding"] = False
        blob = cv2.dnn.blobFromImages(faces, 1 / 255, (128, 128), swapRB=True)
        try:
            y = self.raw(self.session, blob)
        except Exception as exc:
            if n != 1 or self.session is self.original:
                raise
            self.fallback(exc)
            y = self.raw(self.original, blob)
        return np.clip(y.transpose(0, 2, 3, 1)[:, :, :, ::-1] * 255, 0, 255).astype(
            np.uint8
        )

    def swap(self, crops, factor):
        tiles = [
            crop[y::factor, x::factor]
            for crop in crops
            for y in range(factor)
            for x in range(factor)
        ]
        out = self.runner.map("swap", tiles, self.predict)
        return (
            np.stack(out)
            .reshape(len(crops), factor, factor, 128, 128, 3)
            .transpose(0, 3, 1, 4, 2, 5)
            .reshape(len(crops), 128 * factor, 128 * factor, 3)
        )
