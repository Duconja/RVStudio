"""Offline batch regression tests with no model downloads or ComfyUI server."""

from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import tempfile
import unittest
from collections import Counter
from contextlib import nullcontext

import numpy as np

mod = ModuleType("rv_batch_tests")
mod.__path__ = [str(Path(__file__).resolve().parents[1] / "nodes")]
sys.modules[mod.__name__] = mod
from rv_batch_tests.accelerator import Batches, Swapper, verify_pixels
from rv_batch_tests.groups import grouped
from rv_batch_tests.quality import boost, Restore


class FakeSession:
    def __init__(self, broken=False):
        self.broken = broken

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def get_inputs(self):
        return [
            SimpleNamespace(shape=[None, 3, 128, 128]),
            SimpleNamespace(shape=[None, 512]),
        ]

    def run(self, outputs, feeds):
        x = feeds["image"]
        assert len(feeds["identity"]) == len(x)
        if self.broken:
            x = np.repeat(x[:1], len(x), axis=0)
        return [1 - x]


class TestGroups(unittest.TestCase):
    def setUp(self):
        def stage(name):
            self.stats.counts[name] += 1
            return nullcontext()

        self.stats = SimpleNamespace(stage=stage, counts=Counter())
        self.model = SimpleNamespace(
            session=FakeSession(),
            input_names=["image", "identity"],
            output_names=["out"],
            emap=np.eye(4),
            input_size=(128, 128),
        )
        self.identity = SimpleNamespace(normed_embedding=np.ones(4))
        self.path = Path("unused")

    def test_validation_budget(self):
        ref = np.zeros((2, 3, 128, 128), np.float32)
        pred = ref.copy()
        pred[0, 0, 0, 0] = 1.5 / 255
        flags = {}
        verify_pixels(pred, ref, 255, flags, "swap")
        self.assertEqual(flags["swap_error_8bit"]["peak"], 1.5)
        for val in (np.nan, np.inf, 3 / 255):
            pred[0, 0, 0, 0] = val
            with self.assertRaises(ValueError):
                verify_pixels(pred, ref, 255, flags, "swap")
        pred[0] = 0.2 / 255
        with self.assertRaises(ValueError):
            verify_pixels(pred, ref, 255, flags, "swap")

    def test_adaptive_limits(self):
        from unittest.mock import patch

        free = [3900 * 1048576, 12000 * 1048576]
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.mem_get_info", return_value=free),
        ):
            runner = Batches(dict(batch_size=8, reserve=2048, lp_limit=4), self.stats)
            self.assertEqual(runner.limits["portrait"], 1)
            self.assertEqual(runner.limits["restore"], 1)
            free[0] = 2100 * 1048576
            calls = []

            def run(group):
                calls.append(len(group))
                return group

            runner.map("parse", [1, 2], run)
            self.assertEqual(calls, [1, 1])

    def test_adaptive_restore(self):
        with tempfile.TemporaryDirectory() as folder:
            restore = Restore(Path(folder), "Adaptive", dict(min_span=36, sharpness=1))
            img = np.random.default_rng(10).integers(
                0, 256, (256, 256, 3), dtype=np.uint8
            )
            points = np.float32(
                [[90, 100], [166, 100], [128, 135], [99, 184], [157, 184]]
            )
            self.assertIsNone(restore.prepare(img, points, points * 0.25))
            self.assertIsNone(restore.prepare(img, points))
            self.assertIsNotNone(restore.prepare(np.zeros_like(img), points))

    def test_restore(self):
        self.stats.flags = {}
        inp = SimpleNamespace(name="image", shape=[None, 3, 128, 128])
        model = SimpleNamespace(
            get_inputs=lambda: [inp], run=lambda names, args: [-args["image"]]
        )
        restore = Restore(self.path, "Off")
        restore.net = SimpleNamespace(model=model, inp=inp, outputs=["out"])
        frames = [np.full((360, 420, 3), i, np.uint8) for i in (32, 128, 192)]
        points = [
            np.float32([[148, 130], [216, 130], [182, 170], [153, 201], [207, 201]])
        ] * 3
        ref = [restore(f, k, 0.5) for f, k in zip(frames, points)]
        for static, broken in [(False, False), (True, False), (False, True)]:
            restore.verified = False
            inp.shape[0] = 1 if static else None
            if broken:
                model.run = lambda names, args: [
                    -np.repeat(args["image"][:1], len(args["image"]), axis=0)
                ]
            runner = Batches(dict(batch_size=4), self.stats)
            out = restore.many(
                [f.copy() for f in frames], points, 0.5, runner, self.stats
            )
            np.testing.assert_array_equal(out, ref)
            self.assertEqual(runner.limits["restore"], 1 if static or broken else 2)
            self.assertEqual(
                self.stats.flags["restore_validation"],
                "failed" if broken else "single only" if static else "passed",
            )

    def test_cached_validation(self):
        runner = Batches(dict(batch_size=4), self.stats)

        def make():
            return Swapper(self.model, self.identity, self.path, runner)

        a = make()
        self.assertFalse(a.validated)
        a.validate()
        self.assertTrue(make().validated)
        self.identity.normed_embedding[1] = 0
        self.assertFalse(make().validated)

    def test_gaussian(self):
        import torch
        from rv_batch_tests.lp.util import kp2gaussian, make_coordinate_grid

        for n in (1, 2):
            kp = torch.rand(n, 21, 3) * 2 - 1
            shape = (16, 64, 64)
            grid = make_coordinate_grid(shape, kp)
            diff = grid - kp[:, :, None, None, None, :]
            ref = torch.exp(-0.5 * (diff**2).sum(-1) / 0.01)
            torch.testing.assert_close(kp2gaussian(kp, shape, 0.01), ref)

    def test_pixel_boost(self):
        points = np.float32([[36, 50], [78, 50], [56, 69], [40, 95], [71, 95]])
        for factor in [1, 2, 3, 4]:
            size = factor * 128
            images = list(
                np.random.default_rng(size).integers(
                    0, 256, (3, size, size, 3), dtype=np.uint8
                )
            )
            runner = Batches(dict(batch_size=3, boost=size), self.stats)
            swap = Swapper(self.model, self.identity, self.path, runner)
            actual = swap.swap(images, factor)
            for crop, out in zip(images, actual):
                expected = boost(
                    self.model,
                    crop.copy(),
                    SimpleNamespace(kps=points * factor),
                    self.identity,
                    points,
                    size,
                )
                # OpenCV transparent interpolation leaves the outer boundary untouched.
                np.testing.assert_array_equal(expected[1:-1, 1:-1], out[1:-1, 1:-1])

    def test_retry_and_validation(self):
        runner = Batches(dict(batch_size=8), self.stats)

        def limited(part):
            if len(part) > 2:
                raise MemoryError("out of memory")
            return part

        self.assertEqual(runner.map("parse", list(range(9)), limited), list(range(9)))
        self.assertLessEqual(runner.limits["parse"], 2)
        self.stats.flags = {}
        self.model.session = FakeSession(True)
        swap = Swapper(self.model, self.identity, self.path, runner)
        result = swap.swap([np.full((128, 128, 3), n, np.uint8) for n in (0, 255)], 1)
        self.assertEqual(self.stats.flags["swap_validation"], "failed")
        self.assertFalse(self.stats.flags["swap_cuda_binding"])
        self.assertEqual(runner.limits["swap"], 1)
        self.assertEqual(list(result[:, 0, 0, 0]), [255, 0])

    def test_order_and_tail(self):
        seen = []

        def finish(row):
            seen.append(int(row[0]))
            return seen[-1]

        engine = SimpleNamespace(
            cfg=dict(batch_size=2),
            prepare=lambda imgs: imgs,
            infer=lambda rows: rows,
            finish=finish,
        )
        data = [np.array([k]) for k in range(4)]
        output = list(
            grouped(
                [data[k] for k in [0, 1, 1, 1, 2, 2, 3]],
                engine,
                lambda: None,
                lambda x: x,
            )
        )
        self.assertEqual(output, [0, 1, 1, 1, 2, 2, 3])
        self.assertEqual(seen, [0, 1, 2, 3])

    def test_static_onnx(self):
        import onnx
        import onnxruntime
        from onnx import helper as h

        sh = [1, 3, 128, 128]

        def info(name, size):
            return h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, size)

        graph = h.make_graph(
            [h.make_node("Identity", ["image"], ["out"])],
            "tiny",
            [info("image", sh), info("identity", [1, 4])],
            [info("out", sh)],
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.onnx"
            onnx.save(
                h.make_model(
                    graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9
                ),
                path,
            )
            original = path.read_bytes()
            self.model.session = onnxruntime.InferenceSession(
                str(path), providers=["CPUExecutionProvider"]
            )
            runner = Batches(dict(batch_size=4), self.stats)
            swap = Swapper(self.model, self.identity, path, runner)
            data = np.random.default_rng(21).integers(
                0, 256, (4, 128, 128, 3), dtype=np.uint8
            )
            np.testing.assert_allclose(swap.swap(data, 1), data, atol=1)
            self.assertEqual(self.stats.counts["batch_swap"], 1)
            self.assertEqual(original, path.read_bytes())


if __name__ == "__main__":
    unittest.main()
