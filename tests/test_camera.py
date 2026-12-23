"""Offline tests for the native ComfyUI camera node."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nodes.camera import LOOKS, CameraRealism


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.cam = CameraRealism()
        self.image = torch.rand(
            (1, 65, 83, 3), generator=torch.Generator().manual_seed(7)
        )

    def test_controls_and_workflow(self):
        inputs = self.cam.INPUT_TYPES()["required"]
        self.assertEqual(list(inputs), ["image", "effect", "strength"])
        self.assertEqual(inputs["effect"][0], ["Off", *LOOKS])
        spec = inputs["strength"][1]
        self.assertEqual(
            [spec[k] for k in ("min", "default", "max", "step", "round")],
            [0, 0.5, 1, 0.05, 0.05],
        )
        graph = json.loads((ROOT / "examples/RVStudio-Camera-Realism.json").read_text())
        source, camera, sink = graph["nodes"]
        self.assertEqual(
            [n["type"] for n in (source, camera, sink)],
            ["LoadImage", "RVCameraRealism", "SaveImage"],
        )
        self.assertEqual(
            camera["widgets_values"], [inputs["effect"][1]["default"], spec["default"]]
        )
        self.assertEqual(
            graph["links"], [[1, 1, 0, 2, 0, "IMAGE"], [2, 2, 0, 3, 0, "IMAGE"]]
        )

    def test_all_strengths(self):
        original = self.image.clone()
        for effect in ["Off", *LOOKS]:
            for step in range(21):
                with self.subTest(effect=effect, step=step):
                    (out,) = self.cam.apply(self.image, effect, step / 20)
                    if effect == "Off" or step == 0:
                        self.assertIs(out, self.image)
                    else:
                        self.assertEqual(out.shape, self.image.shape)
                        self.assertTrue(
                            torch.isfinite(out).all()
                            and out.min() >= 0
                            and out.max() <= 1
                        )
                        self.assertFalse(torch.equal(out, original))
            if effect != "Off":
                (normal,) = self.cam.apply(self.image, effect, 0.5)
                (strong,) = self.cam.apply(self.image, effect, 1.0)
                self.assertGreater(
                    (strong - original).abs().mean(), (normal - original).abs().mean()
                )
        self.assertTrue(torch.equal(original, self.image))

    def test_batch(self):
        check = Mock()
        with patch.dict(
            sys.modules,
            {
                "comfy.model_management": SimpleNamespace(
                    throw_exception_if_processing_interrupted=check
                )
            },
        ):
            x = (
                torch.cat([self.image, self.image[..., :1]], -1)
                .half()
                .expand(2, -1, -1, -1)
                .transpose(1, 2)
            )
            copy = x.clone()
            for effect in LOOKS:
                (result,) = self.cam.apply(x, effect, 0.5)
                (again,) = self.cam.apply(x, effect, 0.5)
                self.assertEqual(result.dtype, x.dtype)
                self.assertEqual(result.device, x.device)
                self.assertTrue(torch.equal(result[..., 3], x[..., 3]))
                self.assertFalse(torch.equal(result[0], result[1]))
                self.assertTrue(torch.equal(result, again))
            self.assertTrue(torch.equal(copy, x))
            self.assertTrue(check.called)

    def test_grain_no_cast_and_monochrome(self):
        gray = torch.full_like(self.image, 0.5)
        (normal,) = self.cam.apply(gray, "Grain Only", 0.5)
        (strong,) = self.cam.apply(gray, "Grain Only", 1.0)
        self.assertTrue(torch.allclose(strong - gray, 3 * (normal - gray), atol=2e-7))
        self.assertTrue(torch.equal(normal[..., 0], normal[..., 2]))
        self.assertLess(abs(normal.mean() - 0.5), 0.001)
        (bw,) = self.cam.apply(self.image, "B&W Film", 0.5)
        self.assertTrue(
            torch.equal(bw[..., 0], bw[..., 1]) and torch.equal(bw[..., 1], bw[..., 2])
        )

    def test_tiny(self):
        for effect in LOOKS:
            (out,) = self.cam.apply(self.image[:, :1, :1], effect, 0.5)
            self.assertEqual(tuple(out.shape), (1, 1, 1, 3))


if __name__ == "__main__":
    unittest.main()
