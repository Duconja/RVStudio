"""Offline checks of frame-local detection and the preview overlays."""

from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nodes"))
from detection import Refiner, draw_views, geometry, configure


class DetectionTests(unittest.TestCase):
    def setUp(self):
        self.stats = NS(flags={}, counts=Counter(), stage=lambda k: nullcontext())
        self.img = np.zeros((320, 380, 3), np.uint8)
        self.p = np.float32(
            [[110, 100], [175, 100], [142, 137], [118, 171], [167, 171]]
        )
        self.face = NS(kps=self.p, bbox=np.float32([80, 60, 210, 210]), det_score=0.95)
        self.ref = lambda **opts: Refiner(
            opts, self.stats, self.p / 2, lambda: self.mesh
        )
        self.mesh = NS(points=lambda img: None)

    def test_no_unnecessary_checks(self):
        for mode in ["Legacy", "Adaptive"]:
            r = self.ref(detection_mode=mode)
            p = r.unpack(
                self.img, r.resolve(self.img, self.face, lambda _: self.fail())
            )
            np.testing.assert_array_equal(p, self.p)
            self.assertIsNone(
                r.unpack(self.img, r.resolve(self.img, None, lambda _: self.fail()))
            )
        self.assertFalse(self.stats.counts)
        rotated = cv2.transform(
            self.p[None], cv2.getRotationMatrix2D((140, 120), 40, 1.2)
        )[0]
        self.assertAlmostEqual(geometry(rotated), geometry(self.p), places=5)

    def test_crop_selection_and_neighbor(self):
        self.face.det_score = 0.4
        r = self.ref(crop_margin=0.2, refinement=0)

        def detect(crop):
            self.assertEqual(crop.shape, (210, 182, 3))
            shift = np.float32([54, 30])
            return [
                NS(det_score=1.0, bbox=[105, 25, 180, 180], kps=self.p + 45 - shift),
                NS(
                    det_score=0.93,
                    bbox=self.face.bbox - np.tile(shift, 2),
                    kps=self.p + 1 - shift,
                ),
            ]

        np.testing.assert_allclose(
            r.unpack(self.img, r.resolve(self.img, self.face, detect)), self.p + 1
        )
        self.assertEqual(self.stats.counts["crop_selected"], 1)

    def test_foreshortened(self):
        self.face.kps = self.p.copy()
        self.face.kps[3:, 1] -= 30
        self.ref(refinement=0).resolve(self.img, self.face, lambda _: [])
        self.assertEqual(self.stats.counts["detection_checks"], 1)

    def test_mesh_and_debug(self):
        xy = np.zeros((478, 2), np.float32)
        for i, ids in enumerate([[33, 133], [362, 263], [1], [61], [291]]):
            xy[ids] = self.p[i] + 2
        xy[1] += 100
        self.mesh.points = lambda _: xy
        r = self.ref(detection_mode="Enhanced", refinement=0.5, preview="frame")
        data = r.resolve(self.img, self.face, lambda _: [])
        p = r.unpack(self.img, data)
        np.testing.assert_allclose(p[[0, 1, 3, 4]], self.p[[0, 1, 3, 4]] + 1, atol=0.01)
        np.testing.assert_allclose(p[2], self.p[2])
        self.assertEqual(p.mesh.shape, (478, 2))
        self.mesh.points = lambda _: self.fail("unexpected duplicate mesh inference")
        np.testing.assert_array_equal(r.unpack(self.img, data).mesh, p.mesh)
        views = dict(draw_views(self.img, self.stats, self.p / 2, 384))
        self.assertEqual(views["alignment"].shape, (384, 384, 3))
        self.assertEqual(len(views), 4)
        self.assertFalse(self.img.any())

    def test_missing_mesh(self):
        r = Refiner(
            dict(detection_mode="Enhanced"),
            self.stats,
            self.p / 2,
            lambda: (_ for _ in ()).throw(FileNotFoundError()),
        )
        p = r.unpack(self.img, r.resolve(self.img, self.face, lambda _: []))
        np.testing.assert_array_equal(p, self.p)
        self.assertTrue(r.disabled)
        with self.assertRaises(ValueError):
            configure({"detection_mode": "typo"})


if __name__ == "__main__":
    unittest.main()
