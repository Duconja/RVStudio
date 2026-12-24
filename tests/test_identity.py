"""Offline checks for single-person reference selection and ReActor export."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from aiohttp import web
import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]


class Face(dict):
    def __init__(self, **data):
        super().__init__(data)
        self.__dict__ = self

    @property
    def normed_embedding(self):
        return self.embedding / np.linalg.norm(self.embedding)


POINTS = np.float32([[46, 51], [81, 51], [64, 70], [49, 89], [78, 89]])


def face(size=80):
    return Face(
        kps=POINTS,
        det_score=0.94,
        pose=np.zeros(3),
        bbox=np.array([0, 0, size, size]),
        gender=0,
        age=35,
        landmark_3d_68=np.zeros((68, 3)),
        landmark_2d_106=np.zeros((106, 2)),
        embedding=np.ones(512, np.float32),
    )


class BuilderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        folder = cls.tmp.name
        api = NS(getAnalysisModel=lambda: NS(get=lambda img: [face(50), face(80)]))
        stubs = patch.dict(
            sys.modules,
            {
                "folder_paths": NS(
                    models_dir=folder,
                    get_output_directory=lambda: folder,
                    get_temp_directory=lambda: folder,
                    get_input_directory=lambda: folder,
                ),
                "server": NS(PromptServer=NS(instance=NS(routes=web.RouteTableDef()))),
                "comfy.utils": NS(
                    ProgressBar=lambda total: NS(update_absolute=lambda n: None)
                ),
                "comfy.model_management": NS(
                    throw_exception_if_processing_interrupted=lambda: None
                ),
                "scripts": NS(reactor_swapper=api),
                "reactor_core.face_objects": NS(Face=Face),
                "reactor_core.inswap": NS(
                    ARCFACE_STD_POINTS=POINTS - np.float32([8, 0])
                ),
            },
        )
        stubs.start()
        cls.addClassCleanup(stubs.stop)
        spec = importlib.util.spec_from_file_location(
            "rv_builder", ROOT / "__init__.py"
        )
        cls.rv = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.rv
        spec.loader.exec_module(cls.rv)
        cls.impl = cls.rv.nodes.identity
        cls.search = cls.rv.nodes.identity_search
        cls.cfg = cls.impl.DEFAULTS

    def test_small_faces_are_ranked_not_excluded(self):
        img = np.random.default_rng(5).integers(0, 255, (128, 128, 3), dtype=np.uint8)
        small, _ = self.search.assess(img, face(48), POINTS, self.cfg, None, "small")
        large, _ = self.search.assess(img, face(300), POINTS, self.cfg, None, "large")
        self.assertAlmostEqual(
            large.quality - small.quality, 0.15 * (300 - 48) / 384, places=5
        )
        pool = self.search.Pool()
        pool.add(small, True)
        pool.add(large, True)
        self.assertIs(pool.items[0], large)
        self.assertEqual(len(pool.items), 1)
        tilted = face()
        tilted.kps = POINTS[:, ::-1] * [-1, 1]
        self.assertEqual(
            self.search.assess(img, tilted, POINTS, self.cfg, None, "tilted")[1], "pose"
        )

    def test_search(self):
        rng = np.random.default_rng(42)
        rows = []
        for i in range(35):
            f = face()
            f.embedding = rng.normal(size=512).astype(np.float32)
            rows.append(NS(face=f, quality=1 - i / 50, vector=f.normed_embedding))
        refs, valid = self.search.partition(NS(items=rows), self.cfg)
        self.assertEqual((len(refs), len(valid)), (20, 8))
        self.assertIs(valid[0], rows[20])
        models = list(self.search.candidates(refs, self.cfg))
        self.assertEqual(len(models), 21)
        self.assertEqual({len(c.indices) for c in models}, {1, 5, 10, 15, 20})
        variants = list(self.search.variants(models, refs, self.cfg))
        self.assertEqual(len(variants), 15)
        self.assertEqual([v.primary for v in variants[:5]], list(range(1, 6)))
        self.assertGreater(
            self.search.unit(variants[0].embedding) @ refs[0].vector,
            self.search.unit(models[5].embedding) @ refs[0].vector,
        )
        self.assertEqual(
            {len(c.indices) for c in self.search.candidates(refs[:17], self.cfg)},
            {1, 5, 10, 15, 17},
        )
        for c in models + variants:
            self.search.evaluate(
                c,
                refs,
                valid,
                [(1, refs[1].vector)],
                lambda c, images: [c.embedding],
                lambda v: v,
                lambda: None,
            )
            self.assertTrue(np.isfinite(c.scores["score"]))
        with self.assertRaises(ValueError):
            self.impl.settings("Quality", '{"maximum":21}')

    def test_build_selected(self):
        # Repeated blurry images with low confidence, high yaw and poor visibility.
        picks = [f"input/{i}.png" for i in range(22)]
        photo = torch.zeros((1, 128, 128, 3))
        xseg = NS(run=lambda v: [np.zeros((1, 256, 256))])
        with (
            patch.object(self.impl, "find_reactor", return_value=str(ROOT)),
            patch.object(sys, "path", list(sys.path)),
            patch.object(self.impl.PhotoLoad, "load", return_value=(photo,)),
            patch.object(self.impl.model_geometry, "build", return_value=None),
            patch.object(self.search, "angles", return_value=np.array([0, 45, 0])),
            patch.object(
                importlib.import_module(self.rv.__name__ + ".nodes.expressions"),
                "Network",
                return_value=xseg,
            ),
            patch.object(
                importlib.import_module(self.rv.__name__ + ".nodes.assets"),
                "ensure",
                return_value="test",
            ),
        ):
            for count in (3, 20, 22):
                options = dict(
                    selection=dict(images=picks[:count]), confidence=1, visibility=0.9
                )
                result = self.rv.IdentityBuilder().build(
                    preset="Fast", save_model=False, options=json.dumps(options)
                )
                row = result["ui"]["rv_identity"][0]
                self.assertEqual(row["selected_photos"], count)
                self.assertFalse(row["rejected"])
                self.assertEqual(len(row["references"]), min(count, 20))
                self.assertEqual(
                    max(c["images"] for c in row["candidates"]), min(count, 20)
                )
                self.assertEqual(len(row["validation"]), max(count - 20, 0))
            with self.assertRaisesRegex(ValueError, "No suitable face"):
                self.rv.IdentityBuilder().build(
                    images=photo, preset="Fast", save_model=False
                )
        mixed, valid = self.search.partition(
            NS(items=[NS(quality=0.99)]), dict(maximum=1), NS(items=[NS(quality=0.2)])
        )
        self.assertEqual(mixed[0].quality, 0.2)
        self.assertEqual(valid[0].quality, 0.99)

    def test_output(self):
        x = torch.rand((2, 128, 128, 3))
        data = np.ones(55, np.float32)
        data[48:50] = [1.65, 0]
        with (
            patch.object(self.impl.model_geometry, "build", side_effect=[None, data]),
            patch.object(self.impl, "find_reactor", return_value=str(ROOT)),
            patch.object(sys, "path", list(sys.path)),
        ):
            for _ in range(2):
                result = self.rv.IdentityBuilder().build(
                    images=x, model_name="../Same", preset="Fast", save_report=True
                )
                model, refs, grid = result["result"]
                self.assertEqual(model.bbox[-1], 80)
                if _ == 0:
                    first = model
                else:
                    np.testing.assert_array_equal(model.rv_head_v1, data)
                    for key in first:
                        np.testing.assert_array_equal(first[key], model[key])
                self.assertEqual(refs.shape[-3:], (256, 256, 3))
                self.assertEqual(grid.shape[0], 1)
                row = result["ui"]["rv_identity"][0]
                self.assertEqual(row["samples"], 2)
                json.dumps(row)
        files = list((Path(self.tmp.name) / "reactor/faces").glob("*.safetensors"))
        self.assertEqual(len(files), 2)
        plain, extended = sorted([load_file(str(f)) for f in files], key=len)
        self.assertEqual(set(plain), set(face()))
        self.assertEqual(set(extended), set(plain) | {"rv_head_v1"})
        np.testing.assert_array_equal(extended["rv_head_v1"].numpy(), data)
        for key in plain:
            self.assertTrue(torch.equal(plain[key], extended[key]))
        workflow = json.loads(
            (ROOT / "examples/RVStudio-Identity-Builder.json").read_text()
        )
        self.assertEqual(workflow["nodes"][1]["type"], "RVIdentityBuilder")
        self.assertEqual(workflow["links"], [[1, 1, 0, 2, 0, "RV_VIDEO"]])


if __name__ == "__main__":
    unittest.main()
