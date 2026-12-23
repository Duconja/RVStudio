"""Offline image loader, alignment, workflow and output contract tests."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from aiohttp import web
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]


class PhotoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        folder = cls.tmp.name
        stubs = patch.dict(
            sys.modules,
            {
                "folder_paths": NS(
                    get_input_directory=lambda: folder,
                    get_output_directory=lambda: folder,
                ),
                "server": NS(PromptServer=NS(instance=NS(routes=web.RouteTableDef()))),
                "comfy.utils": NS(
                    ProgressBar=lambda count: NS(update_absolute=lambda i: None)
                ),
                "comfy.model_management": NS(
                    throw_exception_if_processing_interrupted=lambda: None
                ),
            },
        )
        stubs.start()
        cls.addClassCleanup(stubs.stop)
        spec = importlib.util.spec_from_file_location(
            "rv_photo_tests", ROOT / "__init__.py"
        )
        cls.rv = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.rv
        spec.loader.exec_module(cls.rv)
        cls.engine = importlib.import_module(spec.name + ".nodes.engine")

    def test_exif_and_paths(self):
        file = Path(self.tmp.name) / "slika č.jpg"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (27, 42), "red").save(file, exif=exif)
        loader = self.rv.PhotoLoad()
        (x,) = loader.load("input", file.name)
        self.assertEqual(x.shape, (1, 27, 42, 3))
        self.assertGreater(x[0, 0, 0, 0], 0.98)
        with self.assertRaises(ValueError):
            loader.load("input/..", file.name)
        with self.assertRaises(ValueError):
            loader.load("input", "")

    def test_face_selection(self):
        left = NS(bbox=np.float32([10, 10, 30, 30]))
        right = NS(bbox=np.float32([55, 5, 95, 45]))

        def pick(target):
            return self.rv.nodes.photos.choose_face([right, left], target, (50, 100, 3))

        self.assertIs(pick("Largest"), right)
        self.assertIs(pick("Leftmost"), left)
        self.assertIs(pick("Rightmost"), right)
        self.assertIs(pick((0.2, 0.4)), left)
        with self.assertRaises(ValueError):
            pick((0.48, 0.52))

    def test_independent_photos(self):
        class Processor:
            calls = 0
            closed = False
            resets = 0

            def reset(self):
                self.resets += 1

            def close(self):
                self.closed = True

            def __call__(self, frame):
                self.calls += 1
                if self.calls == 2:
                    return frame, False, None
                frame[2:6, 3:7] = [0, 0, 255]
                return frame, True, (np.s_[2:6, 3:7], np.ones((4, 4), np.float32))

        model = Processor()
        original = torch.full((2, 10, 13, 3), 0.123456)
        with patch.object(self.engine, "prepare", return_value=model) as start:
            a, b, m = self.rv.PhotoSwap().swap(
                original,
                face_model=object(),
                options='{"temporal":true,"tracking":true}',
            )
        cfg = start.call_args.args[5]
        self.assertFalse(cfg["temporal"] or cfg["tracking"] or cfg["smart_dual"])
        self.assertTrue(cfg["dual"] and cfg["photo_detail"] and model.closed)
        self.assertEqual(model.resets, 2)
        self.assertIs(a, original)
        self.assertEqual(m.shape, (2, 10, 13))
        self.assertEqual(m.sum(), 16)
        self.assertTrue(torch.equal(a[m == 0], b[m == 0]))
        self.assertEqual(b[0, 2, 3].tolist(), [1, 0, 0])
        self.assertTrue(torch.equal(b[1], original[1]))
        with self.assertRaises(ValueError):
            self.rv.PhotoSwap().swap(original)

    def test_video_references(self):
        import av

        path = Path(self.tmp.name) / "Test č.mkv"
        with av.open(str(path), "w") as out:
            stream = out.add_stream("ffv1", rate=10)
            stream.width = 48
            stream.height = 32
            stream.pix_fmt = "bgr0"
            for i in range(100):
                frame = av.VideoFrame.from_ndarray(
                    np.full((32, 48, 3), [i, 2, 3], np.uint8), format="rgb24"
                )
                for packet in stream.encode(frame):
                    out.mux(packet)
            for packet in stream.encode():
                out.mux(packet)
        node = self.rv.NODE_CLASS_MAPPINGS["RVExtractReferences"]()
        for count, mode, expected in [
            (10, "Interval start", list(range(0, 100, 10))),
            (1, "Interval center", [50]),
            (100, "Interval center", list(range(100))),
        ]:
            result = node.extract((path, {}), count, mode)
            photos, targets, prefix = result["result"]
            self.assertIs(photos, targets)
            self.assertEqual((photos[:, 0, 0, 0] * 255).round().tolist(), expected)
            folder = (path.parent / prefix).parent.parent
            rows = json.loads((folder / "frames.json").read_text())["frames"]
            self.assertEqual([r["frame_index"] for r in rows], expected)
            for i, info in enumerate(result["ui"]["images"]):
                with Image.open(
                    path.parent / info["subfolder"] / info["filename"]
                ) as png:
                    self.assertEqual(png.getpixel((0, 0)), (expected[i], 2, 3))
        with patch.object(
            self.rv.nodes.references,
            "reference_detector",
            return_value=lambda img: None,
        ):
            result = node.extract(path, 2, "Interval center", True)
            folder = (path.parent / result["result"][2]).parent.parent
            rows = json.loads((folder / "frames.json").read_text())["frames"]
            self.assertEqual(
                [(r["frame_index"], r["checked"], r["selection"]) for r in rows],
                [(25, 25, "no_face"), (75, 25, "no_face")],
            )
        for n in (0, 101):
            with self.assertRaises(ValueError):
                node.extract(path, n)
        root = path.parent / "references"
        before = set(root.iterdir())
        with patch.object(Image.Image, "save", side_effect=OSError("Interrupted")):
            with self.assertRaises(OSError):
                node.extract(path)
        self.assertEqual(before, set(root.iterdir()))

    def test_advanced_selection(self):
        refs = self.rv.nodes.references
        self.assertFalse(
            refs.ExtractReferences.INPUT_TYPES()["required"]["advanced_selection"][1][
                "default"
            ]
        )
        sharp = np.random.default_rng(15).integers(
            0, 256, (128, 128, 3), dtype=np.uint8
        )
        face = NS(
            bbox=np.array([0, 0, 128, 128]),
            kps=np.array([[40, 40], [88, 40], [64, 68], [45, 94], [83, 94]]),
        )

        def detector(img):
            return face

        self.assertEqual(refs.assess_frame(sharp, lambda img: None)[0], "no_face")
        self.assertEqual(refs.assess_frame(np.zeros_like(sharp), detector)[0], "blur")
        self.assertEqual(refs.assess_frame(sharp, detector)[0], "accepted")
        for nose in ([99, 68], [64, 41]):
            face.kps[2] = nose
            self.assertEqual(refs.assess_frame(sharp, detector)[0], "extreme_angle")
        frames = [NS(to_ndarray=lambda format: sharp)] * 8
        with patch.object(
            refs,
            "assess_frame",
            side_effect=[
                ("no_face", 0),
                ("blur", 1.2),
                ("accepted", 2),
                ("accepted", 2),
            ],
        ) as grade:
            found = list(
                refs.picked_frames(frames, [0, 4], [4, 8], detector, lambda: None)
            )
            self.assertEqual([n for n, _, _ in found], [2, 4])
            self.assertEqual(grade.call_count, 4)

    def test_reference_timing(self):
        select = self.rv.nodes.references.select_frames
        self.assertEqual(
            list(select([0, 0.04, 0.08, 0.12, 0.8, 0.9], 1, 3, False)), [0, 3, 4]
        )
        self.assertEqual(list(select([0, 0.5], 1, 100, True)), [0, 1])
        graph = json.loads(
            (ROOT / "examples/RVStudio-Video-References.json").read_text()
        )
        self.assertIn([4, 5, 1, 3, 0, "IMAGE"], graph["links"])
        self.assertIn([5, 5, 2, 4, 1, "STRING"], graph["links"])

    def test_addon_schema(self):
        node = self.rv.NODE_CLASS_MAPPINGS["RVPhotoAddons"]
        self.assertEqual(
            list(node.INPUT_TYPES()["required"]), ["hair_color", "hair_volume"]
        )
        self.assertEqual(
            node.RETURN_TYPES[0],
            self.rv.PhotoSwap.INPUT_TYPES()["optional"]["additional_settings"][0],
        )
        self.assertNotIn("additional_settings", self.rv.Swap.INPUT_TYPES()["optional"])
        flow = json.loads((ROOT / "examples/RVStudio-Hair-Transfer.json").read_text())
        self.assertIn([7, 8, 0, 3, 3, "RV_PHOTO_SETTINGS"], flow["links"])
        with self.assertRaisesRegex(ValueError, "reference_image"):
            self.rv.PhotoSwap().swap(
                torch.zeros((1, 20, 20, 3)),
                face_model=object(),
                additional_settings=node().settings(True, False)[0],
            )

    def test_hair_transfer(self):
        hair = self.rv.nodes.hair
        y, x = np.indices((512, 512))

        def logits(width):
            out = np.zeros((1, 19, 512, 512), np.float32)
            out[0, 17] = (x - 256) ** 2 + (y - 220) ** 2 < width**2
            out[0, 1] = 2 * ((x - 256) ** 2 + (y - 255) ** 2 < 78**2)
            return [out]

        net = Mock()
        parser = NS(net=net, standard=True, input=lambda crop: crop)
        face = NS(kps=np.float32([[90, 128], [134, 128]]))
        frame = np.full((248, 224, 3), 60, np.uint8)
        for color, volume in [(True, False), (False, True), (True, True)]:
            net.run.reset_mock()
            net.run.side_effect = [logits(155), logits(116), logits(0)]
            opts = self.rv.PhotoAddons().settings(color, volume)[0]
            transfer = hair.HairTransfer(parser, frame + 65, face, opts)
            transfer.locate(frame, face.kps)
            dst = np.tile(
                np.linspace(0.15, 0.65, 224, dtype=np.float32)[None, :, None],
                (248, 1, 3),
            )
            before = dst.copy()
            mask = np.zeros((248, 224), np.float32)
            transfer.apply(dst, mask)
            self.assertGreater(mask.sum(), 0)
            self.assertTrue(np.array_equal(dst[mask == 0], before[mask == 0]))
            self.assertTrue(np.array_equal(dst[128, 112], before[128, 112]))
            self.assertTrue(np.any(dst != before))
            transfer.locate(frame, face.kps)
            self.assertIsNone(transfer.target)
            transfer.apply(before, mask)
            self.assertEqual(net.run.call_count, 3)

    def test_hair_extension(self):
        module = importlib.import_module(self.rv.__name__ + ".nodes.hair_segmenter")
        frame = np.zeros((512, 512, 3), np.uint8)
        seed = np.zeros((240, 270), np.float32)
        seed[:60, :100] = 1
        head = NS(
            distance=51.2, roi=np.s_[60:300, 120:390], mask=seed,
            protected=np.ones_like(seed), center=np.array([136., 87.]),
        )
        prob = np.zeros((512, 512), np.float32)
        model = Mock()
        model.predict.return_value = prob
        module.extend(model, frame, head)
        self.assertIs(head.mask, seed)
        prob[60:420, 120:220] = 1
        prob[80:160, 440:470] = 1
        module.extend(model, frame, head)
        self.assertEqual(head.mask[400, 160], 1)
        self.assertEqual(head.mask[100, 450], 0)
        self.assertEqual(head.protected[147, 256], 1)

    def test_workflow(self):
        flow = json.loads(
            (ROOT / "examples" / "RVStudio-Image-Face-Swap.json").read_text(
                encoding="utf8"
            )
        )
        nodes = {n["id"]: n for n in flow["nodes"]}
        self.assertEqual(nodes[3]["type"], "RVPhotoSwap")
        self.assertEqual(
            json.loads(nodes[3]["widgets_values"][-1]), self.rv.nodes.photos.QUALITY
        )
        self.assertEqual(
            [p["name"] for p in nodes[3]["outputs"]],
            list(self.rv.PhotoSwap.RETURN_NAMES),
        )
        self.assertIn([3, 3, 1, 4, 0, "IMAGE"], flow["links"])
        for i, a, b, c, d, t in flow["links"]:
            self.assertIn(i, nodes[a]["outputs"][b]["links"])
            self.assertEqual(nodes[c]["inputs"][d]["link"], i)
            self.assertEqual(nodes[c]["inputs"][d]["type"], t)


if __name__ == "__main__":
    unittest.main()
