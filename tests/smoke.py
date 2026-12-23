"""Offline tests. Run with the Python used for ComfyUI, without starting the server."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

from aiohttp import web
import av
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main(tmp):
    temp = tmp / "temp"
    out = tmp / "output"
    temp.mkdir()
    out.mkdir()
    os.environ["RV_CACHE_DIR"] = str(tmp / "cache")
    os.environ["RV_OFFLINE"] = "1"
    sys.modules["folder_paths"] = SimpleNamespace(
        get_input_directory=lambda: str(tmp),
        get_output_directory=lambda: str(out),
        get_temp_directory=lambda: str(temp),
        base_path=str(tmp),
    )
    sys.modules["server"] = SimpleNamespace(
        PromptServer=SimpleNamespace(
            instance=SimpleNamespace(routes=web.RouteTableDef())
        )
    )
    spec = importlib.util.spec_from_file_location("rv_test", ROOT / "__init__.py")
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    from rv_test.nodes import pipeline, library, quality, performance

    from rv_test.nodes.stability import History, settings, mouth_guard
    from rv_test.nodes.expressions import Masks
    from unittest.mock import patch
    import time

    opts = settings({})
    assert opts["temporal"] and opts["dual"]
    assert not settings({"stability": "Fast"})["temporal"]
    assert settings({"stability": "Fast", "dual": True})["dual"]
    assert not settings({"stability": "Quality", "soft": False})["soft"]
    points = np.float32([[90, 100], [166, 100], [128, 135], [99, 184], [157, 184]])
    clear = np.ones((256, 256), np.float32)
    lips = np.zeros_like(clear)
    lips[176:192, 95:161] = 1
    shifted = np.roll(lips, -25, axis=0)
    assert not mouth_guard(lips, lips, clear, points, opts).any()
    guard = mouth_guard(lips, shifted, clear, points, opts)
    assert guard[152:192, 128].min() == 1 and guard[90, 128] == 0
    blocked = clear.copy()
    blocked[170:200, 124:132] = 0
    assert mouth_guard(lips, lips, blocked, points, opts)[184, 120] == 1
    assert not mouth_guard(
        lips, shifted, blocked, points, settings({"protection": "Normal"})
    ).any()
    assert (
        mouth_guard(
            lips, lips, clear, points, settings({"protection": "Preserve Original"})
        )[184, 128]
        == 1
    )

    history = History(0.6)
    crop = np.zeros((256, 256, 3), np.uint8)
    history.apply(crop, points, clear, clear)
    assert history.apply(crop, points, blocked, blocked)[185, 127] == 0
    assert 0 < history.apply(crop, points, clear, clear)[185, 127] < 1
    assert history.apply(255 - crop, points, clear, clear).min() == 1
    history.reset()
    assert history.apply(crop, points, blocked, clear)[185, 127] == 0

    parser = Masks.__new__(Masks)
    probs = np.zeros((1, 19, 4, 4), np.float32)
    probs[:, 0] = 0.4
    probs[:, 11] = 0.6
    parser.size = (4, 4)
    parser.inner = 11
    parser.net = SimpleNamespace(run=lambda x: [probs])
    parser.opt = opts
    assert np.isclose(parser.parse(crop, True)[180, 128], 0.6)
    parser.opt = settings({"soft": False})
    assert parser.parse(crop, True)[180, 128] == 1

    from rv_test.nodes.expressions import BasicMasks
    from rv_test.nodes.engine import paste

    basic = BasicMasks(settings({"edge": 0}))
    assert basic.net is None and basic.xseg is None
    original = np.zeros((256, 256, 3), np.uint8)
    for size in (128, 256, 384, 512):
        frame, found, _ = paste(
            original.copy(),
            np.full((size, size, 3), 180, np.uint8),
            np.eye(2, 3),
            None,
            basic.planes[0],
            clear,
            {},
            direct=True,
        )
        assert found and frame[128, 128, 0] == 180 and not frame[0, 0].any()
    parser.device = None
    parser.kernel = np.ones((3, 3), np.uint8)
    parser.keep = [11]
    parser.opt = settings({})
    stats = performance.Stats()
    cache = performance.Cache("planes-test", stats, True)
    calls = []

    def net(x):
        calls.append(len(x))
        return [np.repeat(probs, len(x), axis=0)]

    parser.net = SimpleNamespace(run=net)
    parser.xseg = SimpleNamespace(
        run=lambda x: [np.full((len(x), 256, 256), 0.72, np.float32)]
    )
    runner = SimpleNamespace(map=lambda name, items, fn: fn(items))
    first, generated = parser.analyze(cache, [crop], runner, [255 - crop])
    parser.opt.update(edge=8, sensitivity=0.25)
    second, again = parser.analyze(cache, [crop], runner, [255 - crop])
    assert (
        calls == [2]
        and stats.counts["xseg_hits"] == 1
        and stats.counts["lips_hits"] == 1
    )
    np.testing.assert_array_equal(generated[0], again[0])
    assert not np.array_equal(first[0][0], second[0][0])
    cache.close()

    seen = []

    def worker(value):
        if value == 1:
            time.sleep(0.03)
        return value

    def finish(value):
        seen.append(value)
        return value

    worker.finalize = finish
    with patch.object(pipeline, "pixels", lambda x: x):
        assert list(pipeline.ordered([1, 2, 2, 3], worker, 3, lambda: None)) == [
            1,
            2,
            2,
            3,
        ]
    assert seen == [1, 2, 3]

    import asyncio
    from PIL import Image
    from rv_test.nodes import gallery

    assert len(package.NODE_CLASS_MAPPINGS) == 11
    assert package.NODE_DISPLAY_NAME_MAPPINGS["RVCameraRealism"] == "RV • Studio FX"
    assert package.NODE_CLASS_MAPPINGS["RVPhoneCameraFX"] is package.PhoneCameraFX
    assert package.NODE_CLASS_MAPPINGS["RVCameraRealism"] is package.CameraRealism
    assert package.Swap.RETURN_NAMES == (
        "first_frame",
        "video",
        "first_mask",
        "preview_image",
    )
    assert package.Swap.RETURN_TYPES[3] == "IMAGE"
    Image.new("RGB", (640, 480), "blue").save(tmp / "čaj.PNG")
    (tmp / "ignore.txt").write_text("skip")

    async def check_gallery():
        async def get(kind, key):
            return await gallery.images(
                SimpleNamespace(match_info={"kind": kind}, query={"key": key})
            )

        items = json.loads((await get("list", "input")).body)
        assert [item["label"] for item in items["files"]] == ["čaj.PNG"]
        assert (await get("thumb", "input/čaj.PNG")).body.startswith(b"\x89PNG")
        assert isinstance(await get("view", "input/čaj.PNG"), web.FileResponse)
        for key in (
            "output/../čaj.PNG",
            "input/ignore.txt",
            "output/../temp/x.png",
        ):
            try:
                await get("view", key)
            except web.HTTPNotFound:
                continue
            raise AssertionError(key)

    asyncio.run(check_gallery())
    flow = json.loads((ROOT / "examples" / "RVStudio-Video-Face-Swap.json").read_text())
    nodes = {n["id"]: n for n in flow["nodes"]}
    assert not nodes[5]["inputs"] and nodes[5]["type"] == "RVViewer"
    assert nodes[6]["type"] == "RVImageViewer" and not nodes[6]["inputs"]
    assert nodes[7]["type"] == "SaveImage" and [4, 3, 3, 7, 0, "IMAGE"] in flow["links"]
    for i, a, b, c, d, t in flow["links"]:
        assert i in nodes[a]["outputs"][b]["links"]
        assert nodes[c]["inputs"][d]["link"] == i
        assert nodes[c]["inputs"][d]["type"] == t
    source = tmp / "synthetic.mp4"
    subprocess.run(
        [
            pipeline.find_ffmpeg(),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=24:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=duration=2",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(source),
        ],
        check=True,
    )
    assert package.Load().load("input", source.name)[0] == source.resolve()
    assert library.inspect(source)["fps"] == 24
    assert library.cached_thumb(source).stat().st_size > 0
    assert pipeline.get_frame(source, 0.5).shape == (180, 320, 3)
    try:
        library.resolve("input/..")
    except ValueError:
        pass
    else:
        raise AssertionError("Root escape")

    class Bar:
        def __init__(self, total):
            self.total = total

        def update_absolute(self, i):
            assert 0 < i <= self.total

    def effect(frame):
        return frame, True, (np.s_[5:15, 5:15], np.ones((10, 10)), None)

    for mode, count in (("frame", 1), ("clip", 12), ("", 12)):
        cfg = {"preview": mode, "export": {"encoder": "CPU"}}
        first, path, mask = pipeline.render(
            source,
            temp,
            0.5,
            1,
            12,
            2,
            lambda: effect,
            lambda: None,
            Bar,
            cfg,
            performance.Stats(),
        )
        assert first.shape == (180, 320, 3) and mask.sum() == 100
        stats = cfg["stats"]
        assert stats["resolution"] == [320, 180] and stats["frames"] == count
        assert stats["fps"] >= stats["render_fps"] > 0
        if mode == "frame":
            assert path.suffix == ".png" and not list(temp.glob("*.mp4"))
            assert "encoder_start" not in stats["counts"]
            for suffix in (
                "mask",
                "occ",
                "overlay",
                "detection",
                "alignment",
                "landmarks",
                "confidence",
            ):
                view = path.with_name(
                    path.name.replace("_frame.png", "_" + suffix + ".png")
                )
                assert not view.exists()
                pipeline.preview_view(view)
                assert view.exists()
            for suffix in ("source", "mask", "occ", "overlay", "frame"):
                assert path.with_name(
                    path.name.replace("_frame.png", "_" + suffix + ".png")
                ).exists()
        else:
            assert stats["counts"]["encoder_feed"] == count
            assert stats["counts"]["encoder_flush"] == 1
            with av.open(str(path)) as c:
                assert c.streams.video[0].frames == count and c.streams.audio
        cfg.update(reference="test", source="input/synthetic.mp4")
        result = package.Save().save((path, cfg), "../test")["ui"]
        if mode:
            assert result["rv_preview"] and not list(out.iterdir())
            if mode == "frame":
                assert result["rv_preview"][0]["file"] == path.name
        else:
            saved = out / result["rv_saved"][0]
            assert saved.is_file() and saved.with_suffix(".json").exists()
    graph = {
        "prompt": {
            "3": {"class_type": "RVSwap", "inputs": {}},
            "4": {
                "class_type": "RVSave",
                "inputs": {"video": ["3", 1], "codec": "H.265"},
            },
        }
    }
    library.encode_settings(graph)
    assert (
        json.loads(graph["prompt"]["3"]["inputs"]["options"])["export"]["codec"]
        == "H.265"
    )
    cache = performance.Cache("test", performance.Stats(), True)
    assert cache.get("detect", first, lambda: b"cached") == b"cached"
    cache.close()
    cache = performance.Cache("test", performance.Stats(), True)
    assert cache.get("detect", first, lambda: b"unexpected") == b"cached"
    cache.close()
    points = np.float32([[40, 45], [82, 45], [64, 64], [46, 84], [78, 84]])
    source_face = SimpleNamespace(normed_embedding=np.ones(2))
    fake = SimpleNamespace(
        input_size=(128, 128),
        emap=np.eye(2),
        input_names=["x", "y"],
        output_names=["out"],
        session=SimpleNamespace(run=lambda names, args: [args["x"]]),
    )
    for size in (256, 384, 512):
        img = np.full((size, size, 3), 127, np.uint8)
        face = SimpleNamespace(kps=points * (size // 128))
        assert np.allclose(
            quality.boost(fake, img, face, source_face, points, size), 127, atol=1
        )
    print("RV Studio smoke tests passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
