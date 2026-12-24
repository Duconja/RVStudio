"""One-person video and photo sources to standard ReActor face models."""

from collections import Counter
import json
import os
from pathlib import Path
import re
import sys
from uuid import uuid4

import av
import cv2
import folder_paths
import numpy as np
from tqdm import tqdm

from .paths import find_reactor
from . import model_geometry
from .gallery import resolve
from .photos import PhotoLoad
from .identity_search import (
    Pool,
    assess,
    partition,
    candidates,
    variants,
    target_faces,
    evaluate,
    unit,
)


# Name, default, minimum and maximum for numeric options.
LIMITS = {
    "fps": (3.0, 0.1, 30.0),
    "yaw": (20, 1, 90),
    "pitch": (20, 1, 90),
    "roll": (20, 1, 90),
    "confidence": (0.65, 0.0, 1.0),
    "sharpness": (16.0, 0.0, 1000.0),
    "visibility": (0.75, 0.0, 1.0),
    "maximum": (20, 1, 20),
    "singles": (5, 1, 5),
    "tests": (8, 0, 8),
    "finalists": (3, 0, 3),
    "primaries": (5, 0, 5),
    "influence": (0.25, 0.0, 0.95),
    "batch": (4, 1, 8),
}
DEFAULTS = {k: v[0] for k, v in LIMITS.items()}
DEFAULTS.update(
    duplicates=True, Mean=True, Median=True, Mode=True, Weighted=True, self_test=True
)
PROFILES = {
    "Quality": {},
    "Fast": dict(fps=1.0, tests=0, visibility=0.0, finalists=0, self_test=False),
    "Balanced": dict(fps=2.0, tests=4, finalists=2, primaries=3),
    "Ultra": dict(fps=6.0, batch=8),
}


def settings(preset, options):
    values = json.loads(options or "{}")
    cfg = {**DEFAULTS, **PROFILES[preset]}
    for k, v in values.items():
        if k in LIMITS:
            default, lo, hi = LIMITS[k]
            if not isinstance(v, (int, float)) or not lo <= v <= hi:
                raise ValueError(f"Invalid {k}")
            cfg[k] = type(default)(v)
        elif k in DEFAULTS and isinstance(v, bool):
            cfg[k] = v
    return cfg, values.get("selection", {})


def frames(video, images, selection, fps, check):
    videos = selection.get("video", [])
    paths = [resolve(key, True) for key in videos] if videos else []
    if not paths and video is not None:
        paths = [video[0] if isinstance(video, tuple) else video]
    for path in paths:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            start = None
            due = 0.0
            for i, frame in enumerate(container.decode(stream)):
                check()
                t = frame.time
                if t is None:
                    t = i / float(stream.average_rate or 25)
                if start is None:
                    start = t
                t -= start
                if t + 1e-6 < due:
                    continue
                due = (int((t + 1e-6) * fps) + 1) / fps
                yield frame.to_ndarray(format="bgr24"), f"{Path(path).name} #{i}", False
    photos = selection.get("images", [])
    if photos:
        for key in photos:
            check()
            folder, _, name = key.rpartition("/")
            yield bgr(PhotoLoad().load(folder, name)[0][0]), name, True
    elif images is not None:
        for i, image in enumerate(images):
            check()
            yield bgr(image), f"Photo {i + 1}", False


def bgr(image):
    return cv2.cvtColor(
        np.rint(image.detach().cpu().numpy()[..., :3].clip(0, 1) * 255).astype(
            np.uint8
        ),
        cv2.COLOR_RGB2BGR,
    )


def tensor(items):
    import torch

    return torch.from_numpy(np.stack(items)[..., ::-1].copy()).float().div_(255)


def export_model(face, name):
    import torch
    from safetensors.torch import save_file

    folder = Path(folder_paths.models_dir) / "reactor" / "faces"
    folder.mkdir(parents=True, exist_ok=True)
    keys = (
        "bbox",
        "kps",
        "det_score",
        "landmark_3d_68",
        "pose",
        "landmark_2d_106",
        "embedding",
        "gender",
        "age",
    )
    if any(face.get(k) is None for k in keys):
        raise ValueError(
            "Full ReActor buffalo_l is required, including landmarks and genderage."
        )
    values = {k: torch.tensor(face[k]).contiguous() for k in keys}
    if model_geometry.KEY in face:
        values[model_geometry.KEY] = torch.tensor(face[model_geometry.KEY])
    pending = folder / (uuid4().hex + ".part")
    try:
        save_file(values, str(pending))
        dest = folder / (name + ".safetensors")
        while dest.exists() or dest.is_symlink():
            dest = folder / (name + "_" + uuid4().hex[:8] + ".safetensors")
        pending.rename(dest)
        return dest.name
    finally:
        pending.unlink(missing_ok=True)


def make_grid(pairs):
    rows = []
    for left, right in pairs:
        rows.append(np.hstack([cv2.resize(v, (160, 160)) for v in (left, right)]))
    if len(rows) % 2:
        rows.append(np.zeros_like(rows[0]))
    return np.vstack([np.hstack(rows[i : i + 2]) for i in range(0, len(rows), 2)])


def write_png(path, img):
    path.write_bytes(cv2.imencode(".png", img)[1].tobytes())


class IdentityBuilder:
    CATEGORY = "RV Studio"
    FUNCTION = "build"
    OUTPUT_NODE = True
    RETURN_TYPES = ("FACE_MODEL", "IMAGE", "IMAGE")
    RETURN_NAMES = ("face_model", "references", "comparison")
    DESCRIPTION = "Build one ReActor model. Use clips or photos of the same person. The largest face in each frame is analyzed."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": (
                    "STRING",
                    {
                        "default": "Identity",
                        "tooltip": "Name in models/reactor/faces. Existing models are kept.",
                    },
                ),
                "preset": (
                    list(PROFILES),
                    {
                        "tooltip": "Quality tests eight targets. Ultra samples more frames. Fast skips swap validation."
                    },
                ),
                "save_model": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Save the winning ReActor identity and available RV head geometry in one safetensors file.",
                    },
                ),
                "save_references": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Save the winning aligned portraits in output/Identities.",
                    },
                ),
                "save_report": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Save candidate scores, settings and frame names as JSON.",
                    },
                ),
            },
            "optional": {
                "video": (
                    "RV_VIDEO",
                    {
                        "tooltip": "Connect RV Load Video. Use a single person throughout."
                    },
                ),
                "images": (
                    "IMAGE",
                    {
                        "tooltip": "One photo or an IMAGE batch. Can be combined with video."
                    },
                ),
                "options": ("STRING", {"default": "{}"}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def build(
        self,
        model_name="Identity",
        preset="Quality",
        save_model=True,
        save_references=False,
        save_report=False,
        video=None,
        images=None,
        options="{}",
    ):
        from comfy.model_management import (
            throw_exception_if_processing_interrupted as check,
        )
        from comfy.utils import ProgressBar
        import torch
        from .accelerator import Batches, Swapper
        from .engine import largest
        from .performance import Stats
        from .expressions import Network
        from .assets import ensure

        cfg, selection = settings(preset, options)
        if video is None and images is None and not selection:
            raise ValueError("Connect RV Load Video or an IMAGE source.")
        check()
        path = find_reactor()
        if path not in sys.path:
            sys.path.insert(0, path)
        from scripts import reactor_swapper as reactor
        from reactor_core.face_objects import Face
        from reactor_core.inswap import ARCFACE_STD_POINTS

        analysis = reactor.getAnalysisModel()
        points = ARCFACE_STD_POINTS + np.float32([8, 0])
        root = Path(folder_paths.models_dir)
        xseg = (
            Network(ensure(root, "face_parsing/xseg_1.onnx"), role="xseg")
            if cfg["visibility"]
            else None
        )
        pool = Pool()
        picked = Pool()
        rejected = Counter()
        samples = 0
        bar = ProgressBar(100)
        for img, source, selected_photo in tqdm(
            frames(video, images, selection, cfg["fps"], check),
            desc="[RV] Analyzing",
            unit="frame",
        ):
            samples += 1
            face = largest(analysis.get(img))
            if face is None:
                rejected["no_face"] += 1
                continue
            item, reason = assess(
                img, face, points, cfg, xseg, source, selected=selected_photo
            )
            if item is None:
                rejected[reason] += 1
            elif selected_photo:
                picked.add(item, False)
            else:
                pool.add(item, cfg["duplicates"])
        approved = pool.count + picked.count
        if selection.get("images"):
            print(
                f"[RV] Build selected: {picked.count}/{len(selection['images'])} usable photos, up to {cfg['maximum']} references. Quality ranks photos only."
            )
        print(
            f"[RV] {samples} samples, {approved} approved, {len(pool.items) + len(picked.items)} retained. Rejected {dict(rejected)}"
        )
        refs, valid = partition(pool, cfg, picked)
        bar.update_absolute(30)

        def model_for(c):
            data = dict(refs[c.indices[0]].face)
            data["embedding"] = c.embedding
            return Face(**data)

        targets = []
        if cfg["tests"] or cfg["self_test"]:
            weight = Path(
                os.getenv(
                    "RV_INSWAPPER", str(root / "insightface" / "inswapper_128.onnx")
                )
            )
            if not weight.is_file():
                raise FileNotFoundError(f"Missing INSwapper at {weight}")
            swapper = reactor.getFaceSwapModel(str(weight))
            batch = cfg["batch"] if torch.cuda.is_available() else 1
            runner = Batches(dict(batch_size=batch), Stats())
            if cfg["tests"]:
                targets = list(target_faces(analysis, points, cfg["tests"], check))
                if not targets:
                    raise ValueError("ReActor failed to detect validation targets.")

        def run(c, inputs):
            worker = Swapper(swapper, model_for(c), weight, runner)
            return worker.swap(inputs, 1)

        def recognize(img):
            f = Face(kps=points)
            analysis.models["recognition"].get(img, f)
            return f.embedding

        ranked = []
        winning_images = None
        winning_score = -np.inf

        def phase(items, start, end, label):
            nonlocal winning_images, winning_score
            if not items:
                return
            for i, c in enumerate(tqdm(items, desc=label, unit="model")):
                check()
                rendered = evaluate(c, refs, valid, targets, run, recognize, check)
                if c.scores["score"] > winning_score:
                    winning_score = c.scores["score"]
                    winning_images = rendered
                ranked.append(c)
                bar.update_absolute(start + int((end - start) * (i + 1) / len(items)))
            ranked.sort(key=lambda c: -c.scores["score"])

        phase(list(candidates(refs, cfg)), 30, 65, "[RV] Comparing blends")
        phase(list(variants(ranked, refs, cfg)), 65, 95, "[RV] Testing weights")
        best = ranked[0]
        face = model_for(best)
        selected = [refs[i].crop for i in best.indices]
        pairs = []
        if targets:
            target_crops = [t[0] for t in targets]
            pairs.extend(zip(target_crops, winning_images))
        self_scores = []
        if cfg["self_test"]:
            portraits = valid or refs
            test = [cv2.resize(r.crop, (128, 128)) for r in portraits[:4]]
            results = run(best, test)
            pairs.extend(zip(test, results))
            for r, res in zip(portraits, results):
                check()

                self_scores.append(float(unit(recognize(res)) @ r.vector))
        grid = make_grid(pairs or [(img, img) for img in selected])
        name = (
            re.sub(r"[^\w .-]", "_", Path(model_name).stem).strip(" .")[:72]
            or "Identity"
        )
        if re.fullmatch(r"CON|PRN|AUX|NUL|COM\d|LPT\d", name, re.I):
            name = "_" + name
        check()
        key = name + "_" + uuid4().hex[:10]
        folder = Path(folder_paths.get_output_directory()) / "Identities" / key
        if save_report or save_references:
            folder.mkdir(parents=True, exist_ok=False)
        if save_references:
            for i, img in enumerate(selected):
                write_png(folder / f"reference_{i + 1:02d}.png", img)
        report = dict(
            preset=preset,
            settings=cfg,
            samples=samples,
            rejected=dict(rejected),
            approved=approved,
            selected_photos=picked.count,
            targets=len(targets),
            validation=[r.source for r in valid],
            self_similarity=self_scores,
            references=[
                dict(
                    source=r.source,
                    quality=r.quality,
                    pose=r.angles,
                    pixels=np.rint(r.face.bbox[2:4] - r.face.bbox[:2])
                    .astype(int)
                    .tolist(),
                )
                for r in refs
            ],
            candidates=[c.report() for c in ranked],
        )
        previews = []
        temp = Path(folder_paths.get_temp_directory())
        temp.mkdir(exist_ok=True, parents=True)
        for i, img in enumerate([grid] + [r.crop for r in refs]):
            filename = f"rv_id_{key}_{i}.png"
            write_png(temp / filename, img)
            previews.append(filename)
        check()
        geometry = model_geometry.build(refs, root, points, check)
        check()
        if geometry is not None:
            face[model_geometry.KEY] = geometry
        else:
            print("[RV] No reliable head geometry. Using standard ReActor model.")
        report["head_geometry"] = geometry is not None
        report["model"] = export_model(face, name) if save_model else None
        if save_report:
            (folder / "report.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        print("[RV] Selected", best.report(), "Saved:", report["model"])
        bar.update_absolute(100)
        return {
            "ui": {"rv_identity": [dict(report, previews=previews)]},
            "result": (face, tensor(selected), tensor([grid])),
        }
