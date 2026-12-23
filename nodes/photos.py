"""Still image nodes. Never encode photos as video or carry state between targets."""

import json
import numpy as np
from .gallery import image_path


class PhotoLoad:
    CATEGORY = "RV Studio"
    FUNCTION = "load"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("original_photo",)
    DESCRIPTION = (
        "Select a full-resolution photo, or queue selected photos as separate jobs."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder": (
                    "STRING",
                    {
                        "default": "input",
                        "tooltip": "Server folder under input, output or an RV_VIDEO_ROOTS entry.",
                    },
                ),
                "selected": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Select a thumbnail. Ctrl or Shift + click selects a batch.",
                    },
                ),
            }
        }

    @classmethod
    def IS_CHANGED(cls, folder, selected):
        from .library import identify

        try:
            return identify(image_path(folder + "/" + selected))
        except (OSError, ValueError, KeyError):
            return float("nan")

    def load(self, folder, selected):
        import torch
        from PIL import Image, ImageOps

        if not selected:
            raise ValueError("Select a photo in Load Image Gallery.")
        with Image.open(image_path(folder + "/" + selected)) as photo:
            if photo.width * photo.height > 64000000:
                raise ValueError("Choose an image of at most 64 megapixels.")
            rgb = ImageOps.exif_transpose(photo).convert("RGB")
            pixels = np.asarray(rgb, dtype=np.float32) / 255
        return (torch.from_numpy(pixels).unsqueeze(0),)


def choose_face(faces, target, shape):
    from .engine import largest

    if isinstance(target, tuple):
        x, y = target[0] * shape[1], target[1] * shape[0]
        hits = [
            f
            for f in faces
            if f.bbox[0] <= x <= f.bbox[2] and f.bbox[1] <= y <= f.bbox[3]
        ]
        if not hits:
            raise ValueError(
                "No detected face at the selected point. Click inside a face or clear the selection."
            )
        return min(
            hits,
            key=lambda f: (
                (f.bbox[0] + f.bbox[2] - 2 * x) ** 2
                + (f.bbox[1] + f.bbox[3] - 2 * y) ** 2
            ),
        )
    if target in ("Leftmost", "Rightmost"):
        return (min if target == "Leftmost" else max)(
            faces, key=lambda f: float(f.bbox[0] + f.bbox[2]), default=None
        )
    return largest(faces)


QUALITY = dict(
    preset="Quality",
    processing="True Batch",
    direct=True,
    photo_detail=True,
    boost=256,
    detection_mode="Enhanced",
    detection_sensitivity=0.55,
    crop_margin=0.45,
    refinement=0.65,
    stability="Quality",
    dual=True,
    protection="Adaptive",
    margin=7,
    sensitivity=0.85,
    soft=True,
    edge=6,
    restore="Adaptive",
    visibility=0.3,
    min_span=36,
    sharpness=180,
    color=0.45,
    texture=0.1,
    mouth=0.95,
    eyes=0.34,
    opacity=1,
    erode=0,
    feather=0,
    cache=True,
    adaptive=True,
    reserve=2048,
    gpu_mesh=False,
    gpu_masks=True,
    restore_io=True,
    tuned=None,
)


def settings(raw):
    from .library import options

    c = {**QUALITY, **options(raw)}
    for k in ("color", "texture", "opacity", "mouth", "eyes", "visibility"):
        c[k] = min(1, max(0, float(c[k])))
    c["boost"] = int(c["boost"])
    if c["boost"] not in (128, 256, 384, 512):
        raise ValueError("Invalid Pixel Boost size.")
    c["erode"] = min(8, max(0, int(c["erode"])))
    c["feather"] = min(12, max(0, float(c["feather"])))
    c["reserve"] = min(6144, max(0, int(c["reserve"])))
    c.update(
        temporal=False,
        tracking=False,
        smart_dual=False,
        frames=1,
        batch_size=1,
        preview="",
        lp_limit=1,
    )
    return c


class PhotoSwap:
    CATEGORY = "RV Studio"
    FUNCTION = "swap"
    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("original_photo", "final_image", "swap_mask")
    DESCRIPTION = "Swap one face per photo using a reference image or a ReActor face model. White in swap_mask means the swap or shape/hair adjustment is applied."

    @classmethod
    def INPUT_TYPES(cls):
        from .. import Swap

        schema = Swap.INPUT_TYPES()
        return {
            "required": {
                "original_photo": (
                    "IMAGE",
                    {
                        "tooltip": "Target photo. Preserves original dimensions and keeps separate photos independent."
                    },
                ),
                **{
                    k: schema["required"][k]
                    for k in ("expression_mode", "expression_strength", "occlusion")
                },
            },
            "optional": {
                "reference_image": (
                    "IMAGE",
                    {
                        "tooltip": "With a model, the first photo overrides head geometry and supplies hair. Without a model it also supplies identity."
                    },
                ),
                "face_model": schema["optional"]["face_model"],
                "additional_settings": (
                    "RV_PHOTO_SETTINGS",
                    {
                        "tooltip": "Head Morph uses the reference photo first, then RV model geometry. Hair effects require a photo."
                    },
                ),
                "options": (
                    "STRING",
                    {"default": json.dumps(QUALITY, separators=(",", ":"))},
                ),
            },
        }

    def swap(
        self,
        original_photo,
        expression_mode="Balanced",
        expression_strength=0.8,
        occlusion="Hybrid",
        reference_image=None,
        face_model=None,
        options="{}",
        additional_settings=None,
    ):
        from comfy.utils import ProgressBar
        from comfy.model_management import (
            throw_exception_if_processing_interrupted as check,
        )
        from .engine import prepare
        from .batch_console import report

        if reference_image is None and face_model is None:
            raise ValueError("Connect reference_image or a ReActor FACE_MODEL.")
        if (
            original_photo.ndim != 4
            or original_photo.shape[-1] < 3
            or not len(original_photo)
        ):
            raise ValueError("Expected a non-empty RGB IMAGE tensor [B,H,W,C].")
        hair = (
            additional_settings
            if additional_settings
            and any(
                additional_settings.get(k)
                for k in ("hair_color", "hair_volume", "head_morph")
            )
            else None
        )
        if hair and reference_image is None:
            from .model_geometry import decode

            geometry = decode(face_model) if hair.get("head_morph") else None
            hair = (
                dict(head_morph=True, geometry=geometry)
                if geometry is not None
                else None
            )
            if hair is None:
                print("[RV] No applicable photo add-ons. Using standard swap.")
        cfg = settings(options)
        target = cfg.get("photo_target", "Largest")
        if cfg.get("photo_point") is not None:
            target = tuple(map(float, cfg["photo_point"]))
            if len(target) != 2 or not all(0 <= v <= 1 for v in target):
                raise ValueError("Invalid face selection.")
        images = original_photo.detach().cpu().float()
        from .references import photo_buffer

        output = photo_buffer(images.shape)
        masks = photo_buffer(images.shape[:3])
        bar = ProgressBar(len(images))
        with report(cfg):
            check()
            process = prepare(
                reference_image,
                face_model,
                expression_mode,
                expression_strength,
                occlusion,
                cfg,
                photo_target=target,
                hair_settings=hair,
            )
            try:
                for i, image in enumerate(images):
                    check()
                    output[i].copy_(image)
                    masks[i].zero_()
                    process.reset()
                    frame = np.ascontiguousarray(
                        np.rint(image.numpy()[..., :3].clip(0, 1) * 255).astype(
                            np.uint8
                        )[:, :, ::-1]
                    )
                    deformation = None
                    if hair and hair.get("head_morph"):
                        frame, deformation = process.morph(frame)
                    if hasattr(process, "group"):
                        group = process.group
                        row = group.infer(group.prepare([frame]))[0]
                        result, found, region = group.finish(row)
                    else:
                        result, found, region = process(frame)
                    if found and region is not None:
                        roi, alpha = region[:2]
                        masks[i].numpy()[roi] = alpha
                        # Retain the exact incoming float values outside the composited region.
                        dst = output[i].numpy()[roi][..., :3]
                        active = alpha > 0
                        dst[active] = result[roi][active, ::-1].astype(np.float32) / 255
                        if deformation is not None:
                            bounds, influence = deformation
                            changed = (influence > 0) & (masks[i].numpy()[bounds] == 0)
                            output[i].numpy()[bounds][..., :3][changed] = (
                                frame[bounds][changed, ::-1].astype(np.float32) / 255
                            )
                        if hair and (hair.get("hair_color") or hair.get("hair_volume")):
                            process.hair.apply(output[i].numpy(), masks[i].numpy())
                        if deformation is not None:
                            combined = masks[i].numpy()[bounds]
                            np.maximum(combined, influence, out=combined)
                    else:
                        print(
                            f"[RV] Photo {i + 1}: no usable target face. Returning original and empty mask."
                        )
                    bar.update_absolute(i + 1)
            finally:
                process.close()
        with report(cfg, saving=True):
            return original_photo, output, masks
