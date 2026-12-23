import json
import re
import shutil
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import folder_paths
from .nodes.gallery import resolve
from .nodes.photos import PhotoLoad, PhotoSwap
from .nodes.references import ExtractReferences
from .nodes.hair import PhotoAddons
from .nodes.identity import IdentityBuilder
from .nodes.camera import CameraRealism
from .nodes.phone import PhoneCameraFX
from .nodes.batch_console import report as batch_report
from .nodes.pipeline import render,get_frame
from .nodes.library import roots
from server import PromptServer

WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
print("[RV Studio 2.5.0] Web UI /extensions/RVStudio/studio.js - Standalone /rvstudio/gallery")


class Load:
    CATEGORY = "RV Studio"
    RETURN_TYPES = ("RV_VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"folder": ("STRING", {"default":"input"}),
                             "selected": ("STRING", {"default":""})}}

    @classmethod
    def IS_CHANGED(cls, folder, selected):
        try:
            stat = resolve(folder+"/"+selected, True).stat()
            return f"{stat.st_mtime_ns}-{stat.st_size}"
        except (ValueError, KeyError, OSError):
            return float("nan")

    def load(self, folder, selected):
        if not selected:
            raise ValueError("Select a video thumbnail first.")
        return (resolve(folder+"/"+selected, True),)


class Swap:
    CATEGORY = "RV Studio"
    RETURN_TYPES = ("IMAGE", "RV_VIDEO", "MASK", "IMAGE")
    RETURN_NAMES = ("first_frame", "video", "first_mask", "preview_image")
    FUNCTION = "swap"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video": ("RV_VIDEO",{"tooltip":"Video selected in Load Video."}),
            "start_seconds": ("FLOAT", {"default":0., "min":0., "max":86400., "step":.1,"tooltip":"Start time in seconds. Set it here or from the Load Video timeline."}),
            "duration_seconds": ("FLOAT", {"default":10., "min":0., "max":86400., "step":.1, "tooltip":"Seconds to process. Use 0 for the rest of the video."}),
            "fps": ("FLOAT", {"default":0., "min":0., "max":240., "step":.001, "tooltip":"Output frame rate. Use 0 to keep the source rate."}),
            "parallel_frames": ("INT", {"default":2, "min":1, "max":32, "tooltip":"Batch size in True Batch, workers in Legacy (up to 8)"}),
            "expression_mode": (["Balanced","LivePortrait","Off"],{"tooltip":"Balanced uses facial landmarks. LivePortrait transfers motion with a neural model and needs more VRAM. Off skips expression transfer."}),
            "expression_strength": ("FLOAT", {"default":.8,"min":0.,"max":1.,"step":.05,"tooltip":"How closely to follow the original expression. Zero disables expression transfer."}),
            "occlusion": (["Hybrid","BiSeNet","Basic"],{"tooltip":"Hybrid adds XSeg to protect objects in front of the face. BiSeNet uses semantic face parsing alone. Basic uses a fixed feathered ellipse without object protection."})},
            "optional": {"source_image": ("IMAGE",{"tooltip":"Reference image used to extract the source identity."}), "face_model": ("FACE_MODEL",{"tooltip":"ReActor identity. Takes precedence over the reference image."}),
                "options":("STRING",{"default":"{}"})},
            "hidden":{"unique_id":"UNIQUE_ID","prompt":"PROMPT"}}

    def swap(self, video, start_seconds, duration_seconds, fps, parallel_frames,
             source_image=None, face_model=None, expression_mode="Balanced",
             expression_strength=.8, occlusion="Hybrid",options="{}",unique_id=None,prompt=None):
        import torch
        from comfy.utils import ProgressBar
        from comfy.model_management import throw_exception_if_processing_interrupted
        from .nodes.engine import prepare
        from .nodes.library import options as parse
        from .nodes.performance import Stats
        cfg=parse(options)
        cfg["reserve"]=min(6144,max(0,int(cfg.get("reserve",2048))))
        from .nodes.detection import configure
        configure(cfg)
        cfg["lock_threshold"]=min(1,max(0,float(cfg.get("lock_threshold",.4))))
        for key in ("opacity","texture","color","mouth","eyes","visibility"):
            if key in cfg:cfg[key]=min(1,max(0,float(cfg[key])))
        cfg["feather"]=min(12,max(0,float(cfg.get("feather",0))))
        cfg["erode"]=min(8,max(0,int(cfg.get("erode",0))))
        cfg["boost"]=int(cfg.get("boost",128))
        if cfg["boost"] not in (128,256,384,512):raise ValueError("Invalid Pixel Boost size.")
        if cfg.get("preview")=="clip":
            cfg["export"]={"codec":"H.264","encoder":"CPU","quality":16}
        anchor=get_frame(video,cfg["lock"][2]) if cfg.get("lock") else None
        requested=parallel_frames
        from .nodes.benchmark import profile,apply_profile,benchmark
        def make(options,metrics):
            return prepare(source_image,face_model,expression_mode,expression_strength,occlusion,options,metrics,anchor)
        cfg.setdefault("processing","Legacy")
        key=profile(cfg,expression_mode,occlusion)
        apply_profile(cfg,key)
        if cfg.pop("benchmark",False):
            def report(payload):
                if unique_id is not None:
                    PromptServer.instance.send_sync("rv16.benchmark",dict(payload,node=str(unique_id)),getattr(PromptServer.instance,"client_id",None))
            result=benchmark(video,start_seconds,cfg,key,expression_mode,make,throw_exception_if_processing_interrupted,report)
            cfg.update({k:v for k,v in result["best"].items() if k in ("batch_size","processing","gpu_masks","gpu_mesh","lp_limit")})
            cfg["benchmark_report"]=result
            parallel_frames=result["best"]["batch_size"]
            report(result)
        batch=cfg["processing"]=="True Batch"
        parallel_frames=min(32 if batch else 8,max(1,int(parallel_frames)))
        if not batch and cfg.get("adaptive",True) and torch.cuda.is_available():
            free,_=torch.cuda.mem_get_info()
            allowance=1500 if expression_mode=="LivePortrait" else 640
            parallel_frames=max(1,min(parallel_frames,int((free/1048576-cfg.get("reserve",2048))/allowance)))
        cfg["requested_workers"]=requested
        cfg["batch_size"]=parallel_frames
        stats=Stats()
        def notify(done,total,speed):
            if unique_id is not None:
                PromptServer.instance.send_sync("rv13.progress",{"node":str(unique_id),"done":done,"total":total,
                    "fps":round(speed,2),"eta":round((total-done)/speed,1)},getattr(PromptServer.instance,"client_id",None))
        with batch_report(cfg):
            first,path,mask=render(video,folder_paths.get_temp_directory(),start_seconds,duration_seconds,
                fps,parallel_frames,lambda:make(cfg,stats),throw_exception_if_processing_interrupted,ProgressBar,cfg,stats,notify)
        source_key=None
        for label,root in roots().items():
            try:source_key=label+"/"+video.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:continue
            break
        ident="FACE_MODEL" if face_model is not None else "image"
        graph=prompt or {}
        inputs=graph.get(str(unique_id),{}).get("inputs",{})
        ref=inputs.get("face_model" if face_model is not None else "source_image")
        if isinstance(ref,list):
            fields=graph.get(str(ref[0]),{}).get("inputs",{})
            for k in ("image","face_model","face_model_name","model_name"):
                if isinstance(fields.get(k),str):
                    ident=Path(fields[k]).stem
                    break
        cfg.update(source=source_key,reference=ident,expression_mode=expression_mode,
                   expression_strength=expression_strength,occlusion=occlusion,parallel_frames=parallel_frames)
        image = torch.from_numpy(first).unsqueeze(0)
        if cfg.get("preview") == "frame":
            preview_image = image
        else:
            # Skip only the preview branch during full renders and clip tests.
            from comfy_execution.graph import ExecutionBlocker
            preview_image = ExecutionBlocker(None)
        return image, (path, cfg), torch.from_numpy(mask).unsqueeze(0), preview_image


class Save:
    CATEGORY = "RV Studio"
    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"video":("RV_VIDEO",), "prefix":("STRING", {"default":"ReActor"}),
                  "codec":(["H.264","H.265"],),"encoder":(["Auto","NVENC","CPU"],),
                  "quality":("INT",{"default":18,"min":1,"max":40,"tooltip":"Lower = higher quality"}),
                  "auto_name":("BOOLEAN",{"default":True}),"save_json":("BOOLEAN",{"default":True})}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def save(self, video, prefix,codec="H.264",encoder="Auto",quality=18,auto_name=True,save_json=True):
        if isinstance(video,tuple):video,meta=video
        else:meta={}
        if meta.get("preview"):
            return {"ui":{"rv_preview":[dict(meta,file=video.name)]},"result":()}
        with batch_report(meta,saving=True):
            if auto_name and meta:
                prefix=prefix[:32]+"_"+Path(meta.get("source") or "video").stem[:32]+"_"+meta["reference"][:32]
            prefix = re.sub(r'[^\w. -]', '_', prefix).strip(" .")[:100] or "ReActor"
            name = f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}{video.suffix}"
            dest = Path(folder_paths.get_output_directory())/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            pending = dest.with_suffix(".part")
            started=time.perf_counter()
            try:
                shutil.copyfile(video, pending)
                pending.replace(dest)
            finally:
                pending.unlink(missing_ok=True)
            meta=dict(meta,stats=dict(meta.get("stats") or {},output_copy_ms=round((time.perf_counter()-started)*1000,2)))
            if save_json:
                from .nodes.library import atomic
                atomic(dest.with_suffix(".json"),json.dumps(dict(meta,output=name),ensure_ascii=False,indent=2).encode())
            print("[RV] Saved", dest)
            return {"ui":{"rv_saved":[name],"rv_meta":[meta]}, "result":()}


class Viewer:
    CATEGORY = "RV Studio"
    RETURN_TYPES = ()
    FUNCTION = "view"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"folder":("STRING", {"default":"output"})}}

    def view(self, folder):
        return ()


class ImageViewer(Viewer):
    """Browser-only image gallery, independent of execution."""


NODE_CLASS_MAPPINGS = {"RVPhotoAddons":PhotoAddons, "RVCameraRealism":CameraRealism, "RVPhoneCameraFX":PhoneCameraFX, "RVIdentityBuilder":IdentityBuilder, "RVExtractReferences":ExtractReferences, "RVPhotoLoad":PhotoLoad, "RVPhotoSwap":PhotoSwap,
                       "RVLoad":Load, "RVSwap":Swap, "RVSave":Save, "RVViewer":Viewer, "RVImageViewer":ImageViewer}
NODE_DISPLAY_NAME_MAPPINGS = {"RVPhotoAddons":"RV • Image FaceSwap Add-ons", "RVCameraRealism":"RV • Studio FX", "RVPhoneCameraFX":"RV • Phone Camera FX", "RVIdentityBuilder":"RV • Identity Builder", "RVExtractReferences":"RV • Extract Video References", "RVPhotoLoad":"RV • Load Image Gallery", "RVPhotoSwap":"RV • ReActor Image FaceSwap",
                              "RVLoad":"RV • Load Video", "RVSwap":"RV • ReActor FaceSwap",
                              "RVSave":"RV • Preview & Save", "RVViewer":"RV • Video Gallery",
                              "RVImageViewer":"RV • Image Gallery"}
