import os
import sys
import shutil
from pathlib import Path


import folder_paths


# ============================================================
# Paths
# ============================================================

def clean_path(value):
    return os.path.abspath(os.path.expandvars(os.path.expanduser(
        str(value).strip().strip('"').strip("'")
    )))


def find_reactor():
    override = os.environ.get("REACTOR_PATH")
    roots = [Path(__file__).resolve().parent.parent]
    roots.extend(Path(p) for p in folder_paths.get_folder_paths("custom_nodes"))
    candidates = [Path(clean_path(override))] if override else []
    for root in roots:
        candidates.extend(root / name for name in (
            "comfyui-reactor", "ComfyUI-ReActor", "comfyui-reactor-node",
            "ComfyUI-ReActor-Node", "ComfyUI-ReActor-Node-main"
        ))
        if root.is_dir():
            candidates.extend(p for p in root.iterdir() if p.is_dir() and "reactor" in p.name.lower())
    for path in candidates:
        if (path / "scripts" / "reactor_swapper.py").is_file() and (path / "reactor_core" / "inswap.py").is_file():
            return str(path.resolve())
    raise RuntimeError("ReActor installation not found. Install ReActor in ComfyUI/custom_nodes or set REACTOR_PATH to its folder.")


def find_ffmpeg():
    override = os.environ.get("FFMPEG_BINARY")
    if override:
        path = clean_path(override)
        if os.path.isfile(path):
            return path
        found = shutil.which(override)
        if found:
            return found
    found = shutil.which("ffmpeg")
    if found:
        return found
    base = Path(folder_paths.base_path)
    exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    for root in (base, base.parent, Path(sys.executable).parent):
        for relative in (exe, "bin/" + exe, "ffmpeg/bin/" + exe):
            candidate = root / relative
            if candidate.is_file():
                return str(candidate)
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise RuntimeError("FFmpeg not found. Install FFmpeg and add its bin folder to PATH, or install imageio-ffmpeg in the ComfyUI Python environment.")


