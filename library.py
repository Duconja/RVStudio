"""Load/Swap/Save routes. RVViewer continues using its original routes."""

import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from uuid import uuid4
import av
from aiohttp import web
import folder_paths
from server import PromptServer
from .gallery import listing, resolve, thumbnail, slots, roots
from .pipeline import FLAGS

routes = PromptServer.instance.routes


def storage():
    base = Path(getattr(folder_paths, "base_path", Path(__file__).parent.parent.parent))
    root = Path(os.environ.get("RV_CACHE_DIR", base / "user" / "rvstudio_cache"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def identify(path):
    st = path.stat()
    return hashlib.sha256(f"{path}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()


def atomic(file, data):
    tmp = file.with_suffix("." + uuid4().hex + ".part")
    try:
        tmp.write_bytes(data)
        tmp.replace(file)
    finally:
        tmp.unlink(missing_ok=True)


def inspect(path):
    target = storage() / (identify(path) + ".json")
    if target.exists():
        return json.loads(target.read_text())
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate or s.guessed_rate or 0)
        secs = (
            float(s.duration * s.time_base)
            if s.duration
            else (c.duration or 0) / av.time_base
        )
        data = dict(
            version=identify(path),
            duration=secs,
            fps=fps,
            width=s.width,
            height=s.height,
            frames=s.frames or round(secs * fps),
        )
    atomic(target, json.dumps(data).encode())
    return data


def files(key, pictures=False):
    from .gallery import IMAGE_EXT, image_path
    raw = key.strip().strip('"')
    # Accept pasted native paths only under configured roots.
    if raw and Path(raw).is_absolute():
        for label, base in roots().items():
            try:
                sub = Path(raw).resolve().relative_to(base.resolve())
            except ValueError:
                continue
            key = label + ("/" + sub.as_posix() if sub.parts else "")
            break
        else:
            raise ValueError("Add this folder to RV_VIDEO_ROOTS")
    data = listing(key, IMAGE_EXT) if pictures else listing(key)
    data["key"] = key
    for f in data["files"]:
        stat = (image_path(f["key"]) if pictures else resolve(f["key"], True)).stat()
        f.update(size=stat.st_size, mtime=stat.st_mtime)
    return data


def cached_thumb(path):
    target = storage() / (identify(path) + ".jpg")
    if not target.exists():
        atomic(target, thumbnail(path, path.stat().st_mtime_ns))
    return target


def proxy(path):
    from .paths import find_ffmpeg

    base = Path(folder_paths.get_temp_directory())
    base.mkdir(parents=True, exist_ok=True)
    target = base / ("rvproxy_" + identify(path) + ".mp4")
    if not target.exists():
        tmp = base / ("rvproxy_" + uuid4().hex + ".mp4")
        try:
            subprocess.run(
                [
                    find_ffmpeg(),
                    "-v",
                    "error",
                    "-nostdin",
                    "-i",
                    str(path),
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0?",
                    "-vf",
                    "scale=w='min(1280,iw)':h=-2,pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "3",
                    "-preset",
                    "veryfast",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-movflags",
                    "+faststart",
                    str(tmp),
                ],
                check=True,
                creationflags=FLAGS,
                timeout=1200,
            )
            if not target.exists():
                tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    return target


@routes.get("/rvstudio13/{op:list|thumb|info|temp|references|proxy}")
async def library(request):
    op = request.match_info["op"]
    key = request.query.get("key", "")
    try:
        if op == "references":
            return web.json_response(
                sorted(
                    f.name
                    for f in Path(folder_paths.get_input_directory()).iterdir()
                    if f.is_file()
                    and f.suffix.lower() in (".jpg", ".png", ".jpeg", ".webp")
                )
            )
        if op == "temp":
            if not re.fullmatch(
                r"rv_[0-9a-f]{32}(?:_(?:mask|overlay|occ|frame|source|detection|confidence|landmarks|alignment))?\.(mp4|png)",
                key,
            ):
                raise web.HTTPNotFound()
            target=Path(folder_paths.get_temp_directory()) / key
            if target.suffix==".png" and not target.exists():
                from .pipeline import preview_view
                async with slots:
                    await asyncio.to_thread(preview_view,target)
            return web.FileResponse(target)
        if op == "list":
            return web.json_response(await asyncio.to_thread(files, key))
        path = resolve(key, True)
        async with slots:
            if op == "proxy":
                return web.FileResponse(await asyncio.to_thread(proxy, path))
            if op == "info":
                return web.json_response(await asyncio.to_thread(inspect, path))
            return web.FileResponse(await asyncio.to_thread(cached_thumb, path))
    except (OSError, ValueError, IndexError, KeyError, subprocess.TimeoutExpired):
        raise web.HTTPNotFound(
            text="Choose a folder under input, output or RV_VIDEO_ROOTS."
        )


@routes.post("/rvstudio13/open-output")
async def open_output(request):
    if (
        request.remote not in ("127.0.0.1", "::1", "::ffff:127.0.0.1")
        or request.headers.get("X-RV-Local") != "1"
    ):
        raise web.HTTPForbidden(text="Available only on local ComfyUI.")
    path = folder_paths.get_output_directory()
    try:
        if os.name == "nt":
            os.startfile(path)
        else:
            subprocess.Popen(
                ["open" if sys.platform == "darwin" else "xdg-open", path],
                creationflags=FLAGS,
            )
    except OSError:
        raise web.HTTPBadRequest(text="No desktop file manager")
    return web.json_response({"ok": True})


def options(value):
    try:
        obj = json.loads(value or "{}")
        return obj if isinstance(obj, dict) else {}
    except (ValueError, TypeError):
        return {}


def encode_settings(data):
    # Pass the downstream encoder settings upstream before Comfy checks its cache.
    prompt = data.get("prompt", {})
    for node in prompt.values():
        if node.get("class_type") != "RVSave":
            continue
        i = node["inputs"]
        link = i.get("video")
        if not isinstance(link, list):
            continue
        parent = prompt.get(str(link[0]), {})
        if parent.get("class_type") != "RVSwap":
            continue
        args = parent["inputs"]
        cfg = options(args.get("options"))
        if not cfg.get("preview") or cfg.get("benchmark"):
            cfg["export"] = {
                k: i.get(k, v)
                for k, v in (("codec", "H.264"), ("encoder", "Auto"), ("quality", 18))
            }
        args["options"] = json.dumps(cfg, sort_keys=True)
    return data


if hasattr(PromptServer.instance, "add_on_prompt_handler"):
    PromptServer.instance.add_on_prompt_handler(encode_settings)
