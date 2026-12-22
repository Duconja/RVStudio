import asyncio
import os
import subprocess
from pathlib import Path
from functools import lru_cache
from aiohttp import web
import folder_paths
from server import PromptServer
from .paths import find_ffmpeg
from .pipeline import FLAGS

EXT = {".mp4", ".m4v", ".mov", ".mkv", ".avi", ".webm", ".mpg", ".mpeg", ".ts"}
routes = PromptServer.instance.routes
slots = asyncio.Semaphore(3)


def roots():
    result = {"input": Path(folder_paths.get_input_directory()),
              "output": Path(folder_paths.get_output_directory())}
    for i, item in enumerate(os.getenv("RV_VIDEO_ROOTS", "").split(os.pathsep)):
        if item.strip():
            result[f"extra{i+1}"] = Path(item.strip()).expanduser()
    return result


def resolve(key, video=False):
    base, _, tail = key.partition("/")
    root = roots()[base].resolve(strict=True)
    path = (root/tail).resolve(strict=True)
    path.relative_to(root)
    if video:
        if path.suffix.lower() not in EXT or not path.is_file():
            raise ValueError("Choose a video from the gallery.")
    elif not path.is_dir():
        raise ValueError("Folder unavailable.")
    return path


def listing(key, extensions=EXT):
    if not key:
        return {"folders": [{"key": k, "label": f"{k} · {v.name}"} for k,v in roots().items()], "files": []}
    directory = resolve(key)
    folders, files = [], []
    for path in sorted(directory.iterdir(), key=lambda p: p.name.casefold()):
        if path.name.startswith(".") or path.is_symlink():
            continue
        item = {"key": key+"/"+path.name, "label": path.name}
        if path.is_dir():
            folders.append(item)
        elif path.suffix.lower() in extensions and path.is_file():
            item["v"] = str(path.stat().st_mtime_ns)
            files.append(item)
    return {"folders": folders, "files": files}


@routes.get("/rvstudio/list")
async def browse(request):
    try:
        return web.json_response(await asyncio.to_thread(listing, request.query.get("key","")))
    except (KeyError, OSError, ValueError):
        raise web.HTTPNotFound(text="Folder unavailable")


@lru_cache(maxsize=300)
def thumbnail(path, version):
    for sec in ("0.5", "0"):
        p = subprocess.run([find_ffmpeg(), "-nostdin", "-v", "error", "-threads", "1",
                            "-ss", sec, "-i", str(path), "-frames:v", "1",
                            "-vf", "scale=448:252:force_original_aspect_ratio=decrease",
                            "-threads", "1", "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
                           capture_output=True, creationflags=FLAGS, timeout=20)
        if p.stdout:
            return p.stdout
    raise ValueError("Thumbnail unavailable")


@routes.get("/rvstudio/{kind:thumb|play}")
async def media(request):
    try:
        path = resolve(request.query["key"], True)
        if request.match_info["kind"] == "play":
            return web.FileResponse(path, headers={"X-Content-Type-Options":"nosniff"})
        async with slots:
            data = await asyncio.to_thread(thumbnail, path, path.stat().st_mtime_ns)
        return web.Response(body=data, content_type="image/jpeg", headers={"Cache-Control":"private,max-age=3600"})
    except (KeyError, ValueError, OSError, subprocess.TimeoutExpired):
        raise web.HTTPNotFound()


# Browser fallback for containers and codecs without native playback.
preview_slots = asyncio.Semaphore(2)


@routes.get("/rvstudio/preview")
async def preview(request):
    try:
        path = resolve(request.query["key"], True)
    except (KeyError, ValueError, OSError):
        raise web.HTTPNotFound()
    async with preview_slots:
        proc = await asyncio.create_subprocess_exec(
            find_ffmpeg(), "-nostdin", "-loglevel", "error", "-threads", "2",
            "-re", "-i", str(path), "-map", "0:v:0", "-map", "0:a:0?",
            "-vf", "scale=w='min(1280,iw)':h=-2,pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-threads", "2", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-g", "24", "-c:a", "aac",
            "-movflags", "frag_keyframe+empty_moov+default_base_moof",
            "-f", "mp4", "pipe:1", stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, creationflags=FLAGS)
        response = web.StreamResponse(headers={"Content-Type":"video/mp4","Cache-Control":"no-store"})
        try:
            await response.prepare(request)
            while chunk := await proc.stdout.read(65536):
                await response.write(chunk)
        except ConnectionError:
            pass
        finally:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
            await proc.communicate()
        return response


@routes.get("/rvstudio/gallery")
async def standalone(request):
    return web.Response(content_type="text/html", text="""<!doctype html>
<meta charset="utf-8"><title>RV Studio 1.2</title>
<style>body{color:#eee;background:#101216;font:15px system-ui;max-width:1050px;margin:2vh auto;padding:0 14px}
input{background:#222;color:white;padding:8px;width:35%}</style>
<h2>RV Studio 1.2 · Video gallery</h2>
<p>Copy the folder and selected values below into the matching fields in the Load Video node.</p>
<label>folder <input id="folder" readonly></label>
<label>selected <input id="selected" readonly></label>
<div id="panel" style="margin-top:14px"></div>
<script type="module" src="./gallery120.js"></script>""")


@routes.get("/rvstudio/gallery120.js")
async def standalone_script(request):
    return web.FileResponse(Path(__file__).parent/"web120"/"gallery120.js")


@routes.post("/rvstudio/import")
async def import_video(request):
    return await _import_file(request, False)


@routes.post("/rvstudio/images/import")
async def import_image(request):
    return await _import_file(request, True)


async def _import_file(request, image):
    import hashlib
    import tempfile
    import av
    import re
    if request.headers.get("X-RV-Import") != "1":
        raise web.HTTPForbidden()
    name = request.query.get("name","")
    suffix = Path(name).suffix.lower()
    if suffix not in (IMAGE_EXT if image else EXT):
        raise web.HTTPBadRequest(text="Unsupported extension")
    directory = roots()["input"]/"RVImports"
    directory.mkdir(exist_ok=True)
    directory.resolve().relative_to(roots()["input"].resolve())
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as f:
        temp = Path(f.name)
    try:
        with temp.open("wb") as f:
            async for block in request.content.iter_chunked(1024*1024):
                digest.update(block)
                await asyncio.to_thread(f.write, block)
        def validate():
            if image:
                from PIL import Image
                with Image.open(temp) as photo:
                    if photo.format != Image.registered_extensions().get(suffix) or photo.width*photo.height > 64000000:
                        raise ValueError()
                    photo.load()
                return
            with temp.open("rb") as stream, av.open(stream, options={"protocol_whitelist":"file,pipe"}) as container:
                if not container.streams.video:
                    raise ValueError()
        try:
            await asyncio.to_thread(validate)
        except Exception:
            raise web.HTTPBadRequest(text="Invalid image" if image else "Invalid video")
        stem = re.sub(r'[^\w .-]', '_', Path(name).stem).strip(' .')[:60] or 'video'
        target = directory/f"{stem}_{digest.hexdigest()[:16]}{suffix}"
        if not target.exists():
            temp.replace(target)
        return web.json_response({"folder":"input/RVImports","selected":target.name})
    finally:
        temp.unlink(missing_ok=True)

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".avif"}


@lru_cache(maxsize=256)
def image_thumbnail(path, version):
    from io import BytesIO
    from PIL import Image, ImageOps

    with Image.open(path) as source:
        if source.width * source.height > 64000000:
            raise ValueError("Image too large for a thumbnail")
        source.thumbnail((448, 448))
        thumb = ImageOps.exif_transpose(source).convert("RGBA")
        buf = BytesIO()
        thumb.save(buf, format="PNG", compress_level=2)
        return buf.getvalue()


def image_path(key):
    parent, _, name = key.rpartition("/")
    if not name or name.startswith(".") or "\\" in name or ":" in name:
        raise ValueError("Invalid filename")
    directory = resolve(parent)
    path = directory / name
    if path.is_symlink() or path.suffix.lower() not in IMAGE_EXT or not path.is_file():
        raise ValueError("Invalid image")
    path.resolve(strict=True).relative_to(directory)
    return path


@routes.get("/rvstudio/images/{kind:list|thumb|view|info}")
async def images(request):
    from PIL import Image

    key = request.query.get("key", "")
    kind = request.match_info["kind"]
    try:
        if kind == "list":
            from .library import files
            return web.json_response(await asyncio.to_thread(files, key, True))
        path = image_path(key)
        if kind == "info":
            from .library import identify
            return web.json_response({"version":identify(path)})
        headers = {"X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=3600"}
        if kind == "view":
            return web.FileResponse(path, headers=headers)
        async with slots:
            data = await asyncio.to_thread(image_thumbnail, path, path.stat().st_mtime_ns)
        return web.Response(body=data, content_type="image/png", headers=headers)
    except (KeyError, ValueError, OSError, SyntaxError, Image.DecompressionBombError):
        raise web.HTTPNotFound()
