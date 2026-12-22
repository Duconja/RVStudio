import math
import time
import cv2
from functools import lru_cache
import subprocess
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, closing, ExitStack, nullcontext
from fractions import Fraction
from pathlib import Path
from uuid import uuid4

import av
import numpy as np
from tqdm import tqdm
from .paths import find_ffmpeg
from .batch_console import frame_title

FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@lru_cache(maxsize=8)
def usable_nvenc(binary, codec):
    test = [
        binary,
        "-nostdin",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=s=320x240:d=0.1",
        "-frames:v",
        "1",
        "-c:v",
        codec,
        "-f",
        "null",
        "-",
    ]
    try:
        return (
            subprocess.run(
                test,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=12,
                creationflags=FLAGS,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


def codec_args(settings):
    hevc = settings.get("codec") == "H.265"
    quality = str(min(40, max(0, int(settings.get("quality", 18)))))
    codec = "hevc_nvenc" if hevc else "h264_nvenc"
    nv = settings.get("encoder", "Auto") != "CPU" and usable_nvenc(find_ffmpeg(), codec)
    if not nv and settings.get("encoder") == "NVENC":
        print("[RV] NVENC unavailable, using CPU.")
    if nv:
        args = [
            "-c:v",
            codec,
            "-preset",
            "p4",
            "-rc",
            "vbr",
            "-cq",
            quality,
            "-b:v",
            "0",
        ]
    else:
        args = [
            "-c:v",
            "libx265" if hevc else "libx264",
            "-crf",
            quality,
            "-preset",
            "veryfast",
        ]
        if hevc:
            args += ["-x265-params", "log-level=error:pools=2"]
    settings["actual_encoder"] = args[1]
    return args + (["-tag:v", "hvc1"] if hevc else [])


@contextmanager
def encoder(source, destination, shape, rate, start, length, settings):
    h, w = shape[:2]
    cmd = [
        find_ffmpeg(),
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-framerate",
        str(rate),
        "-i",
        "pipe:0",
        "-ss",
        str(start),
        "-t",
        str(length),
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        *codec_args(settings),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    with tempfile.TemporaryFile() as errors:
        p = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stderr=errors, creationflags=FLAGS
        )
        try:
            yield p.stdin
            p.stdin.close()
            if p.wait():
                raise BrokenPipeError
        except (BrokenPipeError, OSError) as exc:
            if p.poll() is None:
                p.kill()
            p.wait()
            errors.seek(0)
            raise RuntimeError(
                "FFmpeg failed: " + errors.read().decode(errors="replace")
            ) from exc
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            if not p.stdin.closed:
                try:
                    p.stdin.close()
                except OSError:
                    pass


def samples(container, stream, start, rate, count, check):
    origin = stream.start_time or 0
    if start:
        container.seek(origin + int(start / stream.time_base), stream=stream)
    index = 0
    previous = None
    for frame in container.decode(stream):
        check()
        if frame.pts is None:
            raise ValueError("Missing video timestamps. Remux this video to MP4.")
        time = float((frame.pts - origin) * stream.time_base)
        if previous is None:
            previous = frame
        while index < count and start + index / float(rate) < time - 1e-7:
            yield previous
            index += 1
        if index == count:
            return
        previous = frame
    if previous is None or count - index > max(
        2,
        math.ceil(
            float(rate)
            * float((getattr(previous, "duration", 0) or 0) * stream.time_base)
        )
        + 1,
    ):
        raise ValueError(
            "Unexpected end of video. Check the duration or use a shorter clip."
        )
    for _ in range(index, count):
        yield previous


def pixels(frame):
    bgr = frame.to_ndarray(format="bgr24")
    turns = round(getattr(frame, "rotation", 0) / 90)
    if turns:
        return np.rot90(bgr, turns).copy()
    # Native BGR may alias the decoder's buffer, unlike a format conversion.
    if frame.format.name != "bgr24" and bgr.flags.writeable and bgr.flags.c_contiguous:
        return bgr
    return bgr.copy()


def ordered(frames, process, workers, check, reader=None):
    reader = reader or pixels
    stats = getattr(process, "stats", None)
    if hasattr(process, "group"):
        from .groups import grouped

        yield from grouped(frames, process.group, check, reader)
        return
    queue = deque()
    last = None
    future = None
    previous = completed = None

    def resolve(job):
        nonlocal previous, completed
        if job is not previous:
            with stats.stage("consumer_wait") if stats else nullcontext():
                result = job.result()
            completed = (
                process.finalize(result) if hasattr(process, "finalize") else result
            )
            previous = job
        return completed

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rv") as pool:
        try:
            for frame in frames:
                check()
                # Several output timestamps may refer to the same decoded image.
                if frame is not last:
                    raw = reader(frame)
                    if isinstance(raw, tuple):
                        img, token = raw
                        item = (
                            (img, process.plan(img, token))
                            if hasattr(process, "plan")
                            else (img, token, None)
                        )
                    else:
                        item = (
                            (raw, process.plan(raw))
                            if hasattr(process, "plan")
                            else raw
                        )
                    future = pool.submit(process, item)
                    last = frame
                queue.append(future)
                if len(queue) >= workers + 1:
                    yield resolve(queue.popleft())
            while queue:
                check()
                yield resolve(queue.popleft())
        finally:
            for job in queue:
                job.cancel()


def render(
    source,
    temp,
    start,
    duration,
    fps,
    workers,
    prepare,
    check,
    progress,
    cfg=None,
    stats=None,
    notify=None,
):
    requested_at = time.perf_counter()
    cfg = {} if cfg is None else cfg
    process = None
    kind = cfg.get("preview")
    settings = cfg.setdefault("export", {})
    output = Path(temp) / f"rv_{uuid4().hex}.mp4"
    output.parent.mkdir(exist_ok=True, parents=True)
    try:
        with open_input(source, cfg) as container:
            stream = container.streams.video[0]
            native = stream.average_rate or stream.guessed_rate
            if not native or native <= 0:
                raise ValueError("Video FPS unavailable.")
            seconds = (
                float(stream.duration * stream.time_base)
                if stream.duration
                else stream.frames / float(native)
                if stream.frames
                else (container.duration or 0) / av.time_base
            )
            if not 0 <= start < seconds:
                raise ValueError(f"Start must be within {seconds:.3f} seconds.")
            length = min(duration or seconds, seconds - start)
            rate = Fraction(str(fps)).limit_denominator(100000) if fps else native
            count = max(1, math.ceil(length * float(rate) - 1e-6))
            if kind == "frame":
                count = 1
                length = min(length, 1 / float(rate))
            cfg.update(start=start, duration=length, rate=float(rate), frames=count)
            total = stream.frames or f"~{round(seconds * float(native))}"
            print(
                f"\n[RV] {Path(source).name} | {seconds:.3f} s | {total} frames | {float(native):.3f} FPS"
            )
            print(
                f"[RV] Start {start:.3f} s | {length:.3f} s | {count} frames | {float(rate):.3f} FPS | {cfg.get('processing', 'Legacy')} x{workers}",
                flush=True,
            )
            cfg["resolution"] = [stream.width, stream.height]
            process = prepare()
            stamp = None
            if getattr(process, "frame_keys", False):
                path = Path(source).resolve()
                st = path.stat()
                stamp = (
                    str(path),
                    st.st_size,
                    st.st_mtime_ns,
                    st.st_ctime_ns,
                    stream.index,
                    str(stream.time_base),
                    cfg.get("hardware_decode", False),
                )

            def read(f):
                with stats.stage("bgr_conversion") if stats else nullcontext():
                    img = pixels(f)
                if kind == "frame":
                    save_png(output, "source", img)
                if stamp is None or f.pts is None:
                    return img
                # PTS, source version and a small visual check. Never hash the entire BGR frame.
                key = repr(
                    (stamp, f.pts, img.shape, getattr(f, "rotation", 0))
                ).encode()
                sample = img[
                    :: max(1, img.shape[0] // 16), :: max(1, img.shape[1] // 16)
                ]
                return img, np.frombuffer(key + sample.tobytes(), dtype=np.uint8)

            bar = progress(count)
            began = last = time.perf_counter()
            if stats:
                stats.started = began
                stats.sample()
            frames = samples(container, stream, start, rate, count, check)
            if stats:
                frames = timed_decode(frames, stats)
            results = ordered(frames, process, workers, check, read)
            hits = 0
            with (
                closing(results),
                ExitStack() as stack,
                tqdm(total=count, unit="frame", desc=frame_title(cfg)) as log,
            ):
                for i, (frame, found, region) in enumerate(results):
                    check()
                    if i == 0:
                        first = frame[:, :, ::-1].astype(np.float32) / 255
                        preview = np.zeros(frame.shape[:2], np.float32)
                        if region is not None:
                            roi, alpha = region[:2]
                            preview[roi] = alpha
                        if kind == "frame":
                            save_png(output, "frame", frame)
                            data = {
                                k: getattr(stats, "debug_" + k)
                                for k in ("template", "detection", "mesh")
                                if getattr(stats, "debug_" + k, None) is not None
                            }
                            data.update(side=cfg.get("boost", 128), shape=preview.shape)
                            if region is not None:
                                data.update(
                                    origin=[sl.start or 0 for sl in roi],
                                    mask=np.uint8(alpha * 255),
                                    overlay=alpha > 0.1,
                                )
                                if len(region) > 2 and region[2] is not None:
                                    data["occ"] = np.uint8(region[2] * 255)
                            np.savez(output.with_suffix(".npz"), **data)
                        else:
                            with (
                                stats.stage("encoder_start") if stats else nullcontext()
                            ):
                                pipe = stack.enter_context(
                                    encoder(
                                        source,
                                        output,
                                        frame.shape,
                                        rate,
                                        start,
                                        length,
                                        settings,
                                    )
                                )
                    if frame.shape != first.shape:
                        raise ValueError("Video resolution changed during the clip.")
                    if kind != "frame":
                        with stats.stage("encoder_feed") if stats else nullcontext():
                            pipe.write(memoryview(np.ascontiguousarray(frame)))
                    now = time.perf_counter()
                    if stats:
                        stats.sample()
                    if notify and (now - last > 0.25 or i + 1 == count):
                        notify(i + 1, count, (i + 1) / max(0.001, now - began))
                        last = now
                    hits += int(found)
                    log.update()
                    bar.update_absolute(i + 1)
                if kind != "frame":
                    with stats.stage("encoder_flush") if stats else nullcontext():
                        stack.close()
            print(f"[RV] Face found in {hits}/{count} frames.")
            if stats:
                finished = time.perf_counter()
                total_elapsed = finished - requested_at
                report = stats.report(count, cfg, finished=finished)
                report.update(
                    setup_ms=round((began - requested_at) * 1000, 2),
                    render_s=round(total_elapsed, 4),
                    render_fps=round(count / total_elapsed, 3),
                    encoder=settings.get("actual_encoder")
                    if kind != "frame"
                    else "PNG",
                )
                cfg["stats"] = report
            cfg["hits"] = hits
            return (
                first,
                output.with_name(output.stem + "_frame.png")
                if kind == "frame"
                else output,
                preview,
            )
    except BaseException:
        output.unlink(missing_ok=True)
        if kind == "frame":
            output.with_suffix(".npz").unlink(missing_ok=True)
            for suffix in (
                "frame",
                "source",
                "mask",
                "occ",
                "overlay",
                "detection",
                "confidence",
                "landmarks",
                "alignment",
            ):
                output.with_name(output.stem + "_" + suffix + ".png").unlink(
                    missing_ok=True
                )
        raise

    finally:
        if hasattr(process, "close"):
            process.close()


def save_png(path, suffix, image):
    ok, data = cv2.imencode(".png", np.uint8(image))
    if not ok:
        raise RuntimeError("Preview encoding failed.")
    path.with_name(path.stem + "_" + suffix + ".png").write_bytes(data.tobytes())


def get_frame(source, at):
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        return pixels(
            next(
                samples(
                    container, stream, at, stream.average_rate or 25, 1, lambda: None
                )
            )
        )


def timed_decode(frames, stats):
    while True:
        try:
            start = time.perf_counter()
            frame = next(frames)
        except StopIteration:
            return
        stats.record("decode", (time.perf_counter() - start) * 1000)
        yield frame


def open_input(source, cfg):
    if cfg.get("nvdec"):
        c = None
        try:
            from av.codec.hwaccel import HWAccel

            c = av.open(
                str(source), hwaccel=HWAccel("cuda", allow_software_fallback=True)
            )
            cfg["hardware_decode"] = bool(
                getattr(c.streams.video[0].codec_context, "is_hwaccel", False)
            )
            return c
        except (
            ImportError,
            AttributeError,
            RuntimeError,
            OSError,
            ValueError,
            TypeError,
            NotImplementedError,
        ) as e:
            if c is not None:
                c.close()
            print("[RV] Hardware decoding unavailable, using CPU.", e)
    cfg["hardware_decode"] = False
    return av.open(str(source))


def preview_view(path):
    """Materialize one diagnostic PNG from the render's local sidecar."""
    from types import SimpleNamespace
    from .detection import draw_views, VIEWS

    stem, name = path.stem.rsplit("_", 1)
    if name not in (*VIEWS, "mask", "occ", "overlay"):
        return

    def read(suffix):
        raw = path.with_name(stem + "_" + suffix + ".png").read_bytes()
        return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)

    with np.load(path.with_name(stem + ".npz"), allow_pickle=False) as data:
        if name in VIEWS:
            stats = SimpleNamespace(
                debug_detection=data.get("detection"), debug_mesh=data.get("mesh")
            )
            image = next(
                img
                for key, img in draw_views(
                    read("source"), stats, data.get("template"), int(data["side"])
                )
                if key == name
            )
        else:
            image = (
                read("frame")
                if name == "overlay"
                else np.zeros(tuple(data["shape"]), np.uint8)
            )
            if name in data:
                a = data[name]
                y, x = data["origin"]
                region = image[y : y + a.shape[0], x : x + a.shape[1]]
                if name == "overlay":
                    tint = np.full_like(region, [112, 230, 48])
                    region[a] = cv2.addWeighted(region, 0.55, tint, 0.45, 0)[a]
                else:
                    region[:] = a
    temp = path.with_name(uuid4().hex + ".tmp")
    try:
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("PNG encoding failed")
        temp.write_bytes(png.tobytes())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
