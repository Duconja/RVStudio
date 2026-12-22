import hashlib
import sqlite3
import threading
import time
from contextlib import contextmanager
from collections import Counter, defaultdict, deque
import zlib
import cv2
import numpy as np
from .library import storage


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.providers = {}
        self.flags = {}
        self.reset()

    def reset(self):
        self.ms = Counter()
        self.counts = Counter()
        self.sizes = defaultdict(Counter)
        self.recent = defaultdict(lambda: deque(maxlen=1024))
        self.started = time.perf_counter()
        self.peak_used = 0
        self.last_sample = 0

    def record(self, k, ms):
        with self.lock:
            self.ms[k] += ms
            self.counts[k] += 1
            self.recent[k].append(ms)

    @contextmanager
    def stage(self, k):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.record(k, (time.perf_counter() - start) * 1000)

    def batch(self, k, size):
        with self.lock:
            self.sizes[k][size] += 1

    def sample(self):
        now = time.perf_counter()
        if now - self.last_sample < 0.25:
            return
        self.last_sample = now
        try:
            import torch

            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                self.peak_used = max(self.peak_used, (total - free) // 1048576)
        except (ImportError, RuntimeError):
            pass

    def report(self, count, cfg=None, *, log=True, finished=None):
        elapsed = (time.perf_counter() if finished is None else finished) - self.started
        cfg = cfg or {}
        self.sample()
        data = {
            "version": "1.10.0",
            "fps": round(count / max(0.00001, elapsed), 3),
            "elapsed": round(elapsed, 4),
            "frames": count,
            "resolution": cfg.get("resolution"),
            "mode": cfg.get("processing", "Legacy"),
            "requested": cfg.get("requested_workers", cfg.get("batch_size")),
            "effective_limit": cfg.get("effective_batch", cfg.get("batch_size")),
            "limits": cfg.get("model_limits", {}).copy(),
            "batch_histogram": {k: dict(v) for k, v in self.sizes.items()},
            "providers": dict(self.providers),
            "features": dict(self.flags),
            "ms_per_call": {
                k: round(v / self.counts[k], 3) for k, v in self.ms.items()
            },
            "ms_per_output_frame": {
                k: round(v / max(1, count), 3) for k, v in self.ms.items()
            },
            "p95_ms_last_1024_calls": {
                k: round(float(np.percentile(v, 95)), 3)
                for k, v in self.recent.items()
                if v
            },
            "counts": dict(self.counts),
        }
        try:
            import torch, onnxruntime

            data.update(
                torch=str(torch.__version__),
                onnxruntime=onnxruntime.__version__,
                cuda=torch.version.cuda,
            )
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                data.update(
                    gpu=torch.cuda.get_device_name(),
                    vram_used_MiB=(total - free) // 1048576,
                    device_peak_sampled_MiB=self.peak_used,
                )
        except (RuntimeError, ImportError):
            pass
        if log:
            print(
                "[RV] Performance",
                data["fps"],
                "FPS | batches",
                data["batch_histogram"],
                "| ms/output frame",
                data["ms_per_output_frame"],
            )
        return data


class Cache:
    """Small, bounded SQLite store. No raw video frames or identity vectors."""

    def __init__(self, scope, stats, enabled):
        self.stats = stats
        self.scope = scope.encode()
        self.detection_scope = self.scope
        self.db = None
        self.lock = threading.Lock()
        if not enabled:
            return
        try:
            self.db = sqlite3.connect(
                storage() / "analysis.sqlite",
                timeout=2,
                check_same_thread=False,
                isolation_level=None,
            )
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("CREATE TABLE IF NOT EXISTS cache(k BLOB UNIQUE,v BLOB)")
            self.db.execute("PRAGMA max_page_count=524288")
        except (OSError, sqlite3.Error) as e:
            print("[RV] Cache unavailable", e)
            self.db = None

    def get(self, kind, img, compute):
        key, value = self.lookup(kind, img)
        if value is not None:
            return value
        return self.store(key, compute())

    def many(self, kind, images, compute, shape):
        return self.planes(
            [(kind, img, shape) for img in images],
            lambda missing: compute([img for _, img, _ in missing]),
        )

    def planes(self, requests, compute):
        """Batch misses across plane types, retaining only the requested channels."""
        entries = [self.lookup(kind, img) for kind, img, _ in requests]
        missing = [
            request for request, (_, value) in zip(requests, entries) if value is None
        ]
        fresh = iter(compute(missing)) if missing else iter(())
        out = []
        for (_, _, shape), (key, value) in zip(requests, entries):
            if value is None:
                plane = next(fresh)
                np.clip(plane, 0, 1, out=plane)
                np.multiply(plane, 255, out=plane)
                np.rint(plane, out=plane)
                if key is not None:
                    self.store(key, plane.astype(np.uint8).tobytes())
            else:
                plane = np.frombuffer(value, np.uint8).reshape(shape).astype(np.float32)
            plane /= 255
            out.append(plane)
        return out

    def lookup(self, kind, img):
        if not self.db:
            return None, None
        with self.stats.stage("cache_lookup_" + kind):
            return self.read(kind, img)

    def read(self, kind, img):
        scope = {
            "detect": self.detection_scope,
            "xseg": b"xseg180",
            "mesh": getattr(self, "mesh_scope", b"mesh180"),
        }.get(kind, self.scope)
        h = hashlib.blake2b(
            scope + kind.encode() + str(img.shape).encode(), digest_size=20
        )
        h.update(memoryview(np.ascontiguousarray(img)))
        key = h.digest()
        with self.lock:
            try:
                row = self.db.execute(
                    "SELECT v FROM cache WHERE k=?", (key,)
                ).fetchone()
                if row:
                    buf = zlib.decompress(row[0])
                    self.stats.counts[kind + "_hits"] += 1
                    return key, buf
            except (sqlite3.Error, zlib.error):
                pass
        return key, None

    def store(self, key, value):
        if key is None:
            return value
        with self.stats.stage("cache_write"):
            return self.write(key, value)

    def write(self, key, value):
        packed = zlib.compress(value, 1)
        with self.lock:
            try:
                self.db.execute(
                    "INSERT OR REPLACE INTO cache VALUES(?,?)",
                    (key, packed),
                )
            except sqlite3.Error:
                try:
                    self.db.execute(
                        "DELETE FROM cache WHERE rowid IN (SELECT rowid FROM cache ORDER BY rowid LIMIT 1500)"
                    )
                except sqlite3.Error:
                    pass
        return value

    def close(self):
        if self.db:
            self.db.close()


class Track:
    """Ordered optical-flow prediction, periodically reset by the face detector."""

    def __init__(self, detect):
        self.detect = detect
        self.prev = None
        self.kps = None
        self.age = 0

    def __call__(self, img, token=None):
        scale = min(1, 800 / max(img.shape[:2]))
        gray = cv2.cvtColor(
            cv2.resize(img, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY
        )
        kps = None
        if (
            self.kps is not None
            and self.age < 4
            and self.prev.shape == gray.shape
            and cv2.absdiff(gray, self.prev).mean() < 20
        ):
            pts = np.ascontiguousarray(self.kps * scale, dtype=np.float32)
            nxt, ok, err = cv2.calcOpticalFlowPyrLK(self.prev, gray, pts, None)
            if ok.all() and np.max(err) < 15:
                back, valid, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, nxt, None)
                mat, inliers = cv2.estimateAffinePartial2D(pts, nxt)
                if (
                    valid.all()
                    and np.max(abs(back - pts)) < 1.25
                    and mat is not None
                    and inliers.sum() >= 4
                    and 0.90 < np.linalg.norm(mat[0, :2]) < 1.1
                ):
                    kps = nxt / scale
                    self.age += 1
        if kps is None:
            kps = self.detect(img, token) if token is not None else self.detect(img)
            self.age = 0
        self.kps = kps
        self.prev = gray
        return kps
