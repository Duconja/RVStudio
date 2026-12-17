import hashlib
import sqlite3
import threading
import time
from contextlib import contextmanager
from collections import Counter
import zlib
import cv2
import numpy as np
from .library import storage


class Stats:
    def __init__(self):
        self.ms = Counter()
        self.counts = Counter()
        self.lock = threading.Lock()
        self.started = time.perf_counter()

    @contextmanager
    def stage(self, k):
        start = time.perf_counter()
        try:
            yield
        finally:
            with self.lock:
                self.ms[k] += (time.perf_counter() - start) * 1000
                self.counts[k] += 1

    def report(self, count):
        elapsed = time.perf_counter() - self.started
        data = {
            "fps": round(count / max(0.00001, elapsed), 2),
            "elapsed": round(elapsed, 3),
            "ms_per_call": {
                k: round(v / self.counts[k], 2) for k, v in self.ms.items()
            },
            "counts": dict(self.counts),
        }
        try:
            import torch

            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                data.update(
                    gpu=torch.cuda.get_device_name(),
                    vram_used_MiB=(total - free) // 1048576,
                )
        except Exception:
            pass
        print("[RV] Performance", data)
        return data


class Cache:
    """Small, bounded SQLite store. No raw video frames or identity vectors."""

    def __init__(self, scope, stats, enabled):
        self.stats = stats
        self.scope = scope.encode()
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
        entries = [self.lookup(kind, img) for img in images]
        missing = [img for img, (_, value) in zip(images, entries) if value is None]
        fresh = iter(compute(missing)) if missing else iter(())
        out = []
        for key, value in entries:
            if value is None:
                raw = np.rint(next(fresh).clip(0, 1) * 255).astype(np.uint8)
                value = self.store(key, raw.tobytes())
            out.append(
                np.frombuffer(value, np.uint8).reshape(shape).astype(np.float32) / 255
            )
        return out

    def lookup(self, kind, img):
        if not self.db:
            return None, None
        h = hashlib.blake2b(
            self.scope + kind.encode() + str(img.shape).encode(), digest_size=20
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

    def __call__(self, img):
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
            kps = self.detect(img)
            self.age = 0
        self.kps = kps
        self.prev = gray
        return kps
