"""Rank faces and compare ordinary ReActor embeddings. BGR crops throughout."""

from dataclasses import dataclass, field
from pathlib import Path
import cv2
import numpy as np


def unit(vec):
    vec = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(vec)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Invalid face embedding. Check ReActor buffalo_l weights.")
    return vec / norm


@dataclass
class Reference:
    face: object
    crop: np.ndarray
    quality: float
    source: str
    angles: list

    def __post_init__(self):
        self.vector = unit(self.face.embedding)
        gray = cv2.cvtColor(self.crop[24:220, 32:224], cv2.COLOR_BGR2GRAY)
        small = (
            cv2.resize(gray, (24, 24), interpolation=cv2.INTER_AREA)
            .astype(np.float32)
            .flatten()
        )
        self.hash = (small - small.mean()) / max(
            np.linalg.norm(small - small.mean()), 1e-6
        )


@dataclass
class Pool:
    count: int = 0
    items: list = field(default_factory=list)

    def add(self, ref, duplicate):
        self.count += 1
        if duplicate:
            for i, old in enumerate(self.items):
                if old.hash @ ref.hash > 0.984 and old.vector @ ref.vector > 0.91:
                    if old.quality < ref.quality:
                        self.items[i] = ref
                    return
        self.items.append(ref)
        if len(self.items) > 48:
            self.items.sort(key=lambda a: -a.quality)
            self.items.pop()


def aligned(img, face, points, size=128):
    m, _ = cv2.estimateAffinePartial2D(np.float32(face.kps), points)
    if m is None:
        return None
    return cv2.warpAffine(img, m * (size / 128), (size, size))


def angles(kps):
    # The pose field in some ReActor versions is unreliable even for a frontal
    # face. Estimate degrees directly from SCRFD's five points and a generic head.
    p = np.asarray(kps, np.float64)
    d = float(np.linalg.norm(p[1] - p[0]))
    if d <= 0 or not np.isfinite(p).all():
        return np.full(3, np.inf)
    camera = np.array([[16 * d, 0, p[2, 0]], [0, 16 * d, p[2, 1]], [0, 0, 1.0]])
    shape = np.array(
        [
            [-1.0, 0, 0],
            [1, 0, 0],
            [0, 1.06, -0.77],
            [-0.79, 2.12, -0.12],
            [0.79, 2.12, -0.12],
        ]
    )
    ok, r, _ = cv2.solvePnP(
        shape, p, camera, None, np.zeros(3), np.array([0.0, -1.0, 32]), True
    )
    if not ok:
        return np.full(3, np.inf)
    return np.asarray(cv2.RQDecomp3x3(cv2.Rodrigues(r)[0])[0])


def assess(img, face, points, cfg, xseg, source, *, selected=False):
    if getattr(face, "embedding", None) is None or getattr(face, "pose", None) is None:
        raise ValueError(
            "Install the full ReActor buffalo_l models including recognition and 3D landmarks."
        )
    size = min(face.bbox[2:4] - face.bbox[:2])
    if selected:
        # Explicit picks bypass quality thresholds, never numerical validity.
        if (
            not np.isfinite(face.kps).all()
            or np.linalg.norm(face.kps[1] - face.kps[0]) < 1e-6
        ):
            return None, "alignment"
        try:
            unit(face.embedding)
        except ValueError:
            return None, "embedding"
    if not selected and face.det_score < cfg["confidence"]:
        return None, "confidence"
    pose = angles(face.kps)
    if selected and not np.isfinite(pose).all():
        pose = np.full(3, 90.0)
    if not selected and (
        not np.isfinite(pose).all()
        or np.any(np.abs(pose) > [cfg["pitch"], cfg["yaw"], cfg["roll"]])
    ):
        return None, "pose"
    crop = aligned(img, face, points, 256)
    if crop is None:
        return None, "alignment"
    gray = cv2.cvtColor(
        cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
    )[24:108, 28:100]
    detail = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    if not selected and detail < cfg["sharpness"]:
        return None, "blur"
    visible = 1.0
    if xseg is not None:
        mask = xseg.run(crop[None].astype(np.float32) / 255)[0].squeeze()
        visible = float((mask[78:202, 68:188] > 0.5).mean())
        if not selected and visible < cfg["visibility"]:
            return None, "occlusion"
    exposure = max(0, 1 - abs(float(gray.mean()) - 127) / 127)
    # Low weight for atypical mouth width. Do not reject expressions.
    p = face.kps
    expression = max(
        0.0,
        1 - abs(float(np.linalg.norm(p[4] - p[3]) / np.linalg.norm(p[1] - p[0])) - 0.8),
    )
    quality = (
        0.25 * min(1, np.sqrt(detail / 500))
        + 0.2 * max(0, 1 - np.linalg.norm(pose) / 45)
        + 0.15 * min(1, size / 384)
        + 0.15 * visible
        + 0.1 * face.det_score
        + 0.1 * exposure
        + 0.05 * expression
    )
    return Reference(face, crop, float(quality), source, pose.tolist()), None


def partition(group, cfg, picked=None):
    rows = sorted(group.items, key=lambda r: -r.quality)
    if picked and picked.items:
        # Reserve slots for manual choices even when video frames score higher.
        manual = sorted(picked.items, key=lambda r: -r.quality)
        rows = manual + rows
        cap = cfg["maximum"]
        rows[:cap] = sorted(rows[:cap], key=lambda r: -r.quality)
    if not rows:
        raise ValueError(
            "No suitable face found. Check the source, pose, confidence and blur settings."
        )
    # Always train with the best eligible photos. Use the next best ones for scoring.
    limit = cfg["maximum"]
    return rows[:limit], rows[limit : limit + 8]


@dataclass
class Candidate:
    method: str
    indices: tuple
    embedding: np.ndarray
    primary: int = 0
    scores: dict = field(default_factory=dict)

    def report(self):
        return dict(
            method=self.method,
            images=len(self.indices),
            ranks=[i + 1 for i in self.indices],
            primary=self.primary,
            **self.scores,
        )


def candidates(refs, cfg):
    n = len(refs)
    vectors = np.stack([r.face.embedding for r in refs]).astype(np.float32)
    for i in range(min(n, cfg["singles"])):
        yield Candidate("Single", (i,), vectors[i])
    for k in sorted(set(range(5, n + 1, 5)) | {n}):
        if k <= 1:
            continue
        v = vectors[:k]
        for method in ("Mean", "Median", "Mode", "Weighted"):
            if not cfg[method]:
                continue
            if method == "Mean":
                vec = v.mean(axis=0)
            if method == "Median":
                vec = np.median(v, axis=0)
            if method == "Mode":
                # Match scipy.stats.mode including ties, without adding a dependency.
                def mode(a):
                    vals, counts = np.unique(a, return_counts=True)
                    return vals[counts.argmax()]

                vec = np.apply_along_axis(mode, 0, v)
            if method == "Weighted":
                vec = np.average(
                    np.stack([r.vector for r in refs[:k]]),
                    axis=0,
                    weights=[r.quality for r in refs[:k]],
                )
                vec = unit(vec) * np.linalg.norm(v, axis=1).mean()
            if np.linalg.norm(vec) > 1e-8:
                yield Candidate(method, tuple(range(k)), vec.astype(np.float32))


def variants(ranked, refs, cfg):
    blend = cfg["influence"]
    if not blend:
        return
    bases = [c for c in ranked if len(c.indices) > 1][: cfg["finalists"]]
    for base in bases:
        for i in base.indices[: cfg["primaries"]]:
            mixed = unit(base.embedding) * (1 - blend) + refs[i].vector * blend
            yield Candidate(
                base.method,
                base.indices,
                unit(mixed) * np.linalg.norm(base.embedding),
                i + 1,
            )


def target_faces(analysis, points, count, check):
    sheet = cv2.imdecode(
        np.fromfile(Path(__file__).parent / "static" / "validation.png", np.uint8),
        cv2.IMREAD_COLOR,
    )
    h, w = sheet.shape[:2]
    for i in (0, 1, 2, 3, 4, 5, 6, 7):
        check()
        y, x = divmod(i, 4)
        cell = sheet[y * h // 2 : (y + 1) * h // 2, x * w // 4 : (x + 1) * w // 4]
        faces = analysis.get(cell)
        if faces:
            face = max(faces, key=lambda f: np.prod(f.bbox[2:4] - f.bbox[:2]))
            crop = aligned(cell, face, points)
            if crop is not None:
                yield crop, unit(face.embedding)
                count -= 1
                if not count:
                    return


def evaluate(candidate, refs, valid, targets, run, recognize, check):
    bank = np.stack([r.vector for r in valid or refs])
    source = float((bank @ unit(candidate.embedding)).mean())
    details = dict(reference=source)
    total = source
    swapped = None
    if targets:
        original = [t[0] for t in targets]
        swapped = run(candidate, original)
        features = []
        for image in swapped:
            check()
            features.append(unit(recognize(image)))
        similarities = (np.stack(features) @ bank.T).mean(axis=1)
        leakage = np.array([v @ t[1] for v, t in zip(features, targets)])
        details.update(
            transfer=float(similarities.mean()),
            spread=float(similarities.std()),
            leakage=float(leakage.mean()),
            per_target=similarities.tolist(),
        )
        total = (
            0.9 * details["transfer"]
            + 0.1 * source
            - 0.1 * details["spread"]
            - 0.1 * max(0.0, details["leakage"])
        )
    candidate.scores = dict(score=float(total), **details)
    return swapped
