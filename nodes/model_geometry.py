"""RV geometry extension for ReActor Face dictionaries and safetensors."""

from dataclasses import dataclass
import numpy as np

KEY = "rv_head_v1"


@dataclass
class Geometry:
    widths: np.ndarray
    profile: np.ndarray
    proportions: np.ndarray
    length: float
    gap: float
    line: object


def decode(face):
    """Fail closed on unknown, truncated or implausible optional measurements."""
    value = getattr(face, KEY, None)
    if value is None and isinstance(face, dict):
        value = face.get(KEY)
    if value is None:
        return None
    try:
        v = np.asarray(value, dtype=np.float32)
    except (ValueError, TypeError, OverflowError):
        return None
    if v.shape != (55,) or not np.isfinite(v).all() or np.max(np.abs(v)) > 4:
        return None
    widths, length, gap = v[:15], float(v[48]), float(v[49])
    if not (
        0.75 < widths[5] < 1.85
        and 1.1 < length < 2.6
        and 0 <= gap <= 1
        and np.all((widths > 0) & (widths < 2))
    ):
        return None
    heights = v[50:]
    good = (heights > 0.26) & (heights < 1.1)
    line = (None, heights, good, None) if good.sum() >= 3 else None
    return Geometry(widths, v[15:45].reshape(15, 2), v[45:48], length, gap, line)


def build(refs, root, points, check):
    """Aggregate only approved aligned portraits, independently of blend ranking."""
    from . import head
    from .hair import analyze
    from .expressions import Balanced, Masks

    try:
        mesh = Balanced(root)
    except Exception as exc:
        print(f"[RV] Geometry unavailable, retaining ReActor identity: {exc}")
        return None
    rows = []
    for r in refs:
        check()
        try:
            shape = head.fit(r.crop, points * 2, mesh, points)
        except Exception as exc:
            print(f"[RV] Geometry fit failed: {exc}")
            break
        if shape is not None:
            rows.append((shape, r.crop))
    if not rows:
        return None
    # Favor relaxed faces when available. Never substitute a zero mouth gap
    # for a source set consisting entirely of open-mouth portraits.
    relaxed = [row for row in rows if row[0].gap <= 0.06]
    if len(relaxed) >= max(1, len(rows) // 3):
        rows = relaxed
    values = np.median(
        [
            np.concatenate(
                (
                    s.widths,
                    head.profile(s).ravel(),
                    head.proportions(s),
                    [s.length, s.gap],
                )
            )
            for s, _ in rows
        ],
        axis=0,
    )
    samples = [[] for _ in range(5)]
    try:
        parser = Masks(root, False, {})
    except Exception as exc:
        print(f"[RV] Skipping optional hairline: {exc}")
    else:
        for shape, crop in rows[:5]:
            check()
            try:
                line = head.hairline(shape, analyze(parser, crop, points * 2))
            except Exception as exc:
                print(f"[RV] Hairline analysis failed: {exc}")
                break
            if line is not None:
                for i in np.flatnonzero(line[2]):
                    samples[i].append(line[1][i])
    heights = [np.median(x) if x else 0 for x in samples]
    data = np.float32(np.concatenate((values, heights)))
    if decode({KEY: data}) is None:
        return None
    print(f"[RV] Head geometry from {len(rows)} portraits")
    return data
