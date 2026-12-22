"""Console-only status for separate ComfyUI jobs belonging to one selection."""

from collections import OrderedDict
from contextlib import contextmanager
from threading import Lock

from tqdm import tqdm

_runs = OrderedDict()
_lock = Lock()


def _valid(job):
    return (
        isinstance(job, dict)
        and isinstance(job.get("run"), str)
        and isinstance(job.get("total"), int)
        and isinstance(job.get("index"), int)
        and 0 <= job["index"] < job["total"] <= 100000
    )


def _label(value):
    return "".join(c if c.isprintable() else " " for c in str(value)[:120])


def frame_title(cfg):
    job = cfg.get("batch_run")
    if not _valid(job):
        return "RV FaceSwap"
    return f"RV {job['index'] + 1}/{job['total']} {_label(job.get('name', ''))[:32]}"


def _update(job, status):
    run, i, total = job["run"], job["index"], job["total"]
    with _lock:
        if run not in _runs or _runs[run]["total"] != total:
            _runs[run] = dict(total=total, names={}, states={})
        _runs.move_to_end(run)
        # A queue can be cleared externally with no completion callback.
        if len(_runs) > 32:
            _runs.popitem(last=False)
        batch = _runs[run]
        names, states = batch["names"], batch["states"]
        labels = job.pop("names", None)
        if isinstance(labels, list):
            names.update((j, _label(n)) for j, n in enumerate(labels[:total]))
        names[i] = _label(job.get("name", names.get(i, "")))
        states[i] = status
        saved = sum(v == "Completed" for v in states.values())
        failed = sum(v == "Failed" for v in states.values())
        finished = saved + failed
        width = 24 * finished // total
        bar = "#" * width + "-" * (24 - width)
        lines = [
            f"[RV] Batch Progress {finished}/{total} [{bar}] {finished / total:.0%}"
            f" | {'Processed' if job.get('photo') else 'Saved'} {saved} | Failed {failed}"
        ]
        start = min(max(i - 3, 0), max(total - 10, 0))
        end = min(start + 10, total)
        for j in range(start, end):
            name = names.get(j) or f"Job {j + 1}"
            state = states.get(j, "Waiting")
            lines.append(f"  {j + 1:>3}. {state:<10} {name}")
        if end < total:
            lines.append(f"       ... {total - end} more")
        if finished == total:
            del _runs[run]
        tqdm.write("\n".join(lines))


@contextmanager
def report(cfg, saving=False):
    job = cfg.get("batch_run")
    if not _valid(job):
        yield
        return
    if not saving:
        _update(job, "Processing")
    try:
        yield
    except BaseException:
        _update(job, "Failed")
        raise
    if saving:
        _update(job, "Completed")
