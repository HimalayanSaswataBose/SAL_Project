"""Mid-run resume states (2026-11-16, the user: a PC worker that leaves at once or crashes hands its run on, and
the run goes on from its last saved epoch, on that PC or on Ada, instead of starting over). Stdlib only: the
sweep, the chain drivers and the PC client read these files without torch.

A state is a pair in one directory, written by common/trainer.py at an epoch's end:

    resume-e<NNNN>.pt     everything training needs to go on with epoch NNNN (weights that train, optimiser,
                          LR schedule, RNG streams, early-stopping counters, best.pt, the logs so far);
                          loadable with torch.load(weights_only=True): tensors and plain types only
    resume-e<NNNN>.json   what it is (epoch, step, max_steps, best, sec, host, gpu, torch, time, bytes)

The .json is written (or uploaded) after the .pt, so a state counts only once both exist. Directories:
a run's own directory (the run that saved it), <runs>/.resume/<run id> (a state fetched for a run about to
start: the PC client puts Ada's there) and <mirror>/.resume/<run id> (on Ada: ~/SAL_Project/runs/.resume,
where PC workers upload; compute nodes read home, not /share6).
"""
import json
import os
import re
import shutil
from pathlib import Path

NAME = re.compile(r"^resume-e(\d{4})\.json$")


def states(d):
    """[(epochs done, .pt, .json)] of the complete states in directory d, newest first."""
    d = Path(d)
    out = []
    try:
        names = os.listdir(d)
    except OSError:
        return out
    for n in names:
        m = NAME.match(n)
        if m and (d / f"resume-e{m[1]}.pt").is_file():
            out.append((int(m[1]), d / f"resume-e{m[1]}.pt", d / n))
    return sorted(out, reverse=True)


def latest(*dirs):
    """The newest complete state in any of dirs: (epochs done, .pt, .json) or None."""
    found = [s for d in dirs if d is not None for s in states(d)[:1]]
    return max(found, default=None)


def meta(state):
    try:
        return json.loads(Path(state[2]).read_text())
    except (OSError, ValueError, TypeError):
        return {}


def prune(d, keep=1):
    """Remove all but the newest `keep` complete states in d, and pieces older than the newest complete one
    (a .pt whose .json never came)."""
    d = Path(d)
    st = states(d)
    if not st:
        return
    newest = st[0][0]
    for e, pt, js in st[keep:]:
        for f in (js, pt):  # .json first: the pair stops counting before its .pt goes
            f.unlink(missing_ok=True)
    for f in d.glob("resume-e*.pt"):
        m = re.match(r"^resume-e(\d{4})\.pt$", f.name)
        if m and int(m[1]) < newest and not (d / f"resume-e{m[1]}.json").exists():
            f.unlink(missing_ok=True)


def place(state, dest, move=False):
    """Copy (or move) a state into directory dest: .pt first, then .json. Returns the new (e, pt, json)."""
    e, pt, js = state
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    new = (e, dest / pt.name, dest / js.name)
    for src, dst in ((pt, new[1]), (js, new[2])):
        if Path(src).resolve() == dst.resolve():
            continue
        tmp = dst.with_name(f".{dst.name}.tmp")
        if move:
            try:
                os.replace(src, dst)
                continue
            except OSError:  # another filesystem: copy, then remove
                pass
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
        if move:
            Path(src).unlink(missing_ok=True)
    return new


def remove(d):
    """Remove every state in d (and d itself when nothing else is left in it)."""
    d = Path(d)
    for f in list(d.glob("resume-e*")) + list(d.glob(".resume-e*")):
        f.unlink(missing_ok=True)
    try:
        d.rmdir()
    except OSError:
        pass
