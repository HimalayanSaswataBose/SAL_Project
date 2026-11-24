"""Run leases shared by every executor of the runs (the user, 2026-11-16: a PC's GPU joins or leaves the work
seamlessly). Before a run starts, its executor leases it; a run leased by someone else is skipped. Leases expire
unless renewed, so the runs of an executor that disappears (a PC that leaves, a lost GPU session) return to the
pool by themselves.

Format, also written by ~/bin/adagpu-broker for PC workers: <root>/<run id>/lease.json =
{"owner": str, "expires": unix time, "since": unix time}, where <root> is the run mirror's .leases folder
(~/SAL_Project/runs/.leases) and <run id> the run's path below the mirror (task/encoder/run). Creating the
directory is the atomic step; an expired lease is moved aside (one rename wins) before it is taken over.
SAL_LEASES=0 switches leasing off (a PC worker's own sweep: the broker holds its lease).
"""
import json
import os
import shutil
import socket
import time
import uuid
from pathlib import Path

TTL = 1800  # s; executors renew every few minutes
ENABLED = os.environ.get("SAL_LEASES", "1") != "0"


def me():
    return f"{socket.gethostname()}:{os.getpid()}"


def _read(d):
    try:
        return json.loads((d / "lease.json").read_text())
    except (OSError, ValueError):
        return None


def _write(d, owner, ttl, since=None):
    now = time.time()
    tmp = d / f".lease.{uuid.uuid4().hex[:8]}"
    tmp.write_text(json.dumps({"owner": owner, "expires": now + ttl, "since": since or now}))
    os.replace(tmp, d / "lease.json")


def holder(root, rid, now=None):
    """Owner of the active lease on run `rid`, or None. A lease directory still without lease.json counts as
    held for a minute (it is being created)."""
    d = Path(root) / rid
    if not d.is_dir():
        return None
    now = now or time.time()
    lease = _read(d)
    if lease is None:
        try:
            return "?" if now - d.stat().st_mtime < 60 else None
        except OSError:
            return None
    return lease.get("owner") if lease.get("expires", 0) > now else None


def acquire(root, rid, owner=None, ttl=TTL):
    """Lease `rid` for `owner`; False if someone else holds it."""
    owner = owner or me()
    d = Path(root) / rid
    d.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(3):
        try:
            d.mkdir()
        except FileExistsError:
            h = holder(root, rid)
            if h == owner:
                return renew(root, rid, owner, ttl)
            if h is not None:
                return False
            aside = d.with_name(f"{d.name}.stale-{uuid.uuid4().hex[:8]}")
            try:  # expired or broken: one breaker wins the rename
                d.rename(aside)
                shutil.rmtree(aside, ignore_errors=True)
            except OSError:
                pass
            continue
        _write(d, owner, ttl)
        return True
    return False


def renew(root, rid, owner=None, ttl=TTL):
    """Extend `owner`'s lease; False if the lease is no longer theirs."""
    owner = owner or me()
    d = Path(root) / rid
    lease = _read(d)
    if not lease or lease.get("owner") != owner:
        return False
    _write(d, owner, ttl, lease.get("since"))
    return True


def release(root, rid, owner=None):
    owner = owner or me()
    d = Path(root) / rid
    lease = _read(d)
    if lease and lease.get("owner") == owner:
        try:
            (d / "lease.json").unlink()
            d.rmdir()
        except OSError:
            pass
