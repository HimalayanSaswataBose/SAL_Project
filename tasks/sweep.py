"""Rank sweep for one task: LoRA ranks x {base, VICReg, SSL, SSL+VICReg}, queued on the node's GPUs.

    python -m tasks.sweep emotion                  # inside a GPU allocation, from ~/SAL_Project
    python -m tasks.sweep place_manner:place       # place_manner needs its target
    python -m tasks.sweep intonation --dry-run     # show the plan and which runs are already done
    python -m tasks.sweep intonation --report      # test macro-F1, conditions x ranks

Launch one task at a time. Each run is the task's own train.py with its defaults (steps, eval
cadence, batches, loss); the sweep adds only the rank and the condition flags, and writes to the
usual run directory runs/<group>/<encoder>/lora_r<rank>_s<seed>[_vicreg][_mrec]. Finished runs
(results.json present) are skipped, so a sweep cut short by the session limit resumes where it
stopped; an unfinished run directory is renamed <name>.partial-<time> and that run starts over
(checkpoints hold no optimiser state). It refuses to start while an unfinished run was written to
in the last 30 min, which usually means another sweep is still running it (--force overrides).

Each GPU runs --lanes runs at once. Two fit a 12 GB card: SSL+VICReg, the heaviest condition,
peaks at ~4.5 GB on phoneme batches (24k frames), and the other tasks' batches are no larger
(<= 19.2k frames). The queue starts the heaviest runs first (SSL, high rank) so cheap ones fill
the tail. Imports nothing heavy: --dry-run and --report work on the login node.
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RANKS = (8, 16, 32, 64)
CONDITIONS = {  # name -> (train.py flags, run-name suffix as built in common/cli.py)
    "base": ([], ""),
    "vicreg": (["--anticollapse", "vicreg"], "_vicreg"),
    "ssl": (["--ssl", "masked_recon"], "_mrec"),
    "ssl+vicreg": (["--ssl", "masked_recon", "--anticollapse", "vicreg"], "_vicreg_mrec"),
}
ACTIVE_SECONDS = 1800  # an unfinished run written to this recently is taken to be still running
TASKS = {  # name -> (module, extra train.py flags, run group)
    "phoneme": ("tasks.phoneme.train", [], "phoneme"),
    **{f"place_manner:{t}": ("tasks.place_manner.train", ["--target", t], f"place_manner_{t}")
       for t in ("manner", "place", "voicing")},
    "intonation": ("tasks.intonation.train", [], "intonation"),
    "emotion": ("tasks.emotion.train", [], "emotion"),
    "speaker_id": ("tasks.speaker_id.train", [], "speaker_id"),
}


def plan(args):
    module, extra, group = TASKS[args.task]
    base = ROOT / "runs" / ("_smoke" if args.smoke else "") / group / args.encoder
    jobs = []
    for cond in args.conditions:
        flags, suffix = CONDITIONS[cond]
        for rank in args.ranks:
            out = base / f"lora_r{rank}_s{args.seed}{suffix}"
            cmd = [sys.executable, "-m", module, *extra, "--mode", "lora", "--rank", str(rank),
                   "--encoder", args.encoder, "--seed", str(args.seed), *flags, "--out", str(out)]
            if args.smoke:
                cmd += ["--smoke", "--device", "cpu"]
            jobs.append({"cond": cond, "rank": rank, "out": out, "cmd": cmd})
    jobs.sort(key=lambda j: ("ssl" not in j["cond"], -j["rank"]))  # heaviest first
    return jobs


def gpus():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        return [g for g in visible.split(",") if g]
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return []
    return [str(i) for i, line in enumerate(out.splitlines()) if line.startswith("GPU")]


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def lane(device, todo, workers, failed):
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    if device != "cpu":
        env["CUDA_VISIBLE_DEVICES"] = device
    while True:
        try:
            job = todo.get_nowait()
        except queue.Empty:
            return
        out, t0 = job["out"], time.time()
        if out.exists():
            stale = out.with_name(f"{out.name}.partial-{time.strftime('%m%d%H%M%S')}")
            out.rename(stale)
            log(f"moved unfinished {out.name} -> {stale.name}")
        out.mkdir(parents=True)
        log(f"start {out.name} on {'GPU ' + device if device != 'cpu' else 'CPU'}")
        with open(out / "console.log", "w") as console:
            rc = subprocess.run([*job["cmd"], "--num-workers", str(workers)], cwd=ROOT, env=env,
                                stdout=console, stderr=subprocess.STDOUT).returncode
        if rc:
            failed.append(out.name)
        log(f"end   {out.name} exit {rc} ({(time.time() - t0) / 60:.0f} min)")


def report(args):
    jobs = plan(args)
    tests = None
    print(f"{args.task}: test macro-F1 (rows: condition, columns: rank)")
    for cond in args.conditions:
        cells = []
        for rank in args.ranks:
            res = next(j["out"] for j in jobs if j["cond"] == cond and j["rank"] == rank) / "results.json"
            if not res.exists():
                cells.append("-")
                continue
            r = json.loads(res.read_text())
            tests = tests or [k for k in r if isinstance(r[k], dict)]
            cells.append(" / ".join(f"{r[k]['macro_f1']:.4f}" for k in tests))
        print(f"  {cond:11s} " + "  ".join(f"r{rank}: {c}" for rank, c in zip(args.ranks, cells)))
    if tests and len(tests) > 1:
        print(f"  (cells: {' / '.join(tests)})")


def main():
    p = argparse.ArgumentParser(description="LoRA rank sweep over the four loss conditions for one task.")
    p.add_argument("task", choices=list(TASKS))
    p.add_argument("--ranks", type=lambda s: [int(x) for x in s.split(",")], default=list(RANKS))
    p.add_argument("--conditions", type=lambda s: s.split(","), default=list(CONDITIONS),
                   help=f"comma-separated subset of {','.join(CONDITIONS)}")
    p.add_argument("--encoder", default="d1024_L4")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lanes", type=int, default=2, help="runs at once per GPU")
    p.add_argument("--num-workers", type=int, default=None, help="data workers per run (default: CPUs/runs - 1)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true", help="restart unfinished runs even if written to recently")
    p.add_argument("--report", action="store_true")
    p.add_argument("--smoke", action="store_true", help="tiny encoder, 3 steps per run, on CPU, under runs/_smoke")
    args = p.parse_args()
    assert set(args.conditions) <= set(CONDITIONS), args.conditions
    if args.report:
        return report(args)

    jobs = plan(args)
    todo = [j for j in jobs if not (j["out"] / "results.json").exists()]
    devices = ["cpu"] if args.smoke else gpus()
    if not devices and not args.dry_run:
        sys.exit("no GPU visible: run inside a GPU allocation (or use --smoke)")
    lanes = [d for d in devices for _ in range(1 if args.smoke else args.lanes)]
    workers = args.num_workers or max(1, len(os.sched_getaffinity(0)) // max(1, len(lanes)) - 1)
    log(f"{args.task}: {len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to run on "
        f"{len(lanes)} lanes ({', '.join(devices) or 'no GPU'}), {workers} data workers each")
    active = []
    for j in todo:
        idle = time.time() - max((f.stat().st_mtime for f in j["out"].iterdir()), default=0) if j["out"].exists() else None
        if idle is not None and idle < ACTIVE_SECONDS:
            active.append(j["out"].name)
        print(f"   {j['out'].relative_to(ROOT)}" + ("" if idle is None else
              f"  (unfinished, last written {idle / 60:.0f} min ago: will restart)"), flush=True)
    if args.dry_run or not todo:
        return
    if active and not args.force:  # most likely another sweep is still running them
        sys.exit(f"refusing: {', '.join(active)} written in the last {ACTIVE_SECONDS // 60} min (--force to restart)")

    q, failed = queue.Queue(), []
    for j in todo:
        q.put(j)
    threads = [threading.Thread(target=lane, args=(d, q, workers, failed)) for d in lanes]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    log(f"{args.task}: sweep finished, {len(failed)} failed" + (f": {', '.join(failed)}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
