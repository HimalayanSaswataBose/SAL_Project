"""Rank sweep for one task: LoRA ranks 8-256 x {base, VICReg, SSL, SSL+VICReg} (24 runs), queued on the node's GPUs.

    python -m tasks.sweep emotion                  # inside a GPU allocation, from ~/SAL_Project
    python -m tasks.sweep place_manner:place       # place_manner needs its target
    python -m tasks.sweep intonation --dry-run     # show the plan and which runs are already done
    python -m tasks.sweep intonation --report      # test macro-F1, conditions x ranks
    python -m tasks.sweep emotion --runs /scratch/$USER/SAL_Project/runs --mirror ~/SAL_Project/runs
    python -m tasks.sweep emotion:pitch --ranks 16,256 --conditions base --lr 1e-3,3e-4,1e-4   # LR pilot
    python -m tasks.sweep phoneme --mode full             # full-rank baseline: one run per condition
    python -m tasks.sweep phoneme --mode head             # decoder-only baseline (rank 0): one run

Launch one task at a time. Each run is the task's own train.py with its defaults (steps, eval
cadence, batches, loss); the sweep adds only the rank and the condition flags, and writes to
<runs>/<group>/<encoder>[_patch]/lora_r<rank>_s<seed>[_vicreg][_mrec] (default <runs> = <repo>/runs);
--mode full (every encoder weight trains from W0) and --mode head (frozen encoder, decoder only) are
the two ends of the rank axis: no rank, runs named full_s<seed>... and head_s<seed>...; head runs only
the base condition, since SSL and VICReg need trainable encoder weights.
--frontend picks the encoder front end (fbank: filterbank frames + conv subsampling, the default;
patch: AST-style spectrogram patches), and patch runs live under <encoder>_patch.

--mirror keeps a copy of every run's small files (config, logs, epochs.jsonl, results.json,
console log; refreshed every 5 min; best.pt once the run ends, unless --no-mirror-best) under a
second root, plus a
location.txt naming the node and directory that hold the full run (with per-epoch checkpoints).
This is for node-local --runs such as /scratch: the mirror in home is visible from every node.

A run counts as done when results.json exists under --runs or --mirror; done runs are skipped,
so a sweep cut short by the session limit resumes where it stopped. An unfinished run directory
(and its mirror) is renamed <name>.partial-<time> and that run starts over (checkpoints hold no
optimiser state), unless a mid-run resume state exists (common/resume.py; 2026-11-16, written by PC
workers): in the unfinished directory, in <runs>/.resume/<run id> or in <mirror>/.resume/<run id> (on Ada,
~/SAL_Project/runs/.resume, where PC workers upload). The newest goes into the new run directory and the run
goes on from it; a copy in the mirror's .resume stays until the run has finished (an Ada session can end
before it does), and is marked .failed if the resumed run fails, so the next attempt starts from W0. The sweep refuses to start while an unfinished run was written to in the last
30 min, which usually means another sweep is still running it (--force overrides).

Seeds: every run gets --seed (default 0), passed explicitly; it sets every initialisation and
random stream, W0 included (common/cli.py), so all tasks of one seed share W0 and another seed
changes everything. The data-worker count is fixed (3) rather than derived from the CPUs, because
training crops are drawn per worker. GPU kernels are not bitwise deterministic, so reruns of
a seed agree closely but not exactly. Replicates use other --seed values (run names end _s<seed>).

--deadline (the session's end, unix time) stops the sweep from starting runs that would not finish
in time, judged by the longest finished run of the same kind (SSL or not) from this task; those
runs are left for the next session and the sweep exits with code 3.

Each GPU runs --lanes runs at once. Two fit a 12 GB card: SSL+VICReg, the heaviest condition,
peaks at ~4.5 GB on phoneme batches (24k frames), and the other tasks' batches are no larger
(<= 19.2k frames). The queue starts the heaviest runs first (SSL, high rank) so cheap ones fill
the tail. Imports nothing heavy: --dry-run and --report work on the login node.
"""
import argparse
import json
import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

try:  # leases shared with other executors (a PC worker): tasks/leases.py; stdlib only
    from tasks import leases
except ImportError:  # run from a copy without it
    leases = None
try:  # mid-run resume states (common/resume.py); stdlib only
    from common import resume as rs
except ImportError:
    rs = None

ROOT = Path(__file__).resolve().parents[1]
RANKS = (8, 16, 32, 64, 128, 256)
EXIT_DEFERRED = 3  # some runs were left for the next session because of --deadline
FULL_FRAMES = 24000  # --mode full batch for segment tasks, as LoRA (common/cli.py would use 16k, sized for d512_L16)
CONDITIONS = {  # name -> (train.py flags, run-name suffix as built in common/cli.py)
    "base": ([], ""),
    "vicreg": (["--anticollapse", "vicreg"], "_vicreg"),
    "ssl": (["--ssl", "masked_recon"], "_mrec"),
    "ssl+vicreg": (["--ssl", "masked_recon", "--anticollapse", "vicreg"], "_vicreg_mrec"),
}
ACTIVE_SECONDS = 1800  # an unfinished run written to this recently is taken to be still running
MIRROR_EVERY = 300     # seconds between refreshes of a running run's mirrored logs
MIRROR_FILES = ("config.json", "log.jsonl", "epochs.jsonl", "results.json", "console.log", "resumed.json")
TASKS = {  # name -> (module, extra train.py flags, run group)
    "phoneme": ("tasks.phoneme.train", [], "phoneme"),
    **{f"place_manner:{t}": ("tasks.place_manner.train", ["--target", t], f"place_manner_{t}")
       for t in ("manner", "place", "voicing")},
    "intonation": ("tasks.intonation.train", [], "intonation"),  # log-mel only: the no-pitch control
    "intonation:pitch": ("tasks.intonation.train", ["--use-pitch"], "intonation"),  # the final intonation runs
    "emotion": ("tasks.emotion.train", [], "emotion"),  # log-mel only: the no-pitch control
    "emotion:pitch": ("tasks.emotion.train", ["--use-pitch"], "emotion"),  # the final emotion runs
    "speaker_id": ("tasks.speaker_id.train", [], "speaker_id"),
    # one-to-one protocols of the data-matched baselines and keyword spotting (2026-11-03)
    "phoneme_ctc": ("tasks.phoneme_ctc.train", [], "phoneme_ctc"),
    "speaker_cpc": ("tasks.speaker_cpc.train", [], "speaker_cpc"),
    "emotion_random": ("tasks.emotion_random.train", [], "emotion_random"),            # baseline architectures
    "emotion_random:pitch": ("tasks.emotion_random.train", ["--use-pitch"], "emotion_random"),  # our Conformer
    "kws": ("tasks.kws.train", [], "kws"),
    "phone_cpc": ("tasks.phone_cpc.train", [], "phone_cpc"),  # CPC's frame-level phone classification (2026-11-04)
    # 2026-12-01, the user ("Run ... 2, 1, 3, 8"): follow-ups that remove the parameter-matched comparison's protocol
    # asymmetries, and extra seeds for its ties. Each writes to its own run group, so the pre-registered tables
    # (runs/<task>) stay as run; run names keep the usual form.
    "emotion_random:nopitch": ("tasks.emotion_random.train", [], "emotion_random_nopitch"),  # Conformer, no pitch
    "phoneme_ctc:bm": ("tasks.phoneme_ctc.train", [], "phoneme_ctc_bm"),  # full rank at the baselines' batch
    "kws:bm": ("tasks.kws.train", [], "kws_bm"),                          # full rank at the baselines' batch
    "speaker_cpc:linear": ("tasks.speaker_cpc.train", ["--linear-head"], "speaker_cpc_linhead"),  # baselines' head
    "kws:extra": ("tasks.kws.train", [], "kws_extra"),                    # seeds 3-4 of the tied cells
    "speaker_cpc:extra": ("tasks.speaker_cpc.train", [], "speaker_cpc_extra"),
}
# run groups whose full-rank Conformer keeps the task's own batch (TERA / ViT / everyone's), not FULL_FRAMES
BATCH_MATCHED = {"phoneme_ctc_bm", "kws_bm"}
ARCH_DIR = {"hubert": "hubert_base", "cpc": "cpc", "vit": "vit_base", "hubert_cnn": "hubert_base_cnnlora",
            "hubert_mel": "hubert_base_mel", "conformer_hubertfe": "d1024_L4_hubertfe",
            "conformer_hubertfe_conv": "d1024_L4_hubertfe_convlora", "conformer_mel20": "d1024_L4_mel20",
            "conformer_cpcfe": "d1024_L4_cpcfe", "conformer_cpcfe_conv": "d1024_L4_cpcfe_convlora",
            "conformer_vitfe": "d1024_L4_vitfe", "fbank": "fbank_linear",
            "tera": "tera_large", "tera_s2": "tera_large_s2", "vit_s2": "vit_base_s2"}  # as common/cli.py encoder_dir


def lr_tag(lr):
    m, e = f"{lr:.0e}".split("e")
    return f"{m}e{int(e)}"  # 0.0003 -> 3e-4


def plan(args):
    module, extra, group = TASKS[args.task]
    frontend = getattr(args, "frontend", "fbank")
    mode = getattr(args, "mode", "lora")
    arch = getattr(args, "arch", "conformer")
    encoder_dir = (ARCH_DIR[arch] if arch != "conformer"  # as common/cli.py
                   else args.encoder if frontend == "fbank" else f"{args.encoder}_{frontend}")
    rel = Path("_smoke" if args.smoke else "") / group / encoder_dir
    conditions = [c for c in args.conditions if c == "base"] if mode == "head" else args.conditions
    jobs = []
    for cond in conditions:
        flags, suffix = CONDITIONS[cond]
        for rank in args.ranks if mode == "lora" else [None]:
            for lr in getattr(args, "lr", None) or [None]:  # None: the task's own learning rate
                name = ((f"lora_r{rank}" if rank else mode)  # as common/cli.py
                        + f"_s{args.seed}{'_pitch' if '--use-pitch' in extra else ''}{suffix}"
                        + (f"_lr{lr_tag(lr)}" if lr else ""))
                out = Path(args.runs) / rel / name
                cmd = [sys.executable, "-m", module, *extra, "--mode", mode, *(["--rank", str(rank)] if rank else []),
                       "--encoder", args.encoder, "--frontend", frontend, "--seed", str(args.seed), *flags,
                       "--out", str(out)] + (["--lr", repr(lr)] if lr else [])
                if arch != "conformer":
                    cmd += ["--arch", arch]
                if mode == "full" and arch == "conformer" and group not in BATCH_MATCHED:  # the LoRA runs' batch (segment
                    # tasks): the heaviest d1024_L4 LoRA
                    cmd += ["--max-frames", str(FULL_FRAMES)]  # run peaked at 4.8 GB, + ~1.6 GB of weights/Adam
                if args.smoke:
                    cmd += ["--smoke", "--device", "cpu"]
                jobs.append({"cond": cond, "rank": rank, "mode": mode, "out": out, "cmd": cmd,
                             "mirror": Path(args.mirror) / rel / name if args.mirror else None})
    jobs.sort(key=lambda j: ("ssl" not in j["cond"], -(j["rank"] or 0)))  # heaviest first
    return jobs


def copies(job):
    return [d for d in (job["out"], job["mirror"]) if d is not None]


def results_file(job):
    return next((d / "results.json" for d in copies(job) if (d / "results.json").exists()), None)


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


MIRROR_BEST = True  # --no-mirror-best: checkpoints stay on --runs only (node-local scratch)


def mirror(job, final=False):
    if job["mirror"] is None:
        return
    job["mirror"].mkdir(parents=True, exist_ok=True)
    for name in MIRROR_FILES + (("best.pt",) if final and MIRROR_BEST else ()):
        if (job["out"] / name).exists():
            shutil.copy2(job["out"] / name, job["mirror"] / name)
    (job["mirror"] / "location.txt").write_text(f"{socket.gethostname()}:{job['out']}\n")


def kind(job):
    return f"{job['mode']}:{'ssl' if 'ssl' in job['cond'] else 'base'}"  # run time differs by mode


def run_seconds(job):
    """Wall time of a finished run (its log's last `sec`), or None."""
    res = results_file(job)
    log_file = res.parent / "log.jsonl" if res else None
    if log_file is None or not log_file.exists() or not log_file.read_text().strip():
        return None
    return json.loads(log_file.read_text().strip().splitlines()[-1])["sec"]


def lane(device, todo, workers, state):
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    if device != "cpu":
        env["CUDA_VISIBLE_DEVICES"] = device
    while True:
        try:
            job = todo.get_nowait()
        except queue.Empty:
            return
        rid = str(job["out"].relative_to(state["runs"]))
        # a mid-run resume state of this run (common/resume.py): its own unfinished directory, or one fetched or
        # uploaded for it; then only the rest of the run has to fit before the deadline
        found = rs.latest(job["out"], *(r / rid for r in state["resume_roots"])) if rs else None
        left = 1.0
        if found is not None:
            m = rs.meta(found)
            left = max(0.15, 1 - m.get("step", 0) / max(1, m.get("max_steps", 1)))
        # --deadline (end of the GPU session): do not start a run if finished runs of its kind, or
        # failing that SSL runs (the slower kind), took longer than the time left.
        took = state["took"].get(kind(job)) or state["took"].get(f"{job['mode']}:ssl")
        took = took and took * left
        if state["deadline"] and took and time.time() + took > state["deadline"]:
            state["deferred"].append(job["out"].name)
            log(f"defer {job['out'].name}: ~{took / 60:.0f} min needed, "
                f"{max(0, state['deadline'] - time.time()) / 60:.0f} min left before the deadline")
            continue
        # 2026-11-16 (a PC's GPU joins or leaves the work): lease the run first; one leased by another executor,
        # or finished meanwhile by one, is theirs. The lease is renewed with every mirror refresh.
        root = state["leases"]
        if root is not None and results_file(job) is None and not leases.acquire(root, rid):
            log(f"skip  {job['out'].name}: leased by {leases.holder(root, rid)}")
            continue
        if results_file(job) is not None:
            log(f"skip  {job['out'].name}: finished meanwhile by another executor")
            if root is not None:
                leases.release(root, rid)
            drop_states(state, rid)
            continue
        out, t0 = job["out"], time.time()
        stamp, asides = time.strftime("%m%d%H%M%S"), []
        for d in copies(job):
            if d.exists():
                aside, k = d.with_name(f"{d.name}.partial-{stamp}"), 1
                while aside.exists():
                    aside, k = d.with_name(f"{d.name}.partial-{stamp}-{k}"), k + 1
                d.rename(aside)
                asides.append(aside)
                log(f"moved unfinished {d} -> {aside.name}")
                if found is not None and found[1].parent == d:  # the state was in it
                    found = (found[0], aside / found[1].name, aside / found[2].name)
        out.mkdir(parents=True)
        sources = []  # the copies of the state this run starts from
        if found is not None:
            keep = state["mirror_resume"] is not None and found[1].parent == state["mirror_resume"] / rid
            m = rs.meta(found)
            try:
                sources = [rs.place(found, out, move=not keep)] + ([found] if keep else [])
                log(f"resume {out.name} at epoch {found[0]} (step {m.get('step')}), saved on {m.get('host')} "
                    f"({m.get('gpu')}) {m.get('time')}")
            except OSError as e:
                log(f"could not take the resume state of {out.name} ({e}): starting from W0")
        for d in asides:  # resume states left in the unfinished copy (older, failed): up to ~1.5 GB each
            for f in list(d.glob("resume-e*")) + list(d.glob(".resume-e*")):
                f.unlink(missing_ok=True)
        log(f"start {out.name} on {'GPU ' + device if device != 'cpu' else 'CPU'}")
        with open(out / "console.log", "w") as console:
            proc = subprocess.Popen([*job["cmd"], "--num-workers", str(workers)], cwd=ROOT, env=env,
                                    stdout=console, stderr=subprocess.STDOUT)
            while proc.poll() is None:
                try:
                    proc.wait(timeout=MIRROR_EVERY)
                except subprocess.TimeoutExpired:
                    mirror(job)
                    if root is not None and not leases.renew(root, rid):
                        log(f"lease on {out.name} lost (expired, or taken over): keep going")
        rc = proc.returncode
        mirror(job, final=True)
        if results_file(job) is not None:
            drop_states(state, rid, out)
        elif rc and sources and "resumed at epoch" not in (out / "console.log").read_text(errors="replace"):
            # the state itself could not be loaded: none of its copies again (a run that failed later keeps it)
            for d in [out] + [r / rid for r in state["resume_roots"]]:
                for e, pt, js in rs.states(d):
                    if e == sources[0][0]:
                        js.rename(js.with_name(js.name + ".failed"))
            log(f"{out.name} failed while loading its resume state (epoch {sources[0][0]}): marked .failed")
        if root is not None:
            leases.release(root, rid)
        if rc:
            state["failed"].append(out.name)
        else:
            state["took"][kind(job)] = max(state["took"].get(kind(job), 0), time.time() - t0)
        log(f"end   {out.name} exit {rc} ({(time.time() - t0) / 60:.0f} min)")


def drop_states(state, rid, out=None):
    """A finished run's resume states (its own, fetched or uploaded copies) are of no more use."""
    if rs is None:
        return
    for r in state["resume_roots"]:
        rs.remove(r / rid)
    for _, pt, js in rs.states(out) if out is not None else []:
        js.unlink(missing_ok=True)
        pt.unlink(missing_ok=True)


def report(args):
    tests = None
    print(f"{args.task}: test macro-F1 (rows: condition, columns: rank)")
    jobs = plan(args)
    for cond in sorted({j["cond"] for j in jobs}, key=list(CONDITIONS).index):
        cells = []
        for rank in args.ranks if args.mode == "lora" else [None]:
            res = results_file(next(j for j in jobs if j["cond"] == cond and j["rank"] == rank))
            if res is None:
                cells.append("-")
                continue
            r = json.loads(res.read_text())
            tests = tests or [k for k in r if isinstance(r[k], dict)]
            cells.append(" / ".join(f"{r[k]['macro_f1']:.4f}" for k in tests))
        print(f"  {cond:11s} " + "  ".join(f"{f'r{rank}' if rank else args.mode}: {c}"
                                            for rank, c in zip(args.ranks if args.mode == "lora" else [None], cells)))
    if tests and len(tests) > 1:
        print(f"  (cells: {' / '.join(tests)})")


def main():
    p = argparse.ArgumentParser(description="LoRA rank sweep over the four loss conditions for one task.")
    p.add_argument("task", choices=list(TASKS))
    p.add_argument("--mode", choices=["lora", "full", "head"], default="lora",
                   help="lora: the rank sweep; full: full-rank baseline (one run per GPU); head: decoder-only baseline")
    p.add_argument("--ranks", type=lambda s: [int(x) for x in s.split(",")], default=list(RANKS))
    p.add_argument("--conditions", type=lambda s: s.split(","), default=list(CONDITIONS),
                   help=f"comma-separated subset of {','.join(CONDITIONS)}")
    p.add_argument("--encoder", default="d1024_L4")
    p.add_argument("--arch", choices=["conformer", *ARCH_DIR], default="conformer",
                   help="a baseline architecture (encoder/arch.py) instead of the Conformer")
    p.add_argument("--frontend", choices=["fbank", "patch"], default="fbank",
                   help="encoder front end: filterbank frames + conv subsampling, or AST-style patches")
    p.add_argument("--seed", type=int, default=0, help="the run seed, W0 included (replicates: 1, 2, ...)")
    p.add_argument("--lr", type=lambda s: [float(x) for x in s.split(",")], default=None,
                   help="learning rates to sweep too, e.g. 1e-3,3e-4,1e-4 (default: the task's own); "
                        "runs are then named ..._lr<lr>")
    p.add_argument("--runs", default=str(ROOT / "runs"), help="root the runs are written to")
    p.add_argument("--mirror", default=None, help="second root holding a copy of each run's small files")
    p.add_argument("--no-mirror-best", action="store_true",
                   help="do not copy best.pt to --mirror: every checkpoint stays under --runs")
    p.add_argument("--lanes", type=int, default=None, help="runs at once per GPU (default 2; 1 for --mode full)")
    p.add_argument("--num-workers", type=int, default=3,
                   help="data workers per run; fixed because training crops are drawn per worker")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true", help="restart unfinished runs even if written to recently")
    p.add_argument("--deadline", type=float, default=None,
                   help=f"unix time (end of the GPU session): runs that would not finish by then are not "
                        f"started; exit code {EXIT_DEFERRED} if any were left")
    p.add_argument("--report", action="store_true")
    p.add_argument("--smoke", action="store_true", help="tiny encoder, 3 steps per run, on CPU, under <runs>/_smoke")
    args = p.parse_args()
    assert set(args.conditions) <= set(CONDITIONS), args.conditions
    global MIRROR_BEST
    MIRROR_BEST = not args.no_mirror_best
    if args.report:
        return report(args)

    jobs = plan(args)
    todo = [j for j in jobs if results_file(j) is None]
    devices = ["cpu"] if args.smoke else gpus()
    if not devices and not args.dry_run:
        sys.exit("no GPU visible: run inside a GPU allocation (or use --smoke)")
    per_gpu = args.lanes or (1 if args.mode == "full" else 2)  # a full-rank run needs about twice the memory
    lanes = [d for d in devices for _ in range(1 if args.smoke else per_gpu)]
    workers = args.num_workers
    log(f"{args.task} (seed {args.seed}, {args.frontend} front end): {len(jobs)} runs, "
        f"{len(jobs) - len(todo)} done, {len(todo)} to run on "
        f"{len(lanes)} lanes ({', '.join(devices) or 'no GPU'}), {workers} data workers each; "
        f"runs in {args.runs}" + (f", mirrored to {args.mirror}" if args.mirror else ""))
    active = []
    for j in todo:
        files = [f for d in copies(j) if d.exists() for f in d.iterdir()]
        idle = time.time() - max(f.stat().st_mtime for f in files) if files else None
        if idle is not None and idle < ACTIVE_SECONDS:
            active.append(j["out"].name)
        print(f"   {j['out'].relative_to(args.runs)}" + ("" if idle is None else
              f"  (unfinished, last written {idle / 60:.0f} min ago: will restart)"), flush=True)
    if args.dry_run or not todo:
        return
    if active and not args.force:  # most likely another sweep is still running them
        sys.exit(f"refusing: {', '.join(active)} written in the last {ACTIVE_SECONDS // 60} min (--force to restart)")

    q, failed = queue.Queue(), []
    for j in todo:
        q.put(j)
    took = {}  # longest wall time of a finished run, by kind; seeded from this task's earlier runs
    for seed in dict.fromkeys([args.seed, 0]):  # a new seed starts from seed 0's run times
        full = argparse.Namespace(**{**vars(args), "conditions": list(CONDITIONS), "ranks": list(RANKS), "seed": seed})
        for j in plan(full):  # every condition and rank of this task, whatever --conditions/--ranks select
            sec = run_seconds(j)
            if sec and (seed == args.seed or kind(j) not in took):
                took[kind(j)] = max(took.get(kind(j), 0), sec + 120)  # + test evaluation and start-up
    state = {"failed": failed, "deferred": [], "took": took, "deadline": args.deadline, "runs": Path(args.runs),
             "leases": Path(args.mirror) / ".leases" if args.mirror and leases is not None and leases.ENABLED else None,
             "mirror_resume": Path(args.mirror) / ".resume" if args.mirror else None}
    state["resume_roots"] = [Path(args.runs) / ".resume"] + ([state["mirror_resume"]] if args.mirror else [])
    threads = [threading.Thread(target=lane, args=(d, q, workers, state)) for d in lanes]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    deferred = state["deferred"]
    log(f"{args.task}: sweep finished, {len(failed)} failed" + (f": {', '.join(failed)}" if failed else "")
        + (f", {len(deferred)} deferred to the next session" if deferred else ""))
    sys.exit(1 if failed else EXIT_DEFERRED if deferred else 0)


if __name__ == "__main__":
    main()
