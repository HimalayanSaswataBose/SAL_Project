"""Upload every run's weights to the private HF dataset repo, on branch phase_2 (the user, 2026-12-03).

    huggingface-cli login                       # the user, in their own terminal (write token)
    python portable/hf_upload_weights.py SaswataBose/SAL_Project --plan          # login node: writes the node list
    python portable/hf_upload_weights.py SaswataBose/SAL_Project --part share6   # login node
    python ~/SAL_Project/hf_weights/hf_upload_weights.py SaswataBose/SAL_Project --part node   # on each gnode

Branch layout (main keeps code, data and results; the weights live only on phase_2):
    checkpoints/<task>/<encoder>/<run>/best.pt   the run's best epoch: state["trainable"] holds the trained tensors
                                                 (adapters, head; every encoder weight for full rank); the frozen
                                                 random W0 is rebuilt from config.json (analysis/protocol_models.py)
    checkpoints/<task>/<encoder>/<run>/          config.json, results.json, log.jsonl, epochs.jsonl, console.log
    checkpoints/old_pilots/...                   discarded pilots (not reported)
Sources:
    share6  the run tars on /share6 (runs/**/<run>.tar, ARCHIVE_INDEX.tsv), extracted one batch at a time into a
            staging dir that is deleted after each commit; loose best.pt on /share6 (Study A seed-0 full rank,
            whose tars hold only logs; old pilots)
    node    runs whose files exist only on a node's /scratch (home runs/<run>/location.txt), sent in place; the
            list is written by --plan to ~/SAL_Project/hf_weights/node_runs.tsv, since nodes cannot read /share6
Runs whose best.pt is already on the branch are skipped, so a re-run resumes. Epoch checkpoints are not sent.

Scope (the user, 2026-12-03): "without study A + pilots" -- the free account's 100 GB private limit cannot hold every
run's weights next to the 31 GiB already on main. SKIP lists the run groups left out; --all sends them too.
Set HF_XET_CACHE to scratch (home is nearly full) and HF_STAGE to a scratch dir for the tar staging.
"""
import argparse
import os
import shutil
import socket
import sys
import tarfile
import tempfile
import time
from pathlib import Path

BRANCH = "main"            # revision to commit to (--branch)
REPO_TYPE = "model"        # --repo-type
# 2026-12-03: the private dataset repo's phase_2 branch hit HF's private storage limit (the account's private repos
# already exceed it); the user chose a public weights-only model repo, SaswataBose/SAL_Project-weights (--public).
SHARE6_RUNS = Path("/share6/saswata.bose/SAL_Project/runs")
HOME_RUNS = Path.home() / "SAL_Project/runs"
NODE_LIST = Path.home() / "SAL_Project/hf_weights/node_runs.tsv"
SMALL = ("config.json", "results.json", "log.jsonl", "epochs.jsonl", "console.log")
# the paper's Study B and follow-ups first, then Study A, then the pilots (if a storage limit stops the upload,
# what the paper reports is already there)
PRIORITY = ["phoneme_ctc", "phoneme_ctc_bm", "speaker_cpc", "speaker_cpc_linhead", "speaker_cpc_extra",
            "emotion_random", "emotion_random_nopitch", "kws", "kws_bm", "kws_extra", "ssl",
            "phoneme", "speaker_id", "emotion", "intonation", "phone_cpc", "pilot", "pilot_frontends", "old_pilots"]


# Study A and Phase-1 tasks, and the pilots: not uploaded (see Scope above)
SKIP = {"phoneme", "speaker_id", "emotion", "intonation", "phone_cpc", "old_pilots", "pilot", "pilot_frontends"}
SEND_ALL = False


def skipped(run):
    return not SEND_ALL and run.split("/")[0] in SKIP


def prio(run):
    top = run.split("/")[0]
    return (PRIORITY.index(top) if top in PRIORITY else len(PRIORITY) - 1, run)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def archived_runs():
    rows = (SHARE6_RUNS / "ARCHIVE_INDEX.tsv").read_text().splitlines()[1:]
    return {r.split("\t")[0] for r in rows if r.strip()}


def plan():
    """Node-only runs (location.txt, not archived) -> NODE_LIST."""
    arch = archived_runs()
    out = []
    for loc in sorted(HOME_RUNS.rglob("location.txt")):
        run = loc.parent.relative_to(HOME_RUNS).as_posix()
        if run in arch:
            continue
        node, path = loc.read_text().strip().split(":", 1)
        out.append(f"{node}\t{run}\t{path}")
    NODE_LIST.parent.mkdir(parents=True, exist_ok=True)
    NODE_LIST.write_text("\n".join(out) + "\n")
    nodes = {}
    for r in out:
        nodes[r.split("\t")[0]] = nodes.get(r.split("\t")[0], 0) + 1
    log(f"{len(out)} node-only runs -> {NODE_LIST}: {nodes}")


def remote_done(api, repo):
    files = api.list_repo_files(repo, repo_type=REPO_TYPE, revision=BRANCH)
    return {f[len("checkpoints/"):-len("/best.pt")] for f in files if f.startswith("checkpoints/") and
            f.endswith("/best.pt")}


def commit(api, repo, ops, msg):
    from huggingface_hub import CommitOperationAdd
    adds = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=str(s)) for p, s in ops]
    for attempt in range(1, 6):
        try:
            api.create_commit(repo, operations=adds, commit_message=msg, repo_type=REPO_TYPE, revision=BRANCH)
            return
        except Exception as e:  # concurrent commits from the nodes, transient network errors
            log(f"commit failed (attempt {attempt}): {type(e).__name__}: {str(e)[:300]}")
            if "storage" in str(e).lower() and "limit" in str(e).lower():
                sys.exit("storage limit reached: stopping")
            time.sleep(60 * attempt)
    sys.exit(f"giving up on: {msg}")


def batches(items, max_bytes, max_files=400):
    """items: (run, [(repo_name, size, source)]) -> lists of items under the byte and file caps."""
    cur, nb, nf = [], 0, 0
    for run, files in items:
        b, f = sum(x[1] for x in files), len(files)
        if cur and (nb + b > max_bytes or nf + f > max_files):
            yield cur
            cur, nb, nf = [], 0, 0
        cur.append((run, files))
        nb, nf = nb + b, nf + f
    if cur:
        yield cur


def share6_items(done):
    """Tars (with the loose best.pt of runs whose tar holds only logs), then the old pilots."""
    items = []
    for tar in sorted(SHARE6_RUNS.rglob("*.tar")):
        rel = tar.relative_to(SHARE6_RUNS)
        if rel.parts[0] in ("old_pilots",) or tar.name.startswith("HOME_"):
            continue
        run = rel.with_suffix("").as_posix()
        if run in done or skipped(run):
            continue
        with tarfile.open(tar) as t:
            members = [m for m in t.getmembers() if m.isfile()]
        files = [(Path(m.name).name, m.size, ("tar", tar, m.name)) for m in members]
        loose = SHARE6_RUNS / run / "best.pt"
        if not any(f[0] == "best.pt" for f in files):
            if not loose.is_file():
                log(f"no best.pt for {run}: skipped")
                continue
            files.append(("best.pt", loose.stat().st_size, ("file", loose)))
        items.append((run, files))
    for pt in sorted((SHARE6_RUNS / "old_pilots").rglob("best.pt")):
        run = pt.parent.relative_to(SHARE6_RUNS).as_posix()
        if run in done or skipped(run):
            continue
        files = [(q.name, q.stat().st_size, ("file", q)) for q in pt.parent.iterdir()
                 if q.is_file() and (q.name == "best.pt" or q.name in SMALL)]
        items.append((run, files))
    return sorted(items, key=lambda it: prio(it[0]))


def node_items(done):
    host = socket.gethostname().split(".")[0]
    items, missing = [], []
    for line in NODE_LIST.read_text().splitlines():
        node, run, path = line.split("\t")
        if node != host or run in done or skipped(run):
            continue
        d = Path(path)
        if not (d / "best.pt").is_file():
            missing.append(run)
            continue
        files = [(q.name, q.stat().st_size, ("file", q)) for q in d.iterdir()
                 if q.is_file() and (q.name == "best.pt" or q.name in SMALL)]
        items.append((run, files))
    if missing:
        log(f"{len(missing)} runs listed for {host} have no best.pt on scratch: {missing[:10]}")
    return sorted(items, key=lambda it: prio(it[0]))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("repo_id")
    p.add_argument("--plan", action="store_true", help="write the node-only run list and stop")
    p.add_argument("--part", choices=["share6", "node"])
    p.add_argument("--batch-gib", type=float, default=2.0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--all", action="store_true", help="also send the SKIP groups (Study A, pilots)")
    p.add_argument("--repo-type", default="model", choices=["model", "dataset"])
    p.add_argument("--branch", default="main")
    p.add_argument("--public", action="store_true", help="create the repo public if it does not exist")
    a = p.parse_args()
    global SEND_ALL, BRANCH, REPO_TYPE
    SEND_ALL, BRANCH, REPO_TYPE = a.all, a.branch, a.repo_type
    if a.plan:
        return plan()
    from huggingface_hub import HfApi
    api = HfApi()
    if not a.dry_run:
        info = api.whoami()
        log(f"logged in as {info['name']}; pro={info.get('isPro')}; host {socket.gethostname()}")
        api.create_repo(a.repo_id, repo_type=REPO_TYPE, private=not a.public, exist_ok=True)
        if BRANCH != "main":
            api.create_branch(a.repo_id, branch=BRANCH, repo_type=REPO_TYPE, exist_ok=True)
    done = remote_done(api, a.repo_id) if not a.dry_run else set()
    items = share6_items(done) if a.part == "share6" else node_items(done)
    total = sum(f[1] for _, fs in items for f in fs)
    log(f"{a.part}: {len(items)} runs, {total / 2**30:.2f} GiB to send ({len(done)} runs already on {BRANCH})")
    if a.dry_run:
        return
    stage_root = Path(os.environ.get("HF_STAGE", tempfile.gettempdir()))
    sent = 0
    for i, batch in enumerate(batches(items, int(a.batch_gib * 2**30)), 1):
        stage = Path(tempfile.mkdtemp(prefix="hfw_", dir=stage_root))
        try:
            ops = []
            for run, files in batch:
                for name, size, src in files:
                    if src[0] == "tar":
                        dest = stage / run / name
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with tarfile.open(src[1]) as t, t.extractfile(src[2]) as fi, open(dest, "wb") as fo:
                            shutil.copyfileobj(fi, fo, 2**22)
                        ops.append((f"checkpoints/{run}/{name}", dest))
                    else:
                        ops.append((f"checkpoints/{run}/{name}", src[1]))
            nb = sum(f[1] for _, fs in batch for f in fs)
            commit(api, a.repo_id, ops, f"weights ({a.part}, {socket.gethostname().split('.')[0]}): "
                                        f"{len(batch)} runs, {nb / 2**30:.2f} GiB")
            sent += nb
            log(f"batch {i}: {len(batch)} runs, {nb / 2**30:.2f} GiB; {sent / 2**30:.2f}/{total / 2**30:.2f} GiB")
        finally:
            shutil.rmtree(stage, ignore_errors=True)
    log("done")


if __name__ == "__main__":
    main()
