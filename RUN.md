# Run instructions

How to set up and run this project on any machine with an NVIDIA GPU. For what the project is and how its pieces work, see [README.md](README.md). For the results, see [PROJECT_REPORT.md](PROJECT_REPORT.md).

Every command runs from the project root, with the project's Python on `PATH`: `source .venv/bin/activate`, or `~/.venvs/sal/bin/python` on the Ada cluster.

## 1. Get the project

| Route | What you get | Use it when |
|---|---|---|
| **A. Code from GitHub** | code only | you will rebuild the data yourself (section 3, CPU-only, a few hours) |
| **B. Full copy from Hugging Face** | code, data (31 GiB), run results, Claude session | you want to train right away, or need the exact data |
| **C. B plus the Claude Code session** | B, plus the conversation and memory | you want to continue the work with Claude where it stopped |

**A. Code only** (private repo: you need read access, or a deploy key)
```bash
git clone git@github.com:HimalayanSaswataBose/SAL_Project.git && cd SAL_Project
```

**B. Everything** (private dataset repo `SaswataBose/SAL_Project`; needs a Hugging Face read token for an account with access)
```bash
pip install --user "huggingface_hub>=0.32"
huggingface-cli login                                   # paste the token here, never into a chat or a script
huggingface-cli download SaswataBose/SAL_Project portable/hf_download.sh --repo-type dataset --local-dir .
bash portable/hf_download.sh SaswataBose/SAL_Project ~/work    # -> ~/work/SAL_Project with data, runs, .venv
```
`hf_download.sh` downloads ~31 GiB into `~/work/_hf`. It then clones the git bundle stored there into `~/work/SAL_Project`, copies `data/`, `runs/` and `portable/session/` into that clone, builds `.venv`, and restores the Claude session. Delete `~/work/_hf` afterwards. The repo's bundle holds the code as of the last upload. Run `git pull git@github.com:HimalayanSaswataBose/SAL_Project.git main` inside the clone to get anything newer. On a machine with git-lfs, `git clone https://huggingface.co/datasets/SaswataBose/SAL_Project` also fetches the whole copy.

**C. The Claude Code session.** After B, `hf_download.sh` has already run `portable/restore_session.sh`. Then:
```bash
cd ~/work/SAL_Project && claude --resume 4d62b6d8-47b3-432f-82f7-2762f1ba376b
```
`claude --resume` with no id lists all 9 sessions of the project. The transcripts and the memory refer to the Ada cluster's paths and Slurm setup, so tell Claude the new layout first. See [portable/README.md](portable/README.md).

## 2. Environment

The project was developed with Python 3.11, torch 2.6.0 with CUDA 12.4, and a 12 GB RTX 3080 Ti. `hf_download.sh` builds this environment itself. By hand:
```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt scikit-learn==1.7.2 editdistance==0.8.1 matplotlib==3.10.0 "huggingface_hub>=0.32"
python -c "import torch; print(torch.cuda.is_available())"
```
`portable/requirements-lock.txt` is the full `pip freeze` of the original environment (181 packages), for exact reproduction. Another CUDA 12 build of torch 2.6 works too. GPU kernels are not bitwise deterministic, so a rerun of a seed agrees closely with the original, but not exactly.

## 3. Data (CPU only; skip after route B)

| Step | Command | Output | Time / size |
|---|---|---|---|
| 1. Download, checksum-verified | `python -m precompute.download` (`--verify` re-hashes) | `data/raw/` (archives, never extracted) | 9.7 GiB |
| 2. Log-mel + pitch | `python -m precompute.features --workers 8 librispeech:dev-clean librispeech:test-clean librispeech:train-clean-100 cremad speech_commands` | `data/features/<corpus>/<split>/{fbank,pitch}.npy, index.parquet, stats.json` | hours on 1 core; resumable |
| 3. Waveforms (for HuBERT / CPC inputs) | `python -m precompute.waveforms librispeech:train-clean-100 librispeech:dev-clean librispeech:test-clean` | `wave.npy` (int16) + `wave_offsets.npy` | 12 GiB |
| 4. Labels and splits | `python -m precompute.labels` (or name builders: `phoneme_ctc speaker_cpc emotion_random kws ...`) | `data/tasks/<task>/{train,dev,test}.npz` | minutes |
| 5. k-means targets (SSL only) | `python -m precompute.kmeans_targets` | `km100_mfcc.npy` under train-clean-100 | ~1 min |
| 6. Leakage audit | `python -m precompute.audit` | `data/reports/splits_audit.json` | minutes |

Sources:
- LibriSpeech, from the IPAPack++ shards and the MFA alignments on the Hugging Face Hub;
- CREMA-D (plus the official repo snapshot for checksums);
- Speech Commands v0.02 (download.tensorflow.org);
- the CPC train/test split lists (Google Drive).

`download.py` lists every URL and checksum, and `data/raw/MANIFEST.json` records what was fetched. The data needs ~31 GiB of disk in total.

## 4. Smoke test (no data needed beyond `data/tasks`; CPU or GPU)
```bash
python -m tasks.phoneme.train --smoke --device cpu           # 2-layer encoder, 3 steps
python -m tasks.sweep phoneme_ctc --smoke                     # every run of a sweep, tiny, under runs/_smoke
python -m tasks.ssl_hubert.train --arch conformer_mel20 --smoke --out /tmp/ssl_smoke
```

## 5. Experiments

Everything goes through `tasks/sweep.py`, which runs a queue of `tasks/<task>/train.py` runs on the GPUs it can see:
- **Scheduling:** two runs per GPU by default; one with `--mode full` or `--lanes 1`. Heaviest runs start first.
- **Resuming:** a run with `results.json` is skipped, so relaunching resumes a sweep. An unfinished run restarts from scratch.
- **Session ends:** `--deadline <unix time>` leaves runs that would not finish in time for later, and the sweep exits with code 3.
- **Planning and results:** `--dry-run` shows the plan and what is done; `--report` prints the test scores.
- **Output:** runs land in `--runs` (default `runs/`). `--mirror DIR` keeps a copy of each run's small files, used when `--runs` is node-local scratch.
- **Defaults:** each task keeps its own steps, eval cadence and batch size. The seed is 0 unless `--seed` is given.

Conditions (`--conditions`, default all four):
- `base`;
- `vicreg` (VICReg variance/covariance on the encoder blocks);
- `ssl` (masked log-mel reconstruction);
- `ssl+vicreg` (both; called "vm" in the notes).

Ranks default to 8,16,32,64,128,256. `--frontend patch` swaps the convolutional front end for AST-style patches.

### 5.1 Phase 1: rank sweeps on the five original tasks (seed 0; done, results in PROJECT_REPORT.md)
```bash
python -m tasks.sweep phoneme                     # LoRA r8-r256 x 4 conditions; lr 1e-3, patience 5
for t in place_manner:manner place_manner:place place_manner:voicing; do python -m tasks.sweep $t; done
python -m tasks.sweep intonation:pitch --lr 3e-4
python -m tasks.sweep emotion:pitch --lr 3e-4
python -m tasks.sweep speaker_id --lr 3e-4
python -m tasks.sweep <task> --mode full [--lr 3e-4]    # full rank, all conditions, one run per GPU
python -m tasks.sweep <task> --mode head [--lr 3e-4]    # frozen W0, decoder only
# every line again with --frontend patch
```

### 5.2 One-to-one protocols, our Conformer (baselines' own splits and metrics; lr 3e-4)
```bash
for t in phoneme_ctc speaker_cpc emotion_random:pitch; do
  for fe in fbank patch; do
    python -m tasks.sweep $t --frontend $fe --lr 3e-4 --ranks 8,256 --conditions base
    python -m tasks.sweep $t --frontend $fe --lr 3e-4 --mode full --conditions base
    python -m tasks.sweep $t --frontend $fe --lr 3e-4 --mode head
  done
done
```
`phoneme_ctc` runs SUPERB phoneme recognition: CTC on whole utterances, no phone boundaries, PER, 20k steps with patience 20. `speaker_cpc` uses CPC's split and reports accuracy on 1.28 s windows and on whole utterances. `emotion_random` uses a random 70/15/15 CREMA-D split and reports accuracy.

### 5.2b More phoneme-level baselines (2026-11-04)
```bash
python -m tasks.sweep phoneme_ctc --arch fbank --mode head --lr 3e-4     # SUPERB's FBANK: log-mel + deltas, linear CTC, no encoder
python -m tasks.sweep phone_cpc   --arch fbank --mode head --lr 3e-4     # the same input on CPC's phone protocol
for fe in fbank patch; do                                                 # our Conformer on CPC's phone protocol
  python -m tasks.sweep phone_cpc --frontend $fe --lr 3e-4 --ranks 8,256 --conditions base
  python -m tasks.sweep phone_cpc --frontend $fe --lr 3e-4 --mode full --conditions base
  python -m tasks.sweep phone_cpc --frontend $fe --lr 3e-4 --mode head
done
python -m tasks.sweep phone_cpc --arch cpc --lr 3e-4 --conditions base    # CPC; also --mode full, --mode head
```
`phone_cpc` is CPC's phone classification: 41 Kaldi phone classes per 10 ms frame, on CPC's LibriSpeech-100 split, scored by frame accuracy on 1.28 s test windows and whole test utterances. Its published linear probes on frozen features score 27.6% (random encoder), 39.7% (MFCC) and 64.6% (CPC); supervised end to end reaches 74.6%. It needs `python -m precompute.labels phone_cpc`, after `speaker_cpc`, whose split it reuses.

### 5.2c More phoneme architectures from scratch (2026-11-04): MelHuBERT and TERA-large / Mockingjay
```bash
python -m tasks.sweep phoneme_ctc --arch hubert_mel --lr 3e-4 --conditions base   # MelHuBERT-style (90.3M); also --mode full / head
python -m tasks.sweep phoneme_ctc --arch tera --lr 3e-4 --conditions base         # TERA-large / Mockingjay (85.1M); also full / head
python -m tasks.sweep phone_cpc   --arch tera --lr 3e-4 --conditions base         # the same on CPC's phone protocol
```
For reference, the published numbers are frozen pre-trained features with a linear head. MelHuBERT-20ms pre-trained on the same 100 h scores PER 19.2 on SUPERB PR, at about 49 GPU-hours. On the 41-class phone protocol, TERA-base pre-trained on 100 h scores about 70.8% and Mockingjay 67.51%. TERA batches are capped at 16k frames, since it attends over 10 ms frames.

### 5.3 Baseline architectures on their own protocol (head / LoRA r8-r256 / full)
```bash
python -m tasks.sweep phoneme_ctc --arch hubert     --lr 3e-4 --conditions base      # HuBERT Base, LoRA on attention
python -m tasks.sweep phoneme_ctc --arch hubert_cnn --lr 3e-4 --conditions base      # + LoRA on its conv front end
python -m tasks.sweep speaker_cpc --arch cpc        --lr 3e-4 --conditions base
python -m tasks.sweep emotion_random --arch vit     --lr 3e-4 --conditions base
python -m tasks.sweep kws --arch vit                --lr 3e-4 --conditions base
# each also with --mode full and --mode head (hubert_cnn: LoRA only; its full/head runs equal hubert's)
```
HuBERT and CPC read the waveforms from step 3 of section 3. On a 12 GB GPU, HuBERT runs one run per GPU.

### 5.4 Head-to-heads: our 1024-d, 4-layer Conformer on each baseline's input system
```bash
python -m tasks.sweep phoneme_ctc    --arch conformer_hubertfe      --lr 3e-4 --conditions ssl+vicreg   # LoRA r8-r256
python -m tasks.sweep phoneme_ctc    --arch conformer_hubertfe_conv --lr 3e-4 --conditions ssl+vicreg   # + LoRA on the conv front end
python -m tasks.sweep speaker_cpc    --arch conformer_cpcfe         --lr 3e-4 --conditions ssl+vicreg
python -m tasks.sweep speaker_cpc    --arch conformer_cpcfe_conv    --lr 3e-4 --conditions ssl+vicreg
python -m tasks.sweep emotion_random --arch conformer_vitfe         --lr 3e-4 --conditions ssl+vicreg
python -m tasks.sweep kws            --arch conformer_vitfe         --lr 3e-4 --conditions ssl+vicreg
# plus --mode full --conditions ssl+vicreg, and --mode head (base), for each non-_conv arch
```

### 5.5 Keyword spotting (replaces intonation; Speech Commands v0.02, 35 words)
```bash
for fe in fbank patch; do
  python -m tasks.sweep kws --frontend $fe --lr 3e-4                 # LoRA x 4 conditions
  python -m tasks.sweep kws --frontend $fe --lr 3e-4 --mode full
  python -m tasks.sweep kws --frontend $fe --lr 3e-4 --mode head
done
```

### 5.6 Self-supervised pre-training (HuBERT iteration 1, 200 epochs on train-clean-100), then a frozen probe
```bash
python -m precompute.kmeans_targets       # once
for spec in "hubert_cnn lora" "hubert full" "hubert_mel lora" "hubert_mel full" "conformer_mel20 lora" "conformer_mel20 full"; do
  set -- $spec; dir=runs/ssl/$1/$([ $2 = lora ] && echo lora_r64_s0 || echo full_s0)
  python -m tasks.ssl_hubert.train --arch $1 --mode $2 --rank 64 --epochs 200 --lr 3e-4 \
      --max-frames $([ $2 = lora ] && echo 8000 || echo 6000) --out $dir --deadline $(( $(date +%s) + 5*3600 ))
  # exit code 3 = saved resume.pt at the deadline: rerun the same command (any node) to continue
  python -m tasks.phoneme_ctc.train --arch $1 --mode head --encoder-init $dir/ssl_final.pt --lr 3e-4 \
      --out runs/phoneme_ctc/<arch dir>/head_s0_ssl-$([ $2 = lora ] && echo lora-r64 || echo full)_lr3e-4
done
```
`<arch dir>` is the arch's directory from `tasks/sweep.py` `ARCH_DIR`, e.g. `hubert_base_cnnlora` or `d1024_L4_mel20`. The published compute for the same 100 h on one RTX 3090 is about 71 GPU-hours for HuBERT and 49 for MelHuBERT (Lin et al., ICASSP 2023). Plan on the order of 50-70 GPU-hours per pre-training run.

### 5.7 Seed replicates (base condition; seeds 1 and 2; same learning rates as seed 0)
```bash
for s in 1 2; do for fe in fbank patch; do
  python -m tasks.sweep phoneme --seed $s --frontend $fe --conditions base
  python -m tasks.sweep intonation:pitch --seed $s --frontend $fe --conditions base --lr 3e-4
  python -m tasks.sweep emotion:pitch    --seed $s --frontend $fe --conditions base --lr 3e-4
  python -m tasks.sweep speaker_id       --seed $s --frontend $fe --conditions base --lr 3e-4
done; done   # plus --mode full / --mode head per task, as in 5.1
```

### 5.8 Analysis and figures
The interpretability commands are listed in README.md, under Results. Also:
```bash
python -m analysis.rank_plot        # test score vs log2(rank) per task
python -m analysis.report_figures   # figures used in PROJECT_REPORT.md
python -m analysis.hubert_diag --device cuda   # why frozen random HuBERT + LoRA learns phones poorly
python -m tasks.sweep <task> --report [--arch A] [--frontend patch]   # tables of test scores
```

## 6. Running on a cluster

**One sweep per GPU allocation.** On Slurm, for example:
```bash
#!/bin/bash
#SBATCH --gres=gpu:1 -c 4 --mem=16G -t 06:00:00
cd /path/to/SAL_Project && source .venv/bin/activate
python -m tasks.sweep phoneme_ctc --lr 3e-4 --ranks 8,256 --conditions base \
    --deadline $(( $(date +%s) + 6*3600 - 1800 ))
[ $? -eq 3 ] && sbatch "$0"        # runs left for the next allocation
```
Give each run at least 2 CPUs and 10 GB of host memory. Full-rank runs need about 9 GB and run one per GPU. With fewer than 4 CPUs per GPU, pass `--lanes 1`. Keep `--num-workers 3` (the default), as in all published runs: the training crops of the segment and clip tasks depend on the worker count. Phoneme tasks have no random crops.

**Where runs go.** If the compute nodes cannot see the project's disk, put `--runs` on node-local scratch and `--mirror` on shared storage. A run then counts as done from any node.

**The Ada chain drivers.** On the Ada cluster, login-node "chains" queued all of this automatically: `chain.py`, `seeds_chain.py`, `baselines_chain.py`, `ssl_chain.py`, `chain_registry.py`, `chain_status.py` and `gpu_watch.py`. They:
- request sessions within a 4-GPU cap;
- run batches of sweeps side by side on lean sessions;
- give way to higher-priority chains;
- keep a registry so that no chain is started twice.

They are Ada-specific (partition `ihub`, account `hai`, `/scratch/saswata.bose`) and live untracked in `analysis/results/`, carried by the session bundle. To reuse them elsewhere, change the Slurm constants at the top of `chain.py` and `seeds_chain.py`, and `REPO` / `SAL_REPO`.

## 7. Reading results

Each run directory `runs/<task>/<encoder or arch dir>/<mode>[_r<rank>]_s<seed>[_pitch][_<condition>][_lr<lr>]/` holds:
- `config.json`: seed, W0 fingerprint, trainable parameter counts, torch version;
- `log.jsonl`: a row per evaluation, with dev metrics and collapse statistics;
- `epochs.jsonl`: per-epoch metrics and effective ranks;
- `best.pt`: trainable tensors only;
- `results.json`: test scores.

The test metric depends on the task:
- macro-F1 on the Phase 1 tasks;
- PER on `phoneme_ctc`;
- accuracy on `speaker_cpc`, `emotion_random` and `kws`.

`epochs/epoch_NNN.pt` stays on the node that ran it. Checkpoints are not in the Hugging Face copy, so regenerate them by rerunning.

Typical wall-clock per run on one RTX 3080 Ti (seed 0, median):

| Task | head | LoRA | full |
|---|---|---|---|
| phoneme (boundaries given) | 19 min | 36 min | 66 min |
| phoneme_ctc, Conformer | 14 min | 36 min | - |
| phoneme_ctc, HuBERT (LoRA on attention) | - | 39 min | - |
| intonation | 6 min | 24 min | 22 min |
| emotion | 5 min | 20 min | 14 min |
| speaker_id | 11 min | 44 min | 30 min |
| speaker_cpc, Conformer | - | 13 min | - |

## 8. Known pitfalls
- **Learning rate.** At 1e-3, high-rank LoRA runs break down on the utterance tasks and on CTC: the loss jumps back to chance, or the output becomes blanks only. Every new setup runs at 3e-4.
- **CTC blank phase.** CTC runs can spend thousands of steps emitting only blanks before they learn. `phoneme_ctc` therefore uses patience 20, the whole 20k-step budget. HuBERT conv-LoRA r256 stopped at step 6000 under patience 5.
- **Deep random stacks collapse.** In deep, narrow encoders (e.g. d512_L16), the frames of an utterance become nearly identical. The default is the shallow, wide d1024_L4, as explained in README.md.
- **Storage quotas.** Raw archives are read without extraction because of file-count quotas. Keep that if your storage has an inode quota.
