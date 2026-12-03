# Parameter redundancy in phonetic representation

A Conformer encoder (~100M parameters) is initialised at random and **frozen** (W0). For each
of five tasks, a separate set of LoRA adapters and a small MLP decoder are trained on top of
the same W0. English only.

**Getting started on any server:** [RUN.md](RUN.md) gives step-by-step run instructions: getting the code or
the full copy, the environment, rebuilding the data, every experiment's commands, running on a cluster and
reading the results. [portable/README.md](portable/README.md) covers the private Hugging Face copy (code,
data, run results and the Claude Code session) and how to restore it elsewhere.

## Submission: links, setup, training, inference and evaluation

| What | Where (public) |
|---|---|
| Code (this repository) | https://github.com/HimalayanSaswataBose/SAL_Project |
| Project report (8-page ACL paper, PDF) | https://drive.google.com/file/d/1RKy5Lm-qIzBidFRJy8QZsAYiB8II7uuf/view (source: `paper/main.tex`) |
| Test sets (FLAC audio + labels) | https://drive.google.com/drive/folders/1IPNGU1zu5Aes7WzBUtPbkjfIU8xbbhiQ |
| Best checkpoints | `checkpoints/` in this repository (below) |
| Weights of every Study B run | https://huggingface.co/SaswataBose/SAL_Project-weights |
| Slides | `slides/slides.pdf` (source `slides/slides.tex`) |

### 1. Environment

```bash
git clone https://github.com/HimalayanSaswataBose/SAL_Project && cd SAL_Project
conda create -n sal python=3.11 -y && conda activate sal
pip install -r requirements.txt        # torch 2.6 (CUDA 12.4 wheels for GPU training; CPU is enough for inference)
```
Run every command from the repository root.

### 2. Best checkpoints

`checkpoints/<task>/<encoder>/<run>/` holds `best.pt`, `config.json` and `results.json` of the paper's headline
setting: LoRA rank 256 on the frozen random Conformer (8.2% of the encoder trained), seed 0, for the four Study B tasks
and both front ends (`d1024_L4`: log-mel, `d1024_L4_patch`: patch):

| Task | Runs | Test metric (`results.json`) |
|---|---|---|
| `phoneme_ctc` (SUPERB phoneme recognition) | `d1024_L4/lora_r256_s0_lr3e-4`, `d1024_L4_patch/lora_r256_s0_lr3e-4` | PER |
| `speaker_cpc` (CPC split, 251 speakers) | `d1024_L4/lora_r256_s0_lr3e-4`, `d1024_L4_patch/lora_r256_s0_lr3e-4` | accuracy |
| `emotion_random` (CREMA-D, 6 emotions) | `d1024_L4/lora_r256_s0_pitch_lr3e-4`, `d1024_L4_patch/lora_r256_s0_pitch_lr3e-4` | accuracy |
| `kws` (Speech Commands v2, 35 words) | `d1024_L4/lora_r256_s0_lr3e-4`, `d1024_L4_patch/lora_r256_s0_lr3e-4` | accuracy |

`best.pt` stores only the trained tensors (adapters, head); the frozen random encoder W0 is rebuilt from
`config.json` (its seed, checked against the stored fingerprint) by `analysis/protocol_models.load_run`. Every other
run (head only, ranks 8-256, full rank, three seeds, the HuBERT/TERA/ViT baselines, head-to-heads and follow-ups) is
in the Hugging Face repository with the same layout under `checkpoints/`.

### 3. Test sets

Download the six `SAL_testsets_*.tar` files and `SHA256SUMS` from the Drive folder, check and extract them into one
folder:
```bash
sha256sum -c SHA256SUMS
mkdir -p testsets && for f in SAL_testsets_*.tar; do tar xf "$f" -C testsets; done
```
`testsets/README.md` describes the layout: 24,501 FLAC files (41.6 h) with the split tables of every test set in
the report (`phoneme_ctc`, `phoneme`, `speaker_cpc` windows and utterances, `speaker_id`, `emotion_random`,
`emotion`, `kws`), their labels as CSV, the pitch tracks used in training and the input normalisation statistics.
`python -m inference.make_testset OUT_DIR` rebuilds the package from the prepared data.

### 4. Inference on new audio

```bash
python -m inference.infer --run checkpoints/phoneme_ctc/d1024_L4/lora_r256_s0_lr3e-4 speech.wav    # phone sequence
python -m inference.infer --run checkpoints/kws/d1024_L4/lora_r256_s0_lr3e-4 clip.wav --top 3      # top keywords
```
Any format soundfile reads; audio is mixed to mono and resampled to 16 kHz.

### 5. Evaluation on the test sets

```bash
python -m inference.evaluate --run checkpoints/phoneme_ctc/d1024_L4/lora_r256_s0_lr3e-4 --data testsets
python -m inference.evaluate --run checkpoints/speaker_cpc/d1024_L4/lora_r256_s0_lr3e-4 --data testsets --split test_utt
```
The script rebuilds the model inputs from the FLAC files (bit-identical to the training features), runs the
training code's own `evaluate()` and prints the metric next to the run's `results.json`. On a GPU it evaluates in
bfloat16 like training; on CPU (float32) the last digits can differ (emotion, `d1024_L4/lora_r8_s0_pitch_lr3e-4`:
accuracy .6043 on CPU vs .5998 in `results.json`). Any run of the weights repository works the same way.

### 6. Training

Build the data once (CPU; public corpora, checksummed), then train on a GPU:
```bash
python -m precompute.download
python -m precompute.features librispeech:dev-clean librispeech:test-clean cremad librispeech:train-clean-100 speech_commands
python -m precompute.waveforms librispeech:train-clean-100 librispeech:dev-clean librispeech:test-clean
python -m precompute.labels

python -m tasks.phoneme_ctc.train --mode lora --rank 256 --lr 3e-4 --seed 0          # one run: our log-mel Conformer
python -m tasks.phoneme_ctc.train --mode lora --rank 256 --lr 3e-4 --frontend patch  # patch front end
python -m tasks.emotion_random.train --mode lora --rank 256 --lr 3e-4 --use-pitch
python -m tasks.sweep phoneme_ctc --lr 3e-4 --conditions base                         # the whole capacity axis
python -m tasks.sweep phoneme_ctc --arch hubert --lr 3e-4 --conditions base           # a baseline (also tera, vit)
```
[RUN.md](RUN.md) lists every experiment's commands (Study A, Study B, head-to-heads, follow-ups) and the analysis
scripts; the sections below document the data, seeds and run layout.

| Task | Unit | Classes | Train / dev / test | Split rule |
|---|---|---|---|---|
| `phoneme` | phone segment | 39 ARPAbet | 3,528,037 / 193,644 / 189,327 | LibriSpeech train-clean-100 / dev-clean / test-clean (speaker-disjoint) |
| `place_manner` | phone segment | 7 manner, 9 place (consonants), 2 voicing | same segments | same |
| `intonation` | pause-delimited phrase | fall / level / rise | 102,757 / 5,229 / 5,494 | same; train is 67% fall, 10% level, 23% rise |
| `emotion` | clip | ANG DIS FEA HAP NEU SAD | 5,801 / 819 / 820 | CREMA-D by actor, 5M+5F dev and test |
| `speaker_id` | utterance | 209 speakers | 15,465 / 1,045 / 4,180 | one held-out chapter (other session) per speaker: 20 test + 5 dev utterances; train = the other chapters |
| `kws` | clip (~1 s) | 35 words | 84,843 / 9,981 / 11,005 | Speech Commands v0.02 official lists (speakers do not cross splits); replaced intonation (2026-11-03) |

One-to-one protocols of the data-matched baselines (2026-11-03; each baseline's own split and
metric, leakage included):

| Task | Protocol | Train / dev / test | Baseline (published) |
|---|---|---|---|
| `phoneme_ctc` | SUPERB phoneme recognition: whole utterances, no phone boundaries, weighted layer sum + linear CTC, PER | 28,538 / 2,703 / 2,620 utterances | HuBERT Base pre-trained on LibriSpeech-100 h only: 13.89 |
| `speaker_cpc` | CPC's random utterance split of train-clean-100, 251 speakers; 1.28 s windows (`test`) and whole utterances (`test_utt`), accuracy | 20,547 utt. / 21,373 win. / 53,548 win. | CPC trained end to end: 98.5% |
| `emotion_random` | CREMA-D clips at random 70/15/15 per emotion (SepTr), actors shared; accuracy | 5,206 / 1,117 / 1,117 | ViT trained from scratch (SepTr): 67.81% |
| `phone_cpc` | CPC's phone classification: 41 Kaldi phones per 10 ms frame on CPC's split, linear head; frame accuracy on 1.28 s windows (`test`) and whole utterances (`test_utt`) | 20,547 utt. / 21,373 win. / 53,548 win. | CPC linear probe 64.6%; random encoder 27.6%; MFCC 39.7%; supervised 74.6% |

`--arch fbank` is SUPERB's FBANK baseline: 80 log-mel bins + deltas + delta-deltas with per-utterance
CMVN, no encoder, the head alone (`phoneme_ctc`: PER 82.01 in SUPERB).

The baselines' architectures run on the same capacity axis (head / LoRA r8-r256 / full) with
`--arch hubert|cpc|vit` (`encoder/arch.py`): HuBERT Base (torchaudio, waveform, 94.4M), CPC (5 conv
layers + GRU on the waveform, ~5.8M; LoRA on every conv and GRU matrix, as it has no attention) and an
AST-style ViT on log-mel patches (~86M). The waveform encoders read `wave.npy` (int16, decoded by
`python -m precompute.waveforms`). Driver: `analysis/results/baselines_chain.py`.

Every system is compared within one dataset; there is no cross-corpus test. `python -m precompute.audit`
confirms: no speaker/actor overlap between splits, no speaker-ID dev or test session in training,
class mix shifts at most 1.3 points between train and test, and samplers put ~17-35 speakers in
every batch (storage order would give ~1). Speaker-ID dev used to come from the training chapters;
it reached macro-F1 1.0 by step ~1500 and could not pick checkpoints, so it now comes from the
held-out chapter (2026-11-01). Feature normalisation uses training data only (log-mel mean/std of
train-clean-100; pitch constants from intonation training phrases; log-F0 relative to each item's
own mean). Shared text is not a leak here: LibriSpeech test-clean has 4 sentences that also occur
in train-clean-100, read by other speakers; CREMA-D actors all read the same 12 sentences, each in
every emotion.

## Results

The full write-up (goal, literature, data, methods, results, deviations from the proposal) is
[PROJECT_REPORT.md](PROJECT_REPORT.md).

Phase 1 (seed 0): every run's test macro-F1, parameters per model, published reference points
and findings are in [PHASE-1_FINDINGS.md](PHASE-1_FINDINGS.md).

Phase 2 (interpretability): what each model uses from the input (Integrated Gradients, Grad-CAM,
occlusion), confusion-matrix analysis and F1 against rank are in
[PHASE-2_FINDINGS.md](PHASE-2_FINDINGS.md) (code `analysis/`, summaries and figures `analysis/results/phase2/`):

```
python -m analysis.attribution phoneme --frontend fbank --verify   # GPU; per model: IG, Grad-CAM, occlusion
python -m analysis.attribution phoneme --ig-baseline blur          # GPU; IG from a silence / blur baseline, every item
python -m analysis.summary --baselines # compare the IG baselines -> analysis/results/phase2/attribution_baselines.json
python -m analysis.pause_test          # GPU; speaker ID with pauses removed -> speaker_pause_test.json
python -m analysis.speaker_deep stats  # speaker ID: session shift vs failure (probe: GPU, figures)
python -m analysis.tsne extract phoneme --frontend fbank   # GPU; then `python -m analysis.tsne plot`
python -m analysis.summary          # profiles over items -> analysis/results/phase2/attribution.json + figures
python -m analysis.figures examples phoneme --classes S,T,IY --per-class 1   # waveform, spectrogram; IG and Grad-CAM columns
python -m analysis.confusion        # phonetic structure of errors -> analysis/results/phase2/confusion.json
python -m analysis.rank_plot        # test macro-F1 vs log2(rank) per task
python -m analysis.report_figures   # report figures: share of full rank vs share trained; F1 by manner
```

## Layout

```
encoder/      Conformer architecture (conformer.py), ~100M size options (configs.py),
              deterministic W0 from a seed + fingerprint (build.py)
tasks/<task>/ train.py (data, sampler, pooling, augmentation), lora.py (adapter settings), loss.py
common/       task-agnostic pieces: LoRA layer, MLP decoder + pooling, datasets, samplers,
              SpecAugment, metrics, training loop, CLI
precompute/   download.py -> features.py -> labels.py -> audit.py
data/raw/       archives exactly as downloaded (never extracted: /share6 has a 10k-file quota)
data/features/  fbank.npy, pitch.npy, index.parquet, stats.json per corpus split
data/tasks/     <task>/{train,dev,test}.npz + meta.json (labels, splits, rules, counts)
data/reports/   download/feature logs, splits_audit.json
runs/           <task>/<encoder>/<mode>_r<rank>_s<seed>/{config.json, log.jsonl, best.pt, results.json}
```

## Encoder sizes (`python -m encoder.configs`)

| Name | d | Layers | Heads | Params | LoRA r=16 / r=64 (attn) | Last-block probe F1* |
|---|---|---|---|---|---|---|
| d384_L28 | 384 | 28 | 6 | 98.1M | 1.40% / 5.61% | - |
| d448_L21 | 448 | 21 | 7 | 100.3M | 1.20% / 4.80% | - |
| d512_L16 | 512 | 16 | 8 | 100.1M | 1.05% / 4.19% | 0.03 (collapsed) |
| d640_L10 | 640 | 10 | 10 | 98.3M | 0.83% / 3.33% | - |
| d768_L7 | 768 | 7 | 12 | 99.6M | 0.69% / 2.76% | 0.32 |
| d896_L5 | 896 | 5 | 14 | 97.5M | 0.59% / 2.35% | 0.37 |
| **d1024_L4** (default) | 1024 | 4 | 16 | 102.3M | 0.51% / 2.05% | 0.38 |
| d1152_L3 | 1152 | 3 | 18 | 98.0M | 0.45% / 1.81% | 0.40 |
| d1408_L2 | 1408 | 2 | 22 | 98.8M | 0.36% / 1.46% | 0.42 |

\*Linear probe (dev macro-F1, 39 phones) on segment-mean features from the last block of the
frozen random encoder, standard init; the input filterbank gives 0.23 and the best single
random block ~0.44. Deep random stacks collapse: each block averages frames over time, so
by block 16 of d512_L16 frames within an utterance are ~99% identical (cosine) and the first
d512_L16 phoneme run stayed at chance. Hence the shallow, wide default.

Front ends (`--frontend`):

| Name | What the blocks receive | Front-end params | Encoder total (d1024_L4) |
|---|---|---|---|
| `fbank` (default) | 80-bin log-mel frames, two 3x3 stride-2 convs + ReLU, linear to d | 5.57M | 102.3M |
| `patch` | AST-style (Gong et al., 2021): overlapping 7-frame x 16-bin spectrogram patches (strides 4 x 8, 9 per time step), one shared linear projection, no nonlinearity; the 9 patches of a time step are concatenated and projected to d | 4.78M | 101.5M |

Both emit one 1024-d frame per 40 ms, and both read input frames 4j..4j+6 for frame j, so frame
lengths, segment readout and SSL targets are identical. Unlike AST, the patches of one time step
are merged into a single token instead of each being a token: per-patch tokens would make
sequences 9x longer, and the convolution, rotary positions and readout all run along time.
For one seed the four blocks of W0 are identical under either front end (`encoder/build.py`),
so a comparison isolates the front end. Patch runs live under `<encoder>_patch`
(e.g. `runs/phoneme/d1024_L4_patch/`).

Pitch (`--use-pitch`) appends two channels to the 80 mel bins: log-F0 relative to the item's
voiced mean (interpolated through unvoiced frames) and a voicing flag. They are standardised with
fixed constants (`common/data.py`), as the mel bins are. Both front ends read the 80 mel bins only,
and the pitch channels go through a separate branch, `PitchEmbedding4`. This is a linear map of each
7-frame window with stride 4 (the front ends' receptive field and frame rate), 15.4k parameters for
d1024. The branch is drawn from its own stream of the seed (unit-gain init) and added to the front
end's output. W0 of the front end and blocks is therefore the same with and without pitch, and
pitch enters the same way under both front ends. It is a separate branch because
`Conv2dSubsampling4`'s unpadded convs never reach input bins 79 and above: channels appended to its
input would be dropped. Bin 79, the top mel bin, is unseen by the fbank front end for every task.

Memory: `python -m encoder.memcheck` estimated ~0.29 MB of bf16 activations per input frame
for d512_L16 (LoRA); shallower, wider encoders need less per frame (activations scale with
depth x width), so 24k input frames per batch fit a 12 GB RTX 3080 Ti comfortably.
Adding feed-forward targets (`TARGETS["attn+ffn"]`) multiplies the LoRA fraction by ~3.5.

## Compute nodes and copies

`/share6` is **not mounted on the ihub compute nodes** (home, `/share7`, `/software` and the
local `/scratch` are), so the project exists in several places:

| Copy | What it holds |
|---|---|
| `/share6/saswata.bose/SAL_Project` | main working tree for code (commits happen here); `data/raw` (9.7 GiB of archives, moved here from home on 2026-11-03); `runs/` holds the seed-0 full-rank checkpoints and old pilots; `data/features` is a symlink into home |
| `github.com/HimalayanSaswataBose/SAL_Project` (private) | code; pushed through a repo-scoped deploy key |
| `~/git/SAL_Project.git` | bare git repo in home, readable from every node |
| **`~/SAL_Project`** | the copy every node runs: code, `data/features` (20 GiB: log-mel, pitch, waveforms, k-means targets), `data/tasks`; `data/raw` entries are symlinks to `/share6` (read on the login node only); `runs/` holds every run's small files |
| `/scratch/saswata.bose/SAL_Project/runs` (each node's local disk) | full run directories, including per-epoch checkpoints, of the runs that node executed |
| `huggingface.co/datasets/SaswataBose/SAL_Project` (private) | portable copy: code bundle, data, run results without checkpoints, Claude session (`portable/`) |

Code sync: commit in `/share6`, `git push` (one push updates GitHub and the home repo),
then `git -C ~/SAL_Project pull --ff-only` on the login node; every node sees home.
Data is not in git (see `.gitignore`). The bulky parts of `/share6/.../data` (features,
each raw dataset, task `.npz` files, logs) are symlinks into `~/SAL_Project/data`, so both
trees read and write the same files; the 7 tracked files stay real so git stays clean. If
precompute ever creates a new data file, create it under `~/SAL_Project` and link it.

Pushing to GitHub needs the passphrase-protected deploy key loaded in an agent whose socket
is `~/.ssh/agent.sock` (private to the user; `/tmp` is cleaned after 10 days). The key is
deleted from GitHub when the project ends.

## Environment

`~/.venvs/sal` is a venv on top of `~/miniconda3/envs/apnea` (torch 2.6 + CUDA 12.4) with
`soundfile` and `praat-parselmouth` added. On a fresh machine, follow [RUN.md](RUN.md), section 2.
`portable/requirements-lock.txt` is the full `pip freeze`.

## Rebuilding the data (CPU only)

From `~/SAL_Project` (on the login node, or any compute node inside an allocation):

```
python -m precompute.download       # 9.7 GiB, every file checked against its published checksum
python -m precompute.features librispeech:dev-clean librispeech:test-clean cremad librispeech:train-clean-100 speech_commands
python -m precompute.waveforms librispeech:train-clean-100 librispeech:dev-clean librispeech:test-clean   # HuBERT / CPC inputs
python -m precompute.labels         # task tables + splits
python -m precompute.kmeans_targets # HuBERT iteration-1 targets for tasks/ssl_hubert
python -m precompute.audit          # leakage / balance report -> data/reports/splits_audit.json
```

## Training (GPU)

From `~/SAL_Project` (visible on every node) with `~/.venvs/sal/bin/python`:

```
python -m tasks.phoneme.train --mode lora --rank 16          # LoRA on frozen W0
python -m tasks.phoneme.train --mode full                    # full-rank baseline from the same W0
python -m tasks.phoneme.train --mode head                    # decoder-only random-projection probe
python -m tasks.place_manner.train --target place --rank 32
python -m tasks.intonation.train --rank 16 --use-pitch
python -m tasks.phoneme.train --rank 16 --anticollapse vicreg  # + VICReg variance/covariance on every block
python -m tasks.phoneme.train --rank 16 --ssl masked_recon     # + masked log-mel reconstruction (SSL) on the encoder
python -m tasks.phoneme.train --rank 16 --frontend patch       # AST-style spectrogram patches instead of the conv front end
python -m tasks.<task>.train --smoke --device cuda           # 2-layer encoder, 3 steps, pipeline check
```

Keep `--seed` the same for every task so all adapters sit on the same W0; each
checkpoint stores W0's fingerprint and only the trainable tensors.

Seeds: one `--seed` (default 0) sets every initialisation and random stream of a run, so
another seed changes all of them, W0 included (`common/cli.py`):
- W0 is built from `--seed` itself, through its own generator (seed 0 is the pilot's W0).
- python, numpy and torch (CPU and every GPU) are seeded from a stream derived from it
  (`stream_seed(seed, "train")`, a numpy SeedSequence). Reusing the W0 integer would replay W0's
  random numbers. This stream drives LoRA and decoder init, dropout, SpecAugment, SSL masks, VICReg
  frame sampling and the DataLoader worker seeds.
- The SSL head has a stream of its own, so the decoder starts identically with or without SSL.
- The batch order comes from `default_rng([seed, epoch])`. `seed + epoch` would give seed s+1 the
  orders of seed s, shifted by an epoch.
- Training crops come from per-worker generators, so they also depend on `--num-workers` (the
  sweep fixes it at 3).
- `config.json` records the seed, the derived stream seeds, W0's fingerprint, the worker count and
  the torch version.
- GPU kernels are not bitwise deterministic, so a rerun of a seed agrees closely but not exactly.
- All tasks of one seed share W0. Replicates use other `--seed` values.

### Rank sweep

`tasks/sweep.py` runs one task's 24 runs, LoRA ranks 8/16/32/64/128/256 x {base, VICReg, SSL,
SSL+VICReg}, as a queue on the GPUs of the current allocation (two runs per GPU, heaviest first).
Launch one task at a time:

```
python -m tasks.sweep emotion --dry-run    # plan + what is done (works on the login node)
python -m tasks.sweep emotion              # inside a GPU allocation
python -m tasks.sweep emotion --report     # test macro-F1, conditions x ranks
python -m tasks.sweep emotion --frontend patch   # the same sweep on the patch front end
```

Task names: `phoneme`, `place_manner:manner`, `place_manner:place`, `place_manner:voicing`,
`intonation`, `intonation:pitch`, `emotion`, `emotion:pitch`, `speaker_id`. The `:pitch` variants
add `--use-pitch`. Their runs are named `lora_r<r>_s<seed>_pitch...` in the task's run directory,
and they are the intonation and emotion results. The fbank runs of plain `intonation` and `emotion`
(log-mel only) came before pitch was added. They are kept for reference, but no further no-pitch runs
are planned. Without pitch, intonation stays near chance (test macro-F1 0.27-0.35 for 3 classes).

Phoneme uses learning rate 1e-3, the default for LoRA and head training, and trains smoothly. At
1e-3, many emotion and intonation runs, mostly at r64 and above, broke down right after the 500-step
warmup: their training loss rose back to chance level, and their best dev checkpoint came from step
250-750. The final emotion, intonation and speaker ID sweeps (`emotion:pitch`, `intonation:pitch`,
`speaker_id`) therefore run with `--lr 3e-4`, and their runs are named `..._lr3e-4`. Runs without the
suffix used 1e-3: the no-pitch reference runs, and the first pitch runs (intonation:pitch fbank
r64-r256, emotion:pitch r256 SSL runs on both front ends). `--lr` also takes a list
(`--lr 1e-3,3e-4,1e-4`) to sweep learning rates.

Baselines at the two ends of the rank axis: `--mode full` (every encoder weight trains, starting
from the same W0; all four conditions; runs `full_s<seed>...`) and `--mode head` (frozen W0, only
the decoder trains; base condition only; runs `head_s<seed>...`). Full runs use lr 3e-4 on every
task, run one per GPU, and keep the LoRA runs' 24k-frame phoneme batches. Head runs use the
task's LoRA learning rate (phoneme 1e-3, the others 3e-4).

Every run keeps the task's own defaults (steps, eval
cadence, batches, loss). Early-stopping patience is 20 evaluations for emotion, intonation and
speaker ID, which is the whole step budget, so those runs train to the end and keep the best dev
checkpoint. Phoneme and place/manner keep patience 5; every phoneme run reached 20k steps anyway.
`phoneme_ctc` uses patience 20 (2026-11-04): CTC runs can emit only blanks for thousands of steps before
learning, and at patience 5 HuBERT conv-LoRA r256 stopped at step 6000 with its dev loss still falling.
The first emotion sweep (fbank, r64-r256) used patience 5: 9 of its 12 runs stopped by step 2000 of
5000, with their best dev F1 at step 250-750, so it was rerun. The patience-5 runs are in
`runs/old_pilots/emotion_patience5/`. Finished runs are skipped, so relaunching after a session timeout
resumes the sweep; unfinished runs restart from scratch. `--deadline <unix time>` (the session's end)
keeps it from starting runs that would not finish in time, judged by this task's finished runs
of the same kind; they are left for the next session (exit code 3).

LoRA uses the rank-stabilised scale alpha / r = 4 / sqrt(r) (rsLoRA; `alpha_per_sqrt_rank` in each
`tasks/*/lora.py`): 1 at r16, 0.25 at r256. The pilot used alpha = r (scale 1 at every rank),
under which each Adam step's change to B @ A grows with rank; its r256 SSL runs diverged by step 2k.

The final sweeps write to node-local scratch and mirror to home:
`--runs /scratch/saswata.bose/SAL_Project/runs --mirror ~/SAL_Project/runs`. The phoneme sweeps of
both front ends ran first, as a front-end pilot on the current code (scratch `runs_pilot_frontends`,
mirror `runs/pilot_frontends`), and are the final phoneme results. The first phoneme sweep (old code,
home only, no epoch logs) and the d512_L16 run were pilots; they are kept outside home, in
`/share6/saswata.bose/SAL_Project/runs/old_pilots/` (its README.txt lists them). The full run,
including per-epoch checkpoints, stays on the node that ran it. The mirror holds the small files
(config, logs, `epochs.jsonl`, `results.json`, `best.pt`) plus `location.txt`
(`node:/scratch/...`), refreshed every 5 min. A run counts as done if either copy has
`results.json`, so the launcher skips it from any node.

Each run directory holds `config.json`, `log.jsonl` (a row every `--eval-every` steps: running
train loss, dev loss/accuracy/macro-F1; these evaluations drive early stopping and `best.pt`),
`epochs.jsonl` (a row per epoch, see below), `epochs/epoch_NNN.pt` (trainable tensors after each
epoch), `best.pt` and `results.json` (test sets, scored with `best.pt`).

`epochs.jsonl` rows give train loss, accuracy and macro-F1 over the epoch's batches (training
mode, so dropout and augmentation are on), dev loss, accuracy and macro-F1, and effective ranks
(`common/geometry.py`: exp of the entropy of the normalised singular values): `train_erank` /
`dev_erank` for the vectors the decoder sees, `dev_erank_b<k>` for block k's dev frames, and
`lora_erank_mean/min/max` over the LoRA updates dW = BA. The epoch's dev pass runs on a forked
RNG, so it does not change the training trajectory.

Every run logs collapse statistics per regularised block in `log.jsonl` (`b<k>_std`: mean
per-dimension temporal std, `b<k>_cos`: mean cosine between frames of the same utterance).
`--anticollapse vicreg` also adds them as a loss (`common/anticollapse.py`; knobs `--ac-*`).
`--ssl masked_recon` (`common/ssl.py`; knobs `--ssl-*`) adds a second, masked encoder pass whose
small head reconstructs the hidden log-mel frames (L1); it trains only the encoder's trainable
weights and that head, never the task decoder, and roughly doubles encoder compute per step.
