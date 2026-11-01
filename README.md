# Parameter redundancy in phonetic representation

A Conformer encoder (~100M parameters) is initialised at random and **frozen** (W0). For each
of five tasks, a separate set of LoRA adapters and a small MLP decoder are trained on top of
the same W0. English only.

| Task | Unit | Classes | Train / dev / test | Split rule |
|---|---|---|---|---|
| `phoneme` | phone segment | 39 ARPAbet | 3,528,037 / 193,644 / 189,327 | LibriSpeech train-clean-100 / dev-clean / test-clean (speaker-disjoint) |
| `place_manner` | phone segment | 7 manner, 9 place (consonants), 2 voicing | same segments | same |
| `intonation` | pause-delimited phrase | fall / level / rise | 102,757 / 5,229 / 5,494 | same; train is 67% fall, 10% level, 23% rise |
| `emotion` | clip | ANG DIS FEA HAP NEU SAD | 5,801 / 819 / 820 | CREMA-D by actor, 5M+5F dev and test |
| `speaker_id` | utterance | 209 speakers | 15,465 / 1,045 / 4,180 | one held-out chapter (other session) per speaker: 20 test + 5 dev utterances; train = the other chapters |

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

## Results (seed 0, test macro-F1)

| Task | Front end | Head only | LoRA r8 | r16 | r32 | r64 | r128 | r256 | Full rank (base / mrec / vicreg / vicreg_mrec) | Published best on the same corpus | Model (params) | Ref. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| phoneme | fbank | .573 | .803 | .830 | .849 | .860 | .864 | .872 | .943 / .944 / .945 / .945 | PER 2.6% (SUPERB PR); WavLM Large 3.06% | SPEAR-s Large (327M); WavLM Large (317M) | [1], [2] |
| phoneme | patch | .609 | .803 | .829 | .844 | .854 | .860 | .867 | .938 / .939 / .942 / .942 | | | |
| intonation | fbank | .554 | .922 | .921 | .923 | .924 | .927 | .925 | .911 / .919 / .914 / .907 | none: the labels are this project's F0 rule | - | - |
| intonation | patch | .572 | .912 | .915 | .917 | .916 | .922 | .916 | .892 / .895 / .880 / .892 | | | |
| emotion | fbank | .528 | .591 | .575 | .598 | .598 | .593 | .601 | .614 / .639 / .625 / .649 | macro-F1 .676 (speaker-independent); .766 (speaker-dependent) | XLS-R 1B (965M); Whisper large-v3 encoder (~635M) | [3], [4] |
| emotion | patch | .499 | .589 | .587 | .581 | .585 | .591 | .584 | .643 / .590 / .629 / .617 | | | |
| speaker_id | fbank | .528 | .743 | .753 | .760 | .764 | .775 | .781 | .782 / .785 / .790 / .802 | 99.04% accuracy, 2,484 speakers; 97.4%, 251 speakers | SincNet (~27M*); CPC linear probe | [5], [6] |
| speaker_id | patch | .723 | .746 | .762 | .760 | .770 | .775 | .779 | .782 / .784 / .784 / .782 | | | |

LoRA cells are the mean of the four conditions (base, mrec = SSL masked reconstruction,
vicreg, vicreg_mrec); every value is in the table below. Head only = frozen W0, base condition.
Trainable encoder parameters: head 0; LoRA r8 0.26M, r16 0.52M, r32 1.05M, r64 2.1M, r128 4.2M,
r256 8.4M (attention projections, 4 blocks); full rank 102.3M (fbank) / 101.5M (patch). Every
system also trains the MLP decoder. Run times on one GPU: full-rank phoneme 47-89 min,
speaker ID 23-40, intonation 17-30, emotion 11-19; head only 5-19 min.

The published numbers are reference points, not like-for-like comparisons. Every one of them uses an
encoder pre-trained on thousands of hours of speech (WavLM Large: 94k h), while W0 here is random
and sees only the task's training split. Each also differs from these tasks in metric or split:

- **Phoneme.** SUPERB PR [7] freezes the pre-trained encoder, trains a linear CTC head on
  train-clean-100 and scores phone error rate (PER) on test-clean; the task here classifies
  force-aligned segments (39 phones, macro-F1) on the same splits. The closest classification protocol,
  CPC's 41-phone frame accuracy within train-clean-100 [6], gives 64.6% for a linear probe on CPC and
  74.6% for a supervised encoder.
- **Intonation.** No public benchmark uses fall / level / rise labels from the phrase-final F0. The
  nearest prosody benchmarks test other things: ProsAudit [8] tests prosodic boundaries, and
  SUPERB-prosody [9] tests sarcasm and persuasiveness.
- **Emotion.** EMO-SUPERB [3] splits CREMA-D into 5 speaker-disjoint folds, as here, but scores the
  voice-only crowd labels (perceived emotion); the task here scores the intended emotion. EmoBox [4]
  uses the intended labels, but its CREMA-D split puts all 91 actors in both train and test
  (`data/cremad/fold_1` in its repository, checked 2026-11-02).
- **Speaker ID.** SincNet [5] uses all 2,484 LibriSpeech speakers, 12-15 s of training speech per
  speaker and 2-6 s test sentences, drawn at random (sentence error 0.96%). CPC [6] uses the 251
  train-clean-100 speakers and frame-level labels. Neither keeps test sessions out of training; the
  test chapter here is unseen (209 speakers).
  \*Not reported: ~27M counted from the published layer sizes for 2,484 classes.

<details><summary>Every LoRA and full-rank value (test macro-F1)</summary>

| Task | Front end | Condition | r8 | r16 | r32 | r64 | r128 | r256 | Full |
|---|---|---|---|---|---|---|---|---|---|
| phoneme | fbank | base | .803 | .827 | .848 | .858 | .863 | .869 | .943 |
| phoneme | fbank | mrec | .806 | .832 | .849 | .859 | .864 | .870 | .944 |
| phoneme | fbank | vicreg | .803 | .830 | .850 | .861 | .866 | .874 | .945 |
| phoneme | fbank | vicreg_mrec | .801 | .833 | .849 | .861 | .865 | .874 | .945 |
| phoneme | patch | base | .801 | .829 | .842 | .853 | .857 | .864 | .938 |
| phoneme | patch | mrec | .801 | .825 | .839 | .851 | .857 | .865 | .939 |
| phoneme | patch | vicreg | .809 | .833 | .848 | .856 | .863 | .870 | .942 |
| phoneme | patch | vicreg_mrec | .803 | .829 | .847 | .857 | .862 | .868 | .942 |
| intonation | fbank | base | .925 | .923 | .922 | .923 | .930 | .923 | .911 |
| intonation | fbank | mrec | .920 | .925 | .923 | .917 | .923 | .925 | .919 |
| intonation | fbank | vicreg | .920 | .918 | .929 | .923 | .925 | .924 | .914 |
| intonation | fbank | vicreg_mrec | .924 | .919 | .918 | .931 | .931 | .928 | .907 |
| intonation | patch | base | .909 | .919 | .919 | .912 | .913 | .916 | .892 |
| intonation | patch | mrec | .912 | .908 | .912 | .909 | .916 | .908 | .895 |
| intonation | patch | vicreg | .912 | .918 | .918 | .919 | .932 | .919 | .880 |
| intonation | patch | vicreg_mrec | .916 | .916 | .920 | .923 | .928 | .921 | .892 |
| emotion | fbank | base | .597 | .616 | .605 | .582 | .603 | .606 | .614 |
| emotion | fbank | mrec | .621 | .607 | .601 | .602 | .589 | .594 | .639 |
| emotion | fbank | vicreg | .570 | .542 | .593 | .602 | .580 | .605 | .625 |
| emotion | fbank | vicreg_mrec | .576 | .534 | .594 | .608 | .600 | .599 | .649 |
| emotion | patch | base | .621 | .576 | .590 | .577 | .606 | .579 | .643 |
| emotion | patch | mrec | .569 | .609 | .593 | .582 | .597 | .573 | .590 |
| emotion | patch | vicreg | .598 | .570 | .578 | .588 | .582 | .591 | .629 |
| emotion | patch | vicreg_mrec | .569 | .592 | .564 | .593 | .580 | .592 | .617 |
| speaker_id | fbank | base | .744 | .752 | .762 | .765 | .779 | .788 | .782 |
| speaker_id | fbank | mrec | .741 | .756 | .763 | .771 | .775 | .774 | .785 |
| speaker_id | fbank | vicreg | .743 | .751 | .760 | .756 | .773 | .786 | .790 |
| speaker_id | fbank | vicreg_mrec | .742 | .754 | .754 | .765 | .772 | .777 | .802 |
| speaker_id | patch | base | .750 | .763 | .764 | .771 | .781 | .780 | .782 |
| speaker_id | patch | mrec | .760 | .770 | .767 | .771 | .784 | .778 | .784 |
| speaker_id | patch | vicreg | .732 | .756 | .759 | .758 | .769 | .776 | .784 |
| speaker_id | patch | vicreg_mrec | .742 | .758 | .749 | .780 | .766 | .782 | .782 |

</details>

The fbank speaker-ID head-only run peaked on dev at step 1500 (.51) and fell to .38 by step 10000
(the decoder overfits); its test score is from the step-1500 checkpoint.

References:
1. X. Yang, Y. Yang, Z. Jin, Z. Cui, W. Wu, B. Li, C. Zhang, P. Woodland. SPEAR: A Unified SSL
   Framework for Learning Speech and Audio Representations. ICML 2026. arXiv:2510.25955.
2. S. Chen et al. WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing.
   IEEE JSTSP 16(6), 2022. arXiv:2110.13900.
3. H. Wu et al. EMO-SUPERB: An In-depth Look at Speech Emotion Recognition. arXiv:2402.13018, 2024.
4. Z. Ma, M. Chen, H. Zhang, Z. Zheng et al. EmoBox: Multilingual Multi-corpus Speech Emotion
   Recognition Toolkit and Benchmark. Interspeech 2024. arXiv:2406.07162.
5. M. Ravanelli, Y. Bengio. Speaker Recognition from Raw Waveform with SincNet. IEEE SLT 2018.
   arXiv:1808.00158.
6. A. van den Oord, Y. Li, O. Vinyals. Representation Learning with Contrastive Predictive Coding.
   arXiv:1807.03748, 2018.
7. S. Yang et al. SUPERB: Speech processing Universal PERformance Benchmark. Interspeech 2021.
   arXiv:2105.01051.
8. M. de Seyssel et al. ProsAudit, a prosodic benchmark for self-supervised speech models.
   Interspeech 2023. arXiv:2302.12057.
9. G.-T. Lin et al. On the Utility of Self-supervised Models for Prosody-related Tasks. IEEE SLT 2022.
   arXiv:2210.07185.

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
| `/share6/saswata.bose/SAL_Project` | main working tree for code (commits happen here); its `data/` holds only the 7 tracked provenance files plus symlinks into `~/SAL_Project/data` |
| `github.com/HimalayanSaswataBose/SAL_Project` (private) | code; pushed through a repo-scoped deploy key |
| `~/git/SAL_Project.git` | bare git repo in home, readable from every node |
| **`~/SAL_Project`** | **the only copy of the data** (raw 7.4 GB, features 6.5 GB, tasks); run training and precompute from here on any node; `runs/` land here |
| `/scratch/saswata_bose/SAL_Project` (gnode096, local disk) | older checkout + its own `data/features`, `data/tasks` (optional fast local copy) |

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
`soundfile` and `praat-parselmouth` added. On a fresh machine: `pip install -r requirements.txt`.

## Rebuilding the data (CPU only)

From `~/SAL_Project` (on the login node, or any compute node inside an allocation):

```
python -m precompute.download       # ~7.9 GB, every file checked against its published checksum
python -m precompute.features librispeech:dev-clean librispeech:test-clean cremad librispeech:train-clean-100
python -m precompute.labels         # task tables + splits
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
