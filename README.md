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

## Results (seed 0)

### Test macro-F1 of every run

Conditions: b = base, m = SSL masked reconstruction (`--ssl masked_recon`), v = VICReg
(`--anticollapse vicreg`), vm = both. Head-only runs exist for b only.

| Task | Front end | Condition | Head only | LoRA r8 | r16 | r32 | r64 | r128 | r256 | Full rank |
|---|---|---|---|---|---|---|---|---|---|---|
| Phoneme | fbank | b | .573 | .803 | .827 | .848 | .858 | .863 | .869 | .943 |
| Phoneme | fbank | m | – | .806 | .832 | .849 | .859 | .864 | .870 | .944 |
| Phoneme | fbank | v | – | .803 | .830 | .850 | .861 | .866 | .874 | .945 |
| Phoneme | fbank | vm | – | .801 | .833 | .849 | .861 | .865 | .874 | .945 |
| Phoneme | patch | b | .609 | .801 | .829 | .842 | .853 | .857 | .864 | .938 |
| Phoneme | patch | m | – | .801 | .825 | .839 | .851 | .857 | .865 | .939 |
| Phoneme | patch | v | – | .809 | .833 | .848 | .856 | .863 | .870 | .942 |
| Phoneme | patch | vm | – | .803 | .829 | .847 | .857 | .862 | .868 | .942 |
| Intonation | fbank | b | .554 | .925 | .923 | .922 | .923 | .930 | .923 | .911 |
| Intonation | fbank | m | – | .920 | .925 | .923 | .917 | .923 | .925 | .919 |
| Intonation | fbank | v | – | .920 | .918 | .929 | .923 | .925 | .924 | .914 |
| Intonation | fbank | vm | – | .924 | .919 | .918 | .931 | .931 | .928 | .907 |
| Intonation | patch | b | .572 | .909 | .919 | .919 | .912 | .913 | .916 | .892 |
| Intonation | patch | m | – | .912 | .908 | .912 | .909 | .916 | .908 | .895 |
| Intonation | patch | v | – | .912 | .918 | .918 | .919 | .932 | .919 | .880 |
| Intonation | patch | vm | – | .916 | .916 | .920 | .923 | .928 | .921 | .892 |
| Emotion | fbank | b | .528 | .597 | .616 | .605 | .582 | .603 | .606 | .614 |
| Emotion | fbank | m | – | .621 | .607 | .601 | .602 | .589 | .594 | .639 |
| Emotion | fbank | v | – | .570 | .542 | .593 | .602 | .580 | .605 | .625 |
| Emotion | fbank | vm | – | .576 | .534 | .594 | .608 | .600 | .599 | .649 |
| Emotion | patch | b | .499 | .621 | .576 | .590 | .577 | .606 | .579 | .643 |
| Emotion | patch | m | – | .569 | .609 | .593 | .582 | .597 | .573 | .590 |
| Emotion | patch | v | – | .598 | .570 | .578 | .588 | .582 | .591 | .629 |
| Emotion | patch | vm | – | .569 | .592 | .564 | .593 | .580 | .592 | .617 |
| Speaker ID | fbank | b | .528 | .744 | .752 | .762 | .765 | .779 | .788 | .782 |
| Speaker ID | fbank | m | – | .741 | .756 | .763 | .771 | .775 | .774 | .785 |
| Speaker ID | fbank | v | – | .743 | .751 | .760 | .756 | .773 | .786 | .790 |
| Speaker ID | fbank | vm | – | .742 | .754 | .754 | .765 | .772 | .777 | .802 |
| Speaker ID | patch | b | .723 | .750 | .763 | .764 | .771 | .781 | .780 | .782 |
| Speaker ID | patch | m | – | .760 | .770 | .767 | .771 | .784 | .778 | .784 |
| Speaker ID | patch | v | – | .732 | .756 | .759 | .758 | .769 | .776 | .784 |
| Speaker ID | patch | vm | – | .742 | .758 | .749 | .780 | .766 | .782 | .782 |

The fbank speaker-ID head-only run peaked on dev at step 1500 (.51) and fell to .38 by step 10000
(the decoder overfits); its test score is from the step-1500 checkpoint.

### Parameters per model

| Model | Trainable encoder params, fbank | Trainable encoder params, patch | Encoder params at test, fbank | Encoder params at test, patch |
|---|---|---|---|---|
| Head only | 0 | 0 | 102.29M | 101.50M |
| LoRA r8 | 0.26M | 0.26M | 102.56M | 101.76M |
| LoRA r16 | 0.52M | 0.52M | 102.82M | 102.02M |
| LoRA r32 | 1.05M | 1.05M | 103.34M | 102.54M |
| LoRA r64 | 2.10M | 2.10M | 104.39M | 103.59M |
| LoRA r128 | 4.19M | 4.19M | 106.49M | 105.69M |
| LoRA r256 | 8.39M | 8.39M | 110.68M | 109.88M |
| Full rank | 102.29M | 101.50M | 102.29M | 101.50M |

From each run's `config.json` (`encoder_base_params`, `encoder_trainable_params`). LoRA sits on
the attention projections of the 4 blocks (32,768 x r) and is identical for both front ends; the
front ends differ by 0.80M (fbank 5.57M, patch 4.78M). "At test" counts the adapters unmerged;
merged into W0 they add nothing. On top of every model, for both front ends:
- the task decoder, trained in every model: phoneme 0.338M, intonation 0.591M, emotion 0.592M,
  speaker ID 0.644M;
- the pitch branch (intonation, emotion): 15,360 parameters inside the encoder, frozen except under
  full rank;
- the SSL reconstruction head (m, vm): 0.345M, used in training only. VICReg adds no parameters.

### Published reference points

Each row is one published system and one number. "Ours" restates our result in that system's
metric. Within each family (head only, LoRA over all ranks and conditions, full rank), the run shown
is the one with the best dev macro-F1, not the best test score. Values are fbank; patch.

| Task | Published system | Encoder params | Pre-training | Split as ours? | Labels as ours? | Metric | Published | Ours: head only | Ours: best LoRA | Ours: full rank |
|---|---|---|---|---|---|---|---|---|---|---|
| Phoneme | WavLM Large, SUPERB PR [2], [7] | 317M, frozen + linear CTC head | 94k h | yes: train-clean-100 / dev-clean / test-clean | no: phone sequence, no boundaries | PER; ours: segment error (1 - accuracy) on aligned segments | 3.06% | 40.2%; 36.6% | 13.2%; 13.6% | 6.1%; 6.3% |
| Phoneme | SPEAR-s Large, SUPERB PR [1] | 327M, frozen + linear CTC head | yes, see [1] | yes | no: phone sequence | as above | 2.6% | 40.2%; 36.6% | 13.2%; 13.6% | 6.1%; 6.3% |
| Intonation | none: no published system uses phrase-final fall / level / rise labels | | | | | | | | | |
| Emotion | XLS-R 1B, EMO-SUPERB [3] | 965M, frozen | 436k h | actor-disjoint, 5 folds (ours: 1 split) | no: perceived (voice-only votes) | macro-F1 | .676 | .528; .499 | .621; .606 | .625; .643 |
| Emotion | DeCoAR 2.0, EMO-SUPERB [3] | 90M, frozen | 960 h | as above | no | macro-F1 | .646 | .528; .499 | .621; .606 | .625; .643 |
| Emotion | Whisper large-v3 encoder, EmoBox [4] | ~635M, frozen | ~5M h | no: all 91 actors in train and test | yes: intended | macro-F1 | .766 | .528; .499 | .621; .606 | .625; .643 |
| Emotion | HuBERT Base, EmoBox [4] | ~95M, frozen | 960 h | no | yes | macro-F1 | .710 | .528; .499 | .621; .606 | .625; .643 |
| Speaker ID | SincNet [5] | ~27M\*, all trained | none | no: 2,484 speakers, 12-15 s each, random sentences | yes | utterance accuracy | 99.04% | 56.4%; 76.5% | 82.7%; 82.2% | 84.1%; 82.4% |

The dev-selected runs: phoneme LoRA r256 vm (fbank) / r256 v (patch), full vm / vm; emotion LoRA
r8 m / r128 b, full v / b; speaker ID LoRA r256 b / r128 m, full vm / v. Our splits: phoneme as
SUPERB; emotion 71 / 10 / 10 actors, one split; speaker ID 209 speakers, about 16 min of training
speech each, tested on a chapter (recording session) not seen in training.
\*Not reported: about 27M counted from the published layer sizes for 2,484 classes.

What still differs after matching the metric:
- **Pre-training.** Every published encoder except SincNet was pre-trained on a large speech corpus
  (960 h for the Base-size models, up to ~5M h for Whisper); W0 is random and only ever sees the task's training split. This is the variable the
  project studies, so it stays.
- **Phoneme.** PER also counts insertions and deletions, because the CTC model must find the phones
  itself. Our segment error counts substitutions on given boundaries.
- **Emotion.** EMO-SUPERB scores perceived labels; EmoBox shares actors between train and test.
  Our split is actor-disjoint and scores intended labels.
- **Speaker ID.** SincNet has 12x more speakers but about 70x less training speech per speaker, and
  its training and test sentences are drawn at random from each speaker's material, with no
  recording session held out.

Left out because they share fewer conditions with ours:
- CPC's frame-level linear probes on a random split of train-clean-100 [6]: phones 64.6%, speakers
  97.4%;
- SUPERB speaker ID, which uses VoxCeleb1, another corpus;
- frame-level probes on dev-clean alone.

References:
1. X. Yang, Y. Yang, Z. Jin, Z. Cui, W. Wu, B. Li, C. Zhang, P. Woodland. SPEAR: A Unified SSL
   Framework for Learning Speech and Audio Representations. ICML 2026. arXiv:2510.25955.
2. S. Chen et al. WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing.
   IEEE JSTSP 16(6), 2022. arXiv:2110.13900.
3. H. Wu et al. EMO-SUPERB: An In-depth Look at Speech Emotion Recognition. arXiv:2402.13018, 2024.
4. Z. Ma, M. Chen, H. Zhang, Z. Zheng et al. EmoBox: Multilingual Multi-corpus Speech Emotion
   Recognition Toolkit and Benchmark. Interspeech 2024. arXiv:2406.07162. CREMA-D split:
   `data/cremad/fold_1` in its repository (checked 2026-11-02).
5. M. Ravanelli, Y. Bengio. Speaker Recognition from Raw Waveform with SincNet. IEEE SLT 2018.
   arXiv:1808.00158.
6. A. van den Oord, Y. Li, O. Vinyals. Representation Learning with Contrastive Predictive Coding.
   arXiv:1807.03748, 2018.
7. S. Yang et al. SUPERB: Speech processing Universal PERformance Benchmark. Interspeech 2021.
   arXiv:2105.01051.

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
