# Phase 1 findings

**Parameter redundancy in phonetic representation**: a frozen random Conformer (W0) adapted with
LoRA, compared with full-rank training from the same W0 and with a decoder-only probe.
Seed 0, all runs finished 2026-11-02. Code and run layout are described in [README.md](README.md).

## Summary

- **A tiny trainable fraction recovers most of full-rank phoneme performance.** LoRA r8 trains
  0.26% of the encoder (0.26M of 102.3M parameters) and reaches 85% of full-rank phoneme macro-F1
  (.803 vs .944). r256 trains 8.2% and reaches 92% (.872). The proposal expected more than 80% of
  full-rank F1 from about 20% of the parameters. Training only the decoder on the frozen W0 gives
  61-65%.
- **Phoneme is the only task where rank is the bottleneck.** Phoneme macro-F1 rises at every rank
  doubling and is still 7 points below full rank at r256.
  - Speaker ID rises with rank too, but r256 is already within 1 point of full rank (99%).
  - Emotion is flat across ranks at 91-95% of full rank.
  - Intonation is flat at r8 and *above* full rank at every rank (101-104%).
- **Self-supervised and anti-collapse terms change little.** Masked log-mel reconstruction (m) and
  VICReg (v) move results by at most 0.006 on phoneme and 0.014 on speaker ID or intonation at r256.
  On emotion they move it by up to 0.05, which is within the noise of an 820-clip test set.
- **The two front ends tie once the encoder trains.** Under LoRA and full rank, the conv front end
  (fbank) is ahead of AST-style patches by at most 0.006 on phoneme and 0.023 on intonation
  (condition means); emotion and speaker ID are mixed. With the encoder frozen (head only), patches
  are clearly better on phoneme (.609 vs .573) and speaker ID (.723 vs .528).
- **Against published systems,** the full-rank models reach a 6.1% segment error on LibriSpeech
  phonemes. Pre-trained SSL encoders reach 3.06% PER (WavLM Large), and that metric is harder.
  On CREMA-D emotion, our .625-.643 macro-F1 compares with .646 for a size-matched pre-trained
  encoder (DeCoAR 2.0, 90M) under speaker-disjoint folds, which score perceived rather than
  intended labels. W0 never saw speech before task training.

## What was run

| | |
|---|---|
| Encoder | Conformer d1024_L4: 4 blocks, d = 1024, 16 heads; 102.3M parameters (fbank front end) or 101.5M (patch front end); one random W0 from seed 0, shared by every run |
| Tasks | phoneme (39 ARPAbet, force-aligned segments, LibriSpeech train-clean-100 / dev-clean / test-clean); intonation (fall / level / rise of pause-delimited phrases, same corpus, with pitch input); emotion (CREMA-D, 6 classes, actor-disjoint); speaker ID (209 LibriSpeech speakers, test on a held-out chapter) |
| Models | head only (frozen W0); LoRA r8-r256 on the attention projections; full rank (every encoder weight trains from W0). An MLP decoder trains in all of them |
| Conditions | base; + masked log-mel reconstruction (SSL); + VICReg on every block; both |
| Runs | 192 LoRA (4 tasks x 2 front ends x 6 ranks x 4 conditions) + 32 full rank + 8 head only = 232, single seed |
| Selection | best dev macro-F1 checkpoint; test macro-F1 reported |

Splits were audited for leakage: no speaker or actor overlap, and no speaker-ID dev or test
session in training (`data/reports/splits_audit.json`).

## Results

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

## Findings by task

Fraction of the full-rank macro-F1 recovered. Each value is the mean of the four conditions,
fbank / patch; head only is compared with full-rank base.

| Task | Head only | r8 | r16 | r32 | r64 | r128 | r256 |
|---|---|---|---|---|---|---|---|
| Phoneme | 61% / 65% | 85% / 85% | 88% / 88% | 90% / 90% | 91% / 91% | 92% / 91% | 92% / 92% |
| Intonation | 61% / 64% | 101% / 102% | 101% / 103% | 101% / 103% | 101% / 103% | 102% / 104% | 101% / 103% |
| Emotion | 86% / 78% | 94% / 95% | 91% / 95% | 95% / 94% | 95% / 94% | 94% / 95% | 95% / 94% |
| Speaker ID | 68% / 92% | 94% / 95% | 95% / 97% | 96% / 97% | 97% / 98% | 98% / 99% | 99% / 99% |

- **Phoneme.** Each rank doubling adds less: +.027, +.019, +.011, +.004 and +.008 (fbank means
  .803 to .872). The gap to full rank is still .07 at r256 (8.4M trainable parameters). Full-rank
  runs differ by at most .004 across conditions.
- **Intonation.** Rank does not matter: every LoRA run is at .91-.93. Full rank is lower (fbank
  .907-.919, patch .880-.895) in all 8 runs. At least one full-rank run (patch, m) had its best dev score at the
  final step, so this may reflect training length or learning rate rather than a ceiling.
- **Emotion.** There is no rank trend (.575-.601 mean per rank). Full rank is ahead by 2-5 points
  but varies by .035-.053 across conditions. One test set of 820 clips has a standard error of
  about .017 on accuracy, so single differences under about .03 are not reliable.
- **Speaker ID.** Scores rise steadily with rank (.743 to .781 fbank, .746 to .779 patch) and meet
  full rank (.790 / .783) at r256. Head only splits the front ends: patch reaches .723, while fbank
  peaks at .51 on dev at step 1500 and then overfits.

## Training and data findings

- **Deep random stacks collapse.** By block 16 of a 16-layer random encoder, frames of an utterance
  are about 99% identical (cosine), and phoneme training stayed at chance. Hence the shallow, wide
  d1024_L4 (README, encoder sizes).
- **LoRA scale.** With alpha = r, the r256 SSL runs diverged by step 2k. The rank-stabilised scale
  4 / sqrt(r) (rsLoRA) is used throughout.
- **Learning rate.** At 1e-3, many emotion and intonation runs broke down right after warmup, so the
  final utterance-level sweeps use 3e-4. Phoneme trains smoothly at 1e-3.
- **Pitch.** Without pitch input, intonation stayed near chance (.27-.35). The pitch branch
  (log-F0 and voicing, 15k parameters) is used for intonation and emotion.
- **Speaker-ID dev set.** Taken from the training chapters, dev reached F1 1.0 by step 1500 and
  could not select checkpoints. Dev now comes from the held-out chapter, and dev and test agree
  within about .02.

## Deviations from the proposal

| Proposal | Phase 1 |
|---|---|
| IPAPack++, Buckeye, L2-ARCTIC, TIMIT | LibriSpeech train-clean-100 (phoneme, intonation, speaker ID) and CREMA-D (emotion); English only |
| CTC phoneme recognition (PER, PFER) over IPA | classification of force-aligned phone segments, 39 ARPAbet, macro-F1 |
| ranks 8-64 ("5-20% of parameters") | ranks 8-256; on the attention projections of 4 blocks this is 0.26-8.2% of the encoder |
| phoneme only, plus articulatory-feature heads | phoneme, intonation, emotion and speaker ID, to separate phonetic from other information; the place / manner / voicing task is built (`tasks/place_manner`) but not run |
| baselines: full-rank scratch, random projection, pre-trained POWSM | full rank and head only (random projection) from the same W0; published reference points instead of POWSM |

## Limitations

- **One seed.** Every number comes from one W0 and one training run; GPU kernels are also not
  bitwise deterministic.
- **Small test sets.** Emotion and speaker ID differences of a few points are within noise.
- **Not like-for-like with published systems.** The comparisons with pre-trained systems differ in
  pre-training, and for phoneme and emotion also in metric, labels or split (see the reference
  table). A like-for-like comparison would run pre-trained encoders through this pipeline.

## Next: interpretability analysis

Following the proposal (section 3.3, phases 3-4):

1. **Class-wise F1 by phonetic class.** Group phones by manner (vowels, plosives, fricatives,
   affricates, nasals, liquids and glides), place and voicing, and track each class across rank,
   head only and full rank. This asks which classes need more rank, for example vowels against
   plosives.
2. **Articulatory confusion analysis.** Measure what share of errors stays within a natural class,
   and the articulatory-feature distance of errors against chance (a PFER-like measure). Compute it
   from the saved test confusion matrices.
3. **Geometry of the learned updates.** Take the SVD of each block's and projection's update, for
   LoRA (dW = BA) and full rank (dW = W - W0). Report spectra, effective rank, update norm relative
   to W0 and early-against-late blocks. Then measure subspace overlap across ranks, conditions and
   tasks: is the full-rank update itself low-rank, and do tasks use different directions of the same
   W0?
4. **Layer-wise probes.** Linear probes for phone, speaker, emotion and intonation on each block of
   the head-only, LoRA and full-rank models, plus similarity to W0. This needs GPU forward passes.

Items 1-3 run on CPU from the saved `results.json` and `best.pt` files; item 4 needs GPU sessions.
