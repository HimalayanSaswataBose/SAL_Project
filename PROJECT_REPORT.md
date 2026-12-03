# Parameter Redundancy in Phonetic Representation: Low-Rank Training of a Frozen Random Conformer

**Vamsi Krishna Vutla (2026701003), Saswata Bose (2023114004)**
Speech Analysis and Linguistics, IIIT Hyderabad. Instructor: Chiranjeevi Yarra.
Code: <https://github.com/HimalayanSaswataBose/SAL_Project> \
Weights (every run's checkpoint, branch `phase_2`): <https://huggingface.co/datasets/SaswataBose/SAL_Project/tree/phase_2>

Final report, 2 November 2026. Code, run layout and reproduction: [README.md](README.md). Detailed
phase reports: [PHASE-1_FINDINGS.md](PHASE-1_FINDINGS.md) (training) and
[PHASE-2_FINDINGS.md](PHASE-2_FINDINGS.md) (interpretability).

---

## Abstract

Speech foundation models train hundreds of millions of parameters on tens of thousands of hours of
audio. This project asks how many trainable parameters are actually needed to map speech onto phonetic
categories.

**Setup.** We build a 102M-parameter Conformer encoder, initialise it at random and freeze it (W0).
Per task we train only low-rank adapters (LoRA, rank 8 to 256, 0.26% to 8.2% of the encoder's
parameters) and a small MLP decoder. We compare this with two baselines from the same W0:
- **full rank:** every encoder weight trains;
- **head only:** only the decoder trains on the frozen encoder.

The comparison covers:
- four tasks: phoneme identification on LibriSpeech, phrase-final intonation, emotion on CREMA-D,
  and speaker identification;
- two input front ends;
- four training conditions: with or without masked-reconstruction self-supervision and VICReg.

That is 232 training runs in total.

**Results.**
- **Phoneme:** training 0.26% of the encoder recovers 85% of the full-rank macro-F1 (.803 against
  .944), and 8.2% recovers 92%. The proposal expected 80% from 20%. Head only reaches 61-65%.
- **Other tasks:** rank matters only for phoneme. Intonation saturates at rank 8 and beats full rank.
  Emotion saturates at 94-95% of full rank, and speaker ID reaches 99% at rank 256.

**Interpretability.** We used confusion analysis, Integrated Gradients with three baselines,
Grad-CAM, occlusion, t-SNE and targeted probes.
- **Errors follow phonetics:** 55-62% of phoneme errors keep the true manner of articulation, where
  chance would give 23%.
- **Cues:** every model reads the textbook acoustic cues, namely formants for vowels, frication for
  sibilants, murmur for nasals and bursts for stops.
- **Encoder organisation:** a low-rank encoder organises phones by manner and leaves fine distinctions
  to the decoder. A fully trained encoder separates the 39 phones itself.
- **Data ceilings:** the remaining ceilings on emotion and speaker ID come from the data, not from
  model capacity: new actors and new recording sessions. For speaker ID the models carry identity
  largely in the long-term average spectrum. Matching that spectrum to the speaker's training
  sessions (an oracle diagnosis) lifts LoRA r256 and full rank from .82 to .93-.96. Five enrolment
  utterances from the new session lift every model to .98-.997.

---

## Contents

1. [Introduction and goal](#1-introduction-and-goal)
2. [Literature review and gaps](#2-literature-review-and-gaps)
3. [Datasets](#3-datasets)
4. [Methodology: models and experiments](#4-methodology-models-and-experiments)
5. [Results](#5-results)
6. [Discussion](#6-discussion)
7. [Deviations from the proposal](#7-deviations-from-the-proposal)
8. [Limitations](#8-limitations)
9. [Conclusion](#9-conclusion)
10. [Future work](#10-future-work)
11. [References](#references)
12. [Appendices](#appendix-a-test-macro-f1-of-every-run)

---

## 1 Introduction and goal

### 1.1 Motivation

Whisper, wav2vec 2.0, HuBERT, WavLM and the phonetic foundation models POWSM and ZIPA all learn
speech representations by updating every parameter of large networks on very large corpora (Radford
et al., 2023; Baevski et al., 2020; Hsu et al., 2021; Chen et al., 2022; Li et al., 2026; Zhu et al.,
2025). In NLP and vision, a well-known line of work shows that the effective number of degrees of
freedom a task needs is much smaller than the parameter count:
- the intrinsic dimension of fine-tuning (Li et al., 2018; Aghajanyan et al., 2021);
- trainable sparse subnetworks (Frankle and Carbin, 2019);
- subnetworks hidden inside random networks (Ramanujan et al., 2020);
- networks in which only the BatchNorm parameters train (Frankle et al., 2021).

LoRA exploits this low intrinsic rank for fine-tuning (Hu et al., 2022). Speech has seen little of
this work, especially in the extreme case where the base network has never seen speech at all.

### 1.2 Goal and research questions

**Goal.** Measure how much of a speech encoder must be trained to map acoustics onto phonetic
categories, and characterise what the minimally trained models learn. The approach is to freeze a
randomly initialised ~100M Conformer and train only a low-rank subspace of it.

The proposal posed three questions (RQ1-RQ3). The project added two (RQ4-RQ5) to put the phonetic
result in context.

| | Question | Where answered |
|---|---|---|
| RQ1 | **Linguistic property induction.** Which articulatory and phonetic properties (voicing, manner, place, formants, bursts) are captured when only a low-rank subspace trains? | §5.5, §5.6, §6.1 |
| RQ2 | **Parameter redundancy threshold.** How do phoneme F1 and an articulatory feature error scale with LoRA rank, between a decoder-only probe and full-rank training? | §5.1, §5.5 |
| RQ3 | **Phonetic class sensitivity.** Do vowels need different capacity from consonants such as plosives and fricatives? | §5.5, §6.2 |
| RQ4 | **Task dependence** (added). Is the redundancy specific to phonetic information, or does it hold for prosody (intonation), paralinguistics (emotion) and speaker identity? | §5.1, §6.4 |
| RQ5 | **Input evidence** (added). What in the input does each model use to make its prediction, and does that change with rank? | §5.6-§5.8 |

### 1.3 Contributions

1. **A controlled capacity sweep on a single random base.** 232 runs share one frozen W0 (seed 0):
   four tasks, two front ends, head only, six LoRA ranks, full rank, and four training conditions.
   The trainable fraction is the only variable along the rank axis.
2. **Evidence of extreme redundancy for phonetic categorisation.** 0.26% of the encoder recovers 85%
   of full-rank phoneme macro-F1. The other tasks saturate at the smallest rank or come within 1-6
   points of full rank.
3. **A phonetic account of what rank buys.**
   - The random encoder already keeps voicing and manner in its errors. Low rank strengthens manner,
     and full rank adds place.
   - In representation space, LoRA's encoder forms a manner-ordered continuum, while full rank's
     forms phone clusters.
4. **Input attribution for every task.** The attributions are checked for completeness under three
   baselines, and they show that the models use established acoustic cues.
5. **A diagnosis of the speaker-ID ceiling.** It is a recording-session shift carried in the
   long-term spectrum. This is shown by pause removal, session statistics, prototype probes and
   spectrum swaps.
6. **A method note.** Integrated Gradients' default all-zero baseline is degenerate for a zero-bias
   random encoder with LayerNorm. Silence or blur baselines restore completeness.

---

## 2 Literature review and gaps

### 2.1 Speech foundation models and phone recognition

- **Self-supervised encoders.** wav2vec 2.0 (Baevski et al., 2020), HuBERT (Hsu et al., 2021) and
  WavLM (Chen et al., 2022) are pre-trained on 960 h to 94k h of unlabelled speech. Their frozen
  features with light task heads define the SUPERB benchmark (Yang et al., 2021). On SUPERB phoneme
  recognition (LibriSpeech, CTC, frozen encoder plus a linear head), WavLM Large reaches 3.06% PER
  and SPEAR-s Large 2.6% (Yang et al., 2026).
- **Supervised and phonetic models.** Whisper (Radford et al., 2023) is supervised on 680k h.
  Phonetic foundation models train full architectures on multilingual IPA transcriptions:
  - ZIPA (Zhu et al., 2025) with the 17k-hour IPAPack++ corpus;
  - POWSM (Li et al., 2026), a Whisper-style model trained jointly for phone recognition and
    related tasks.
- **What they share.** Every one of these systems updates all of its parameters and depends on
  large-scale pre-training. None asks how much of that capacity the phonetic mapping itself
  requires.

### 2.2 Intrinsic dimensionality, lottery tickets and random networks

- **Intrinsic dimension.** Li et al. (2018) define the intrinsic dimension of a task as the smallest
  random subspace of parameter space in which training reaches 90% of full performance; for many
  tasks it is orders of magnitude below the parameter count. Aghajanyan et al. (2021) show that
  fine-tuning a pre-trained language model has a very low intrinsic dimension, and that the
  dimension falls as pre-training improves.
- **Lottery tickets.** Frankle and Carbin (2019) find sparse subnetworks that train to full accuracy
  from their original initialisation. In speech, PARP (Lai et al., 2021) and the Audio Lottery
  (Ding et al., 2022) prune pre-trained or end-to-end ASR models heavily without loss.
- **Random networks.** Ramanujan et al. (2020) find subnetworks of untrained random networks that
  perform well with no weight training at all. Frankle et al. (2021) show that training only
  BatchNorm's affine parameters on a random CNN gives non-trivial accuracy.
- **Random features.** Randomly connected models with a trained readout are an old idea:
  - echo state networks and reservoir computing (Jaeger, 2001);
  - extreme learning machines (Huang et al., 2006);
  - random kitchen sinks (Rahimi and Recht, 2007);
  - random-weight convolutional features (Saxe et al., 2011).

  In audio, randomly weighted CNNs with a trained classifier are surprisingly strong baselines for
  music classification (Pons and Serra, 2019).

### 2.3 Parameter-efficient and low-rank training

- **LoRA and variants.** LoRA (Hu et al., 2022) adds a trainable low-rank update BA to frozen
  weights. rsLoRA (Kalajdzievski, 2023) shows that the standard α/r scale makes high ranks learn
  too slowly and replaces it with α/√r. DoRA (Liu et al., 2024) and VeRA (Kopiczko et al., 2024)
  refine the parameterisation. VeRA notably trains only scaling vectors around frozen random
  matrices.
- **In speech.** Parameter-efficient tuning of self-supervised models covers adapters, prefix tuning
  and LoRA (Z.-C. Chen et al., 2022; Peng et al., 2023). All of these methods assume a pre-trained base.
- **Low rank from scratch.** Training a model from scratch with low-rank updates is studied mainly
  for LLM pre-training efficiency:
  - ReLoRA (Lialin et al., 2024) needs a full-rank warm start and periodic merging to approach
    full-rank pre-training;
  - GaLore (Zhao et al., 2024) projects gradients rather than weights.

  In neither is a fixed random base the object of study.

### 2.4 Phonetic analysis and interpretability of speech models

- **Probing.** Belinkov and Glass (2017) probe end-to-end ASR layers for phone information. Pasad et
  al. (2021, 2023) trace phonetic, word and semantic content across the layers of self-supervised
  models. Choi et al. (2024) show that self-supervised representations are more phonetic than
  semantic.
- **Articulatory distance.** PanPhon (Mortensen et al., 2016) maps IPA segments onto 24
  articulatory features and gives the distance used in phonetic feature error rates.
- **Input attribution.**
  - Integrated Gradients (Sundararajan et al., 2017): its completeness axiom makes the attributions
    sum to the change in output from a baseline input, and the choice of baseline matters (Sturmfels
    et al., 2020).
  - Grad-CAM (Selvaraju et al., 2017): localises class evidence in convolutional feature maps.
  - Occlusion (Zeiler and Fergus, 2014): measures the effect of removing input regions.
- **Classic acoustic phonetics.** Stevens (1998) gives the cues a phonetically sensible model
  should use: formants F1/F2 for vowels, high-frequency frication for sibilants, low-frequency
  murmur for nasals, and burst plus closure for stops.

### 2.5 Paralinguistic and speaker tasks

- **Emotion.** Speech emotion recognition is benchmarked on CREMA-D (Cao et al., 2014) in EMO-SUPERB
  (Wu et al., 2024) and EmoBox (Ma et al., 2024). Acoustic studies find that arousal (activation) is
  carried more reliably by the voice than valence (Banse and Scherer, 1996; Scherer, 2003).
- **Speaker identity.** Speaker identity is classically sensitive to the recording channel, which is
  why cepstral mean normalisation exists (Furui, 1981). Modern speaker embeddings use angular-margin
  losses (Deng et al., 2019; Desplanques et al., 2020).

### 2.6 Gaps addressed

| Gap in the literature | How this project addresses it |
|---|---|
| Intrinsic-dimension and LoRA results are measured on top of **pre-trained** bases; how far a low-rank update can take a **random, never-trained** speech encoder is largely unexplored. | LoRA on a frozen random Conformer, ranks 8-256, against full-rank training and a decoder-only probe from the **same** W0 (§5.1). |
| Random-weight audio studies (reservoirs, random CNNs) train only a **readout**; they do not measure how much a small trainable subspace recovers relative to full training of the same architecture. | The head-only, LoRA and full-rank models form one capacity axis on one architecture (§5.1, Figure 5). |
| Phonetic analyses target **pre-trained** self-supervised models; which phonetic distinctions need **capacity** in a model trained from scratch is unknown. | Confusion structure by manner, place and voicing against chance, PanPhon distances, per-class F1 and t-SNE across the capacity axis (§5.5, §5.8). |
| Capacity studies in speech look at **one task**; whether redundancy differs across **phonetic, prosodic, paralinguistic and speaker** information is open. | Four tasks on the same W0 and the same sweep (§5.1, §6.4). |
| Attribution studies rarely check that their attributions are **faithful** for the model at hand. | Integrated Gradients completeness checked under three baselines; the default baseline turns out to be degenerate for this encoder (§5.6.1). |

---

## 3 Datasets

### 3.1 Corpora

| Corpus | Use | Size used | Source |
|---|---|---|---|
| LibriSpeech (Panayotov et al., 2015) train-clean-100 / dev-clean / test-clean | phoneme, intonation, speaker ID | about 100 h / 5.4 h / 5.4 h of read English audiobooks; 251 / 40 / 40 speakers | audio from the LibriSpeech shards of IPAPack++ (`anyspeech/ipapack_plus_2`, the proposal's primary corpus), 7.2 GB in 6 archives |
| Montreal Forced Aligner alignments of LibriSpeech (McAuliffe et al., 2017) | phone boundaries; pause detection | 39 ARPAbet phones + silence, 10 ms resolution | `anyspeech/librispeech_MFA_alignments` |
| CREMA-D (Cao et al., 2014) | emotion | 7,440 clips, 91 actors (48 male, 43 female), 12 sentences, 6 emotions | `confit/cremad` single archive, checked against the official repository's checksums |

Every file was verified against its published checksum. Two CREMA-D clips are excluded: one has no
audio, and the mirror's copy of the other differs from the official checksum (7,442 → 7,440 clips).
Archives are read in place, never extracted: the project file system allows 10,000 files.

### 3.2 Acoustic features

- **Log-mel filterbank:** Kaldi-compatible, 80 mel bins over 20-8000 Hz, 25 ms Povey window, 10 ms
  hop, pre-emphasis 0.97, no dither. Implemented in numpy and checked against torchaudio.
  Normalised with the mean and standard deviation of train-clean-100.
- **Pitch** (intonation and emotion only):
  - Praat autocorrelation F0 via Parselmouth (Boersma and Weenink; Jadoul et al., 2018), with a
    two-pass, speaker-adaptive range (De Looze and Hirst, 2008). The floor is 0.75 × q25; the
    ceiling is 1.5 × q75 for read speech and 2.0 × q75 for acted speech.
  - Two channels: log-F0 relative to the item's voiced mean (interpolated through unvoiced frames),
    and a voicing flag. Both are standardised with constants from the intonation training phrases.

### 3.3 Tasks and labels

| Task | Unit | Classes | Train / dev / test | Split rule |
|---|---|---|---|---|
| **Phoneme** | force-aligned phone segment (p10/p50/p90 duration 40/70/160 ms); the model sees the whole utterance | 39 ARPAbet (stress removed) | 3,528,037 / 193,644 / 189,327 | LibriSpeech's own splits: speaker-disjoint |
| **Intonation** | pause-delimited phrase (pause ≥ 150 ms), final 8 s at most | fall / level / rise | 102,757 / 5,229 / 5,494 | same speaker-disjoint splits; train is 67% fall, 10% level, 23% rise |
| **Emotion** | whole clip | anger, disgust, fear, happy, neutral, sad | 5,801 / 819 / 820 | by actor, sex-stratified: 5 male and 5 female actors each in dev and test |
| **Speaker ID** | utterance | 209 speakers | 15,465 / 1,045 / 4,180 | one chapter per speaker held out (a new recording session): 20 test and 5 dev utterances; train = the other chapters |
| Place / manner / voicing | phone segment | 7 manner, 9 place, 2 voicing | as phoneme | built and smoke-tested, not run (§7) |

**Phoneme imbalance.** Phones are heavily imbalanced: AH has 354k training segments, ZH 1,615.

**Intonation labels.** These are computed from F0, not annotated by hand. For each phrase:
1. a straight line is fitted to the log-F0 of the last 300 ms of voicing, which needs at least
   10 voiced frames;
2. the line's total movement is converted to semitones;
3. ≥ +1 st is a **rise** and ≤ −1 st a **fall** (about twice the glissando threshold over 300 ms),
   below 0.5 st in absolute value is **level**, and phrases in between are dropped as ambiguous.

The labels therefore describe the phrase-final pitch movement inside a known window, which §5.6.3
uses to check what the models attend to.

**Speaker-ID split.** It is built so that the test measures recognition in a recording session never
seen in training (Figure 1). Of the 251 train-clean-100 speakers, the 209 with at least two chapters
are used. The held-out chapter is the speaker's smallest one with at least 25 utterances. Each
speaker has about 16 minutes of training speech.

```mermaid
flowchart LR
    S["Speaker with 2 or more chapters<br/>209 of the 251 train-clean-100 speakers"] --> HC["One held-out chapter<br/>a recording session never seen in training"]
    S --> OC["All other chapters of the speaker"]
    HC --> TE["Test: 20 utterances"]
    HC --> DV["Dev: 5 utterances"]
    OC --> TR["Train: about 16 min of speech per speaker"]
```

*Figure 1. Speaker-ID split. An earlier version drew dev from the training chapters. It reached
macro-F1 1.0 within 1,500 steps and could not select checkpoints, so dev was moved to the held-out
chapter. Dev and test then agree within about .02.*

### 3.4 Leakage audit and normalisation

An automated audit (`python -m precompute.audit`, report in `data/reports/splits_audit.json`) checks:
- that no speaker or actor appears in more than one split;
- that no speaker-ID dev or test session appears in training;
- how much the class mix shifts between train and test (at most 1.3 points);
- that the samplers put 17-35 speakers in every batch, where storage order would give about 1.

All normalisation statistics come from training data only.

Shared text is not a leak here:
- 4 test-clean sentences also occur in train-clean-100, read by other speakers;
- CREMA-D actors all read the same 12 sentences, each sentence in every emotion.

Every comparison is within one dataset; there is no cross-corpus evaluation.

---

## 4 Methodology: models and experiments

### 4.1 Overview

```mermaid
flowchart LR
    subgraph DATA["1. Data"]
        D1["LibriSpeech 100 h<br/>IPAPack++ shards"]
        D2["MFA alignments<br/>39 ARPAbet phones"]
        D3["CREMA-D<br/>7,440 clips, 91 actors"]
    end
    subgraph PRE["2. Precompute, CPU"]
        P1["80-bin log-mel<br/>25 ms window, 10 ms hop"]
        P2["Praat F0 and voicing"]
        P3["Task tables, splits,<br/>leakage audit"]
    end
    subgraph TRAIN["3. One model per run, GPU"]
        M1["Frozen random<br/>Conformer W0"]
        M2["Trainable part:<br/>none, LoRA r8 to r256, or all"]
        M3["Pooling and<br/>MLP decoder"]
    end
    subgraph EVAL["4. Evaluate"]
        E1["Best-dev checkpoint<br/>test macro-F1"]
    end
    subgraph ANA["5. Analyse"]
        A1["Confusion structure"]
        A2["Attribution: IG,<br/>Grad-CAM, occlusion"]
        A3["Speaker-ID probes"]
        A4["t-SNE"]
    end
    D1 --> P1
    D1 --> P2
    D3 --> P1
    D3 --> P2
    D2 --> P3
    P1 --> P3
    P2 --> P3
    P3 --> M1
    M1 --> M2
    M2 --> M3
    M3 --> E1
    E1 --> A1
    E1 --> A2
    E1 --> A3
    E1 --> A4
```

*Figure 2. End-to-end pipeline. Precomputation runs once on CPU. Each training run builds the same W0
from the seed, trains its own adapters (or the full encoder) and decoder, and is analysed
afterwards.*

### 4.2 The encoder W0

**Architecture.** We use a Conformer (Gulati et al., 2020) of width d = 1024 with 4 blocks and 16
attention heads of 64 dimensions. Each block follows the paper's macaron layout:
1. a half-step feed-forward module (1024 → 4096 → 1024, SiLU);
2. multi-head self-attention;
3. a convolution module: pointwise convolution with GLU, depthwise convolution with kernel 31,
   normalisation, SiLU, pointwise convolution;
4. a second half-step feed-forward module;
5. a final LayerNorm.

Dropout is 0.1. Two changes make a frozen encoder a fixed function:
- **rotary position embeddings** (Su et al., 2021) replace Transformer-XL relative positions. They
  add no weights and allow fused attention kernels.
- **LayerNorm** replaces BatchNorm in the convolution module. BatchNorm's running statistics would
  keep changing during "frozen" training.

**Initialisation.** W0 is built deterministically from the seed:
- Xavier-uniform linear layers;
- Kaiming-normal convolutions;
- zero biases and unit LayerNorm.

A SHA-256 fingerprint of W0 is stored with every checkpoint. Checkpoints hold only the trainable
tensors.

```mermaid
flowchart TB
    IN["Input: 80 log-mel bins per 10 ms frame<br/>plus log-F0 and voicing for intonation and emotion"]
    subgraph FE["Front end: 10 ms frames to 40 ms frames of 1024 dims"]
        direction LR
        FB["fbank front end<br/>two 3x3 stride-2 convs, ReLU<br/>linear 256 x 19 to 1024<br/>5.57M params"]
        PA["patch front end, AST-style<br/>7 x 16 patches, strides 4 x 8<br/>9 patches per step, linear only<br/>4.78M params"]
    end
    PI["Pitch branch<br/>linear map of 7-frame windows, stride 4<br/>2 to 1024, 15,360 params"]
    ADD(("+"))
    subgraph ENC["Conformer, 4 blocks, d = 1024, 16 heads, rotary positions"]
        B1["Block 1"] --> B2["Block 2"] --> B3["Block 3"] --> B4["Block 4"]
    end
    subgraph POOL["Pooling"]
        direction LR
        SP["Segment mean<br/>frames centred inside the phone<br/>phoneme"]
        UP["Mean and std over time<br/>intonation, emotion, speaker ID"]
    end
    subgraph DEC["Decoder, always trained"]
        direction LR
        MLP["MLP 256, 256, GELU, dropout 0.1<br/>softmax over classes"]
        COS["MLP 256 then linear 256 embedding<br/>cosine classifier, AAM-softmax<br/>speaker ID"]
    end
    IN --> FB
    IN --> PA
    IN -.->|"pitch channels only"| PI
    FB --> ADD
    PA --> ADD
    PI -.-> ADD
    ADD --> B1
    B4 --> SP
    B4 --> UP
    SP --> MLP
    UP --> MLP
    UP --> COS
```

*Figure 3. Model architecture. A run uses one of the two front ends. The pitch branch is present
only for intonation and emotion. For one seed the four blocks of W0 are bit-identical under either
front end, so a front-end comparison isolates the front end.*

**Front ends.** Both front ends turn 10 ms frames into one 1024-dimensional frame per 40 ms, and both
give encoder frame j the receptive field of input frames 4j to 4j + 6. Frame lengths, segment readout
and reconstruction targets are therefore identical under either.
- **fbank:** a 4× convolutional subsampler, the Conformer default.
- **patch:** an AST-style linear patch embedding (Gong et al., 2021). Unlike AST, the 9 frequency
  patches of a time step are merged into one token, because per-patch tokens would make sequences 9×
  longer.
- **Blind spot:** the fbank front end's unpadded convolutions never read the top mel bin (79). This is
  verified in §5.6.1.

**Pitch branch.** Pitch enters through a separate frozen random branch added to the front end's
output. This keeps W0 identical with and without pitch, and pitch channels appended to the fbank
front end's input would never be read.

**Why 4 wide blocks.** Random deep stacks collapse:
- each random block averages frames over time, through near-uniform attention and a wide depthwise
  convolution;
- by block 16 of a 16-block, d = 512 encoder, the frames of an utterance are about 99% identical
  (cosine), and the first phoneme run on that encoder stayed at chance.

A linear probe on segment means from the last block of each frozen random encoder (dev macro-F1,
39 phones; the input filterbank alone gives .23) shows the trade-off:

| Encoder (about 100M parameters each) | d512_L16 | d768_L7 | d896_L5 | **d1024_L4** | d1152_L3 | d1408_L2 |
|---|---|---|---|---|---|---|
| Last-block probe F1 | .03 (collapsed) | .32 | .37 | **.38** | .40 | .42 |

d1024_L4 keeps most of the shallow encoders' information while leaving four blocks to adapt and
analyse.

```mermaid
flowchart LR
    X["block input x"] --> F1["Half-step FFN<br/>LayerNorm, 1024 to 4096,<br/>SiLU, 4096 to 1024"]
    F1 --> AT["Self-attention<br/>q, k, v, o each =<br/>frozen W0 + LoRA"]
    AT --> CV["Convolution module<br/>pointwise and GLU, depthwise k31,<br/>LayerNorm, SiLU, pointwise"]
    CV --> F2["Half-step FFN"]
    F2 --> LN["LayerNorm"]
    LN --> Y["block output"]
```

*Figure 4. One Conformer block. Each module is residual: the half-step FFNs add 0.5× their output,
and attention and convolution add their full output. LoRA adapts the four attention projections of
every block.*

### 4.3 Low-rank adaptation

Each adapted projection keeps its frozen random weight $W_0 \in \mathbb{R}^{1024 \times 1024}$ and adds
a trainable rank-$r$ update:

$$
h = W_0 x + \frac{\alpha}{r} B A x, \qquad A \in \mathbb{R}^{r \times 1024},\; B \in \mathbb{R}^{1024 \times r},\qquad \frac{\alpha}{r} = \frac{4}{\sqrt{r}} .
$$

- **Initialisation.** A is Kaiming-uniform and B is zero, so every adapted model starts exactly at
  W0.
- **Scale.** The scale is rank-stabilised (rsLoRA; Kalajdzievski, 2023): 1.41 at r8, 1 at r16, 0.25
  at r256. A pilot that used α = r (scale 1 at every rank) diverged at r256 by step 2k (§5.4).
- **Dropout.** LoRA dropout is 0.05 (0.1 for emotion).

```mermaid
flowchart LR
    X["x, 1024 dims"] --> W0["W0, 1024 x 1024<br/>random, frozen"]
    X --> A["A, r x 1024<br/>trainable, Kaiming init"]
    A --> B["B, 1024 x r<br/>trainable, zero init"]
    B --> S["scale 4 / sqrt r"]
    W0 --> SUM(("+"))
    S --> SUM
    SUM --> Y["projection output"]
```

*Figure 5. A LoRA-adapted attention projection.*

**Parameter count.** The targets are q, k, v and o in each of the 4 blocks, so LoRA trains
$4 \times 4 \times 2 \times 1024 \times r = 32{,}768\,r$ parameters, the same for both front ends.

| Model | Trainable encoder parameters | Share of the encoder (fbank 102.29M; patch 101.50M) |
|---|---|---|
| Head only | 0 | 0% |
| LoRA r8 | 0.26M | 0.26% |
| LoRA r16 | 0.52M | 0.51% |
| LoRA r32 | 1.05M | 1.03% |
| LoRA r64 | 2.10M | 2.05% |
| LoRA r128 | 4.19M | 4.10% |
| LoRA r256 | 8.39M | 8.20% |
| Full rank | 102.29M (fbank) / 101.50M (patch) | 100% |

On top of every model the decoder trains (§4.5). LoRA adapters can be merged into W0 after training
and add nothing at inference.

**Which LoRA rank corresponds to full rank?** There are two answers.
- **By expressiveness: r = 1024.** Every adapted matrix is 1024 × 1024, so at r = 1024 the update can
  be any update of that matrix.
- **By parameter count: no rank.** The attention projections hold only 16.78M of the encoder's 102.29M
  parameters (16.4%). The rest is the feed-forward modules (67.11M, 65.6%), the convolution's
  pointwise layers (12.58M, 12.3%), and the front end, depthwise convolution, norms and biases
  (5.82M).
  - Attention-only LoRA equals the parameters of the matrices it adapts at r = 512.
  - It would need r ≈ 3,122 to match full rank's 102.29M, beyond the maximum meaningful rank.
  - The proposal's "≤ 20% of parameters" corresponds to r ≈ 625.

### 4.4 Training modes (the capacity axis)

| Mode | What trains | Learning rate | Role |
|---|---|---|---|
| **Head only** | decoder only; W0 frozen | the task's LoRA rate | random-projection probe: the proposal's "random projection baseline", with the same MLP decoder as every other mode |
| **LoRA r** | adapters + decoder | 1e-3 phoneme; 3e-4 others | the object of study |
| **Full rank** | every encoder weight, starting from W0, + decoder | 3e-4 | the proposal's "full-rank scratch baseline" from the same initialisation |

### 4.5 Training conditions: auxiliary objectives

A frozen random encoder may represent its input poorly: it may smooth frames over time or collapse
dimensions. Two auxiliary losses test whether helping the encoder side matters. Each run uses one of
four conditions: base (**b**), +SSL (**m**), +VICReg (**v**) and both (**vm**). Head-only runs use b
only.

- **Masked reconstruction (SSL, condition m)**, in the style of Mockingjay and TERA (Liu et al.,
  2020; 2021):
  - a second encoder pass sees the clean batch with 15% of its 40 ms frames masked, in 120 ms spans
    set to the mean;
  - a small head (1024 → 256 → 320) predicts the four original log-mel frames behind each masked
    frame;
  - the loss is $\mathcal{L}_{\text{rec}} = \lVert \hat{X}_{\text{masked}} - X_{\text{masked}} \rVert_1$.

  The loss trains only the encoder's trainable weights and its own head, never the task decoder.
- **VICReg (condition v)** (Bardes et al., 2022) acts on the outputs of all four blocks:
  $$\mathcal{L}_{\text{VIC}} = \frac{1}{|L|}\sum_{l \in L}\Big[\tfrac{1}{d}\sum_{j}\max(0, \gamma - \sigma_j^{(l)}) + 0.04\cdot\tfrac{1}{d}\sum_{i \ne j} \big(C^{(l)}_{ij}\big)^2\Big],\quad \gamma = 0.5 .$$
  - The standard deviations $\sigma_j$ are taken over frames **centred per utterance**, so the term
    targets temporal collapse. Differences between utterances, such as speaker or channel, cannot
    satisfy it.
  - VICReg's invariance term would need two views of every input and is not used.

The total loss is the sum (Figure 6). Both auxiliary terms have weight 1.

```mermaid
flowchart LR
    BA["Training batch,<br/>augmented"] --> EP["Encoder pass"]
    EP --> PD["Pooling and decoder"]
    PD --> LT["Task loss"]
    EP --> VI["VICReg on blocks 1 to 4<br/>conditions v and vm"]
    CL["Same batch, clean,<br/>15 percent of frames masked"] --> EP2["Second encoder pass"]
    EP2 --> RE["Reconstruction head, L1<br/>conditions m and vm"]
    LT --> TOT(("sum"))
    VI --> TOT
    RE --> TOT
    TOT --> UP["AdamW step on the trainable part<br/>LoRA or all encoder weights, decoder, SSL head"]
```

*Figure 6. Training objective of one step.*

### 4.6 Task heads, losses and optimisation

| | Phoneme | Intonation | Emotion | Speaker ID |
|---|---|---|---|---|
| Pooling | mean of encoder frames centred inside the segment | mean + std | mean + std | mean + std |
| Decoder (trainable params) | MLP 1024-256-256-39 (0.338M) | MLP 2048-256-256-3 (0.591M) | MLP 2048-256-256-6 (0.592M) | 2048-256, 256-d linear embedding, cosine classifier (0.644M) |
| Loss | NLL weighted by class count^-0.5 | NLL (balanced batches) | label-smoothed NLL (0.1) | AAM-softmax, m = 0.2 rad, s = 30, margin warm-up 2k steps (Deng et al., 2019; Desplanques et al., 2020) |
| Batches | whole utterances, 24k padded frames | 8 phrases per class | 8 clips per class, 4 s crops | 32 speakers × 2 crops of 3 s |
| Augmentation (SpecAugment; Park et al., 2019) | 2 frequency masks | none (masks could hide the contour) | 2 frequency + 2 time masks | 2 frequency + 2 time masks |
| Pitch input | no | yes | yes | no |
| Steps / eval every / patience | 20k / 1k / 5 | 10k / 500 / 20 | 5k / 250 / 20 | 10k / 500 / 20 |

The step budget is fixed per task and identical across ranks, so ranks are compared at equal
compute. All four tasks share the same optimisation settings:
- AdamW with weight decay 0;
- 500 linear warm-up steps, then a cosine decay;
- gradient clipping at 5;
- bf16 autocast;
- the checkpoint with the best dev macro-F1 is kept and scored on test, with whole utterances at
  evaluation.

Every phoneme run reached 20k steps. Training ran on 12 GB NVIDIA RTX 3080 Ti GPUs of a Slurm
cluster, two LoRA runs per GPU and at most four GPUs at a time.

### 4.7 Experiment design

```mermaid
flowchart TB
    W0["One frozen random W0, seed 0"] --> T["4 tasks<br/>phoneme, intonation, emotion, speaker ID"]
    T --> FE["2 front ends<br/>fbank, patch"]
    FE --> H["Head only<br/>condition b<br/>8 runs"]
    FE --> L["LoRA r = 8, 16, 32, 64, 128, 256<br/>4 conditions each<br/>192 runs"]
    FE --> F["Full rank<br/>4 conditions<br/>32 runs"]
    H --> R["232 runs<br/>best-dev checkpoint, test macro-F1"]
    L --> R
    F --> R
    R --> AN["Phase 2: analysis of the trained models"]
```

*Figure 7. The 232-run sweep. Conditions: b = task loss only, m = + masked reconstruction, v =
+ VICReg, vm = both. One seed for everything; the variable along the capacity axis is the trainable
part only.*

### 4.8 Evaluation metrics

- **Macro-F1** on the test split, the primary metric for every task, chosen because classes are
  imbalanced. Accuracy is also reported for speaker ID (where test classes are balanced) and in the
  occlusion tests.
- **Phoneme segment error**, 1 − accuracy on aligned segments. This is how we restate our phoneme
  results next to published PERs; it is not a PER (§5.3).
- **PanPhon articulatory distance** (Mortensen et al., 2016): the fraction of the 24 distinctive
  features that differ between the true and the predicted phone.
  - It is computed for errors and compared with chance: each true phone's errors are spread over the
    other phones in proportion to how often the model predicts them.
  - Averaged over all tokens (0 for a correct token) it gives a **feature error per token**, the
    project's analogue of the proposal's phonetic feature error rate (PFER).
- **Error structure:** the share of errors that keep the true phone's manner, place or voicing,
  against chance. For emotion, the share keeping valence or arousal; for speaker ID, the share
  keeping sex.

### 4.9 Interpretability methods

```mermaid
flowchart TB
    R["232 trained runs"] --> CF["Confusion analysis, every run<br/>manner, place, voicing, PanPhon distance"]
    R --> SEL["40 models: head only, LoRA r8, r64, r256, full rank<br/>4 tasks x 2 front ends, condition b"]
    SEL --> VER["Rebuilt from W0 + best checkpoint,<br/>test F1 re-verified, max difference .0024"]
    VER --> IG["Integrated Gradients<br/>zero, silence and blur baselines"]
    VER --> GC["Grad-CAM at the front end"]
    VER --> OC["Occlusion: mel bands, pitch, segment,<br/>context, first or last 300 ms"]
    IG --> EX["Example figures:<br/>items all 10 models classify correctly"]
    GC --> EX
    R --> SPK["Speaker ID: pause test, 16 models<br/>session statistics, 58 runs<br/>prototype and spectrum-swap probe, 8 models"]
    R --> TS["t-SNE of train and test, 64 models<br/>with 10-nearest-neighbour accuracy"]
```

*Figure 8. Phase 2 analyses.*

**Integrated Gradients (IG)** (Sundararajan et al., 2017) attributes the predicted class's score
$f$ to each input cell (one 10 ms frame × one mel bin, plus the two pitch channels):

$$
\mathrm{IG}_i(x) = (x_i - x'_i)\int_0^1 \frac{\partial f\big(x' + \alpha (x - x')\big)}{\partial x_i}\, d\alpha,
\qquad \sum_i \mathrm{IG}_i(x) = f(x) - f(x') \;\; \text{(completeness)} .
$$

The integral is approximated with 64 midpoint steps, and the completeness gap
$|\sum_i \mathrm{IG}_i - (f(x) - f(x'))| / |f(x) - f(x')|$ is reported for every model. Three
baselines $x'$ answer three questions:
- **zero:** the training-mean input everywhere;
- **silence:** every frame set to the mean of the item's own quietest 10% of frames, with pitch
  unvoiced. It asks what each cell adds over the recording's background;
- **blur:** the input smoothed with a 100 ms × 8 mel-bin Gaussian (Sturmfels et al., 2020). It asks
  what fine structure adds over the slow envelope: formants, harmonics, bursts, pitch movements.

**Items analysed:**
- phoneme: 1,558 segments (40 per phone);
- intonation: 600 phrases (200 per class);
- emotion: all 820 clips;
- speaker ID: 836 utterances (4 per speaker).

**Grad-CAM** (Selvaraju et al., 2017) weights the front end's last time × frequency feature maps
$A^k$ by their mean gradient, keeps the positive part, and maps the result back to input frames and
mel bins:

$$
L = \mathrm{ReLU}\Big(\textstyle\sum_k \bar{g}_k A^k\Big), \qquad \bar{g}_k = \operatorname{mean}_{t,f} \partial f / \partial A^k_{t,f} .
$$

Its resolution is 40 ms × 19 frequency rows for fbank and 40 ms × 9 patches for patch, and it cannot
see the pitch channels.

**Occlusion** (Zeiler and Fergus, 2014) sets a region of the input to the mean and measures the
accuracy lost. The regions are mel bands, the pitch channels, the phone segment or its context, and
the first or final 300 ms.

**Speaker-ID probes.**
- **Pause test.** Each test utterance is scored four ways:
  - as is;
  - with pauses cut out (frames no MFA phone covers);
  - with the same number of frames cut from the speech instead, in random 200 ms blocks;
  - with pauses only.
- **Session statistics.** Per speaker, the held-out chapter is compared with the training chapters
  on:
  - the long-term average spectrum (LTAS: the mean normalised log-mel over all frames), with the
    shift measured as an RMS difference in z units;
  - energy floor, spectral tilt, median F0, speaking rate;
  - training minutes and number of chapters.

  These covariates are related to per-speaker recall across all 58 speaker-ID runs.
- **Prototype probe.** The same embeddings are classified against:
  - the trained class weights;
  - centroids of training-session utterances;
  - centroids of 5 enrolment utterances from the new session (its dev utterances).
- **Spectrum swap.** Each test utterance's LTAS is removed, replaced with the speaker's own
  training-session LTAS (an oracle), or replaced with another same-sex speaker's.

**t-SNE** (van der Maaten and Hinton, 2008). We embed two representations of the same sampled train
and test items: the pooled encoder output, which the decoder receives, and the decoder's last hidden
layer. Train and test are embedded together (PCA to 50 dimensions, then t-SNE), and each panel is
scored by the 10-nearest-neighbour accuracy of test items against training items in the original
space.

---

## 5 Results

### 5.1 Performance along the capacity axis

**Table 1. Test macro-F1, mean over the four conditions** (head only: condition b; full-rank
range across conditions in brackets).

| Task | Front end | Head only | LoRA r8 | r16 | r32 | r64 | r128 | r256 | Full rank |
|---|---|---|---|---|---|---|---|---|---|
| Phoneme | fbank | .573 | .803 | .830 | .849 | .860 | .864 | .872 | **.944** [.943-.945] |
| | patch | .609 | .803 | .829 | .844 | .854 | .860 | .867 | **.940** [.938-.942] |
| Intonation | fbank | .554 | .922 | .921 | .923 | .924 | **.927** | .925 | .913 [.907-.919] |
| | patch | .572 | .912 | .915 | .917 | .916 | **.922** | .916 | .890 [.880-.895] |
| Emotion | fbank | .528 | .591 | .575 | .598 | .598 | .593 | .601 | **.631** [.614-.649] |
| | patch | .499 | .589 | .587 | .581 | .585 | .591 | .584 | **.620** [.590-.643] |
| Speaker ID | fbank | .528 | .743 | .753 | .760 | .764 | .775 | .781 | **.790** [.782-.802] |
| | patch | .723 | .746 | .762 | .760 | .770 | .775 | .779 | **.783** [.782-.784] |

Every run's score is in Appendix A.

![Share of full-rank macro-F1 against the share of the encoder trained](analysis/results/phase2/figures/report/efficiency.png)

*Figure 9. Test macro-F1 as a percentage of full rank, against the percentage of encoder parameters
trained (log axis). The grey band marks the broken axis at 0 (head only). LoRA points are the mean
over the four conditions of LoRA / full rank (same condition); dotted segments join r256 to full
rank, with no runs in between. The star is the proposal's expectation.*

![Test macro-F1 against LoRA rank, one panel per task](analysis/results/phase2/figures/rank_all_tasks.png)

*Figure 10. Test macro-F1 against log2(LoRA rank).*
- Thick lines are LoRA means over the four conditions; thin lines are the individual conditions.
- Dashed lines are full rank, with a band for its range across conditions; dotted lines are head
  only.
- Vertical guides mark r = 512 (adapter parameters equal the attention matrices) and r = 1024 (the
  matrices' full rank).

**Findings.**
- **Phoneme is the only task limited by rank.**
  - Each rank doubling adds less: +.027, +.019, +.011, +.004, +.008 (fbank).
  - At r256 the gap to full rank is still .07; across all four conditions, full-rank runs differ by
    at most .004.
  - In shares of full rank: r8 (0.26% of the encoder) recovers 85%, r256 (8.2%) 92%, head only
    61-65%.
- **Intonation saturates at r8.** Every LoRA run scores .91-.93 and is *above* full rank (101-104%),
  in all 8 full-rank runs. One full-rank run had its best dev score at the final step, so longer
  training or another learning rate might close the gap.
- **Emotion is flat across ranks.** It sits at 91-95% of full rank. On an 820-clip test set the
  standard error of accuracy is about .017, so single differences below about .03 are not reliable.
- **Speaker ID rises steadily with rank.** It goes from .743 to .781 (fbank) and reaches 99% of full
  rank at r256.
- **Head only differs most across front ends.** Patch is far better than fbank on speaker ID (.723
  against .528; the fbank decoder overfits after step 1,500) and better on phoneme (.609 against
  .573).

### 5.2 Auxiliary objectives and front ends

- **Conditions change little.** Masked reconstruction and VICReg move phoneme results by at most
  .006 and speaker ID or intonation by at most .014 at r256. On emotion they move results by up to
  .05, within that task's noise. Neither auxiliary objective is needed for LoRA to train a random
  encoder: in a pilot (LoRA r16, phoneme), the adapters alone reduced block-4 frame similarity from
  the random encoder's .91 cosine to about .18.
- **Front ends tie once the encoder trains.** Under LoRA and full rank, fbank leads patch by at most
  .006 on phoneme and .023 on intonation (condition means), and emotion and speaker ID are mixed.

### 5.3 Published reference points

None of these is like-for-like. Every published encoder except SincNet was pre-trained (960 h to
about 5M h), while our W0 has never seen speech before task training. The comparison isolates the
effect of that pre-training only when metric, labels and split also match, so the mismatches are
listed in the table. In the "Ours" columns, the runs shown are the best on dev within each family,
not the best on test. Values are given as fbank; patch.

| Task | Published system | Encoder | Metric | Published | Ours: head only | Ours: best LoRA | Ours: full rank | Mismatch |
|---|---|---|---|---|---|---|---|---|
| Phoneme | WavLM Large, SUPERB PR (Chen et al., 2022) | 317M, frozen, 94k h pre-training | PER; ours: segment error | 3.06% | 40.2%; 36.6% | 13.2%; 13.6% | 6.1%; 6.3% | PER also counts insertions and deletions on unsegmented speech |
| Phoneme | SPEAR-s Large, SUPERB PR (Yang et al., 2026) | 327M, frozen | as above | 2.6% | as above | as above | as above | as above |
| Emotion | XLS-R 1B, EMO-SUPERB (Wu et al., 2024) | 965M, frozen | macro-F1 | .676 | .528; .499 | .621; .606 | .625; .643 | perceived labels; 5 folds |
| Emotion | DeCoAR 2.0, EMO-SUPERB | 90M, frozen, 960 h | macro-F1 | .646 | as above | as above | as above | as above |
| Emotion | HuBERT Base, EmoBox (Ma et al., 2024) | 95M, frozen | macro-F1 | .710 | as above | as above | as above | actors shared between train and test |
| Speaker ID | SincNet (Ravanelli and Bengio, 2018) | about 27M, trained, no pre-training | utterance accuracy | 99.04% | 56.4%; 76.5% | 82.7%; 82.2% | 84.1%; 82.4% | 2,484 speakers, random sentences; no session held out |

There is no published system for phrase-final fall / level / rise labels.

### 5.4 Design findings from the pilots

These came from pilot runs and shaped the final design (§4).

| Finding | Evidence | Consequence |
|---|---|---|
| Deep random stacks collapse | d512_L16: frame cosine about .99 by block 16, phoneme at chance; probe table in §4.2 | shallow and wide d1024_L4 |
| LoRA with α = r diverges at high rank | r256 SSL runs fell to a single predicted class (dev accuracy .10) by step 2k | rsLoRA scale 4/√r; r256 then healthy (dev F1 .725 at step 2k) |
| lr 1e-3 breaks utterance-level tasks | many emotion and intonation runs, mostly at r64 and above, returned to chance-level training loss right after warm-up | lr 3e-4 for intonation, emotion, speaker ID and full rank |
| Intonation is impossible without pitch | log-mel-only intonation stayed at macro-F1 .27-.35 (3 classes) | pitch branch for intonation and emotion |
| Early stopping at patience 5 cut emotion runs short | 9 of 12 runs stopped by step 2,000 of 5,000 | patience 20 for the utterance-level tasks |
| Speaker-ID dev from training sessions saturates | dev macro-F1 1.000 by step 1,500 while test was about .75 | dev from the held-out chapter |

### 5.5 Error structure (confusion analysis)

**Phoneme.** Each cell gives the observed share of errors, then the chance share. Values are means
over conditions for fbank; patch is within .02.

| Model | Errors keeping manner | Keeping place (consonants) | Keeping voicing (consonants) | PanPhon distance of errors | Feature error per token |
|---|---|---|---|---|---|
| Head only | .55 / .22 | .29 / .28 | .68 / .50 | .15 / .24 | .062 |
| LoRA r8 | .62 / .23 | .38 / .32 | .61 / .50 | .14 / .24 | .028 |
| LoRA r64 | .62 / .23 | .44 / .34 | .58 / .49 | .14 / .24 | .020 |
| LoRA r256 | .62 / .23 | .45 / .34 | .57 / .49 | .14 / .24 | .018 |
| Full rank | .59 / .24 | .53 / .35 | .54 / .50 | .14 / .24 | .009 |

- **The random encoder already separates voicing.** Head only's errors keep voicing in 68% of cases,
  but cross place at chance.
- **Rank buys place.** The share of errors keeping place rises from .29 (head only) to .53 (full
  rank).
- **Full rank's remaining errors are voicing pairs.** Its most frequent confusions are AH/IH (reduced
  vowels), D/T, T/D, D/N, Z/S, R/ER and S/Z. Only 54% of its errors keep voicing, about chance.
- **Errors stay articulatorily close** at every capacity (.14-.15 of the 24 features, against .24 by
  chance). The feature error per token falls by more than half from head only to r8 (.062 to .028),
  and by two thirds more from r8 to full rank (.009).

![Phoneme confusion matrices](analysis/results/phase2/figures/phoneme_confusion_fbank.png)

*Figure 11. Phoneme test recall (rows = true phone, columns = predicted), fbank: head only, LoRA r8,
LoRA r256, full rank. Phones are grouped by manner (stops, affricates, fricatives, nasals, liquids,
glides, vowels). Head only's errors fall in blocks along the diagonal: within stops, within
fricatives, and among vowels. By r256 the blocks have mostly emptied; what is left sits among the
vowels.*

![Phoneme F1 by manner class](analysis/results/phase2/figures/report/manner_f1.png)

*Figure 12. Phoneme F1 by manner of articulation, fbank (LoRA: mean of four conditions; patch is
within .01-.04).*
- **Vowels are the hardest class at every rank.** Liquids and fricatives are the easiest.
- **Share of full rank at r8 and r256:** stops 83% → 91%, affricates 83% → 91%, vowels 84% → 91%,
  nasals 84% → 93%, fricatives 87% → 94%, liquids 91% → 95%.

**Other tasks.**
- **Emotion.** Errors keep the true class's *arousal* more often than chance (.48-.59 against
  .40-.43), but its *valence* only at chance (.39-.43 against .41-.44). The confusions run along
  energy: anger with happy, sad with neutral. Recall is highest for anger and neutral (.73-.88) and
  lowest for disgust and fear (.36-.56).
- **Intonation.** Head only misses rises (recall .39-.44). Every LoRA rank reaches .96-.97 on fall
  and rise; level is hardest (.88).
- **Speaker ID.** 82-92% of errors pick a speaker of the true speaker's sex (chance 50%). Per-speaker
  recall is bimodal: the median speaker scores 1.0, and the bottom 10% score 0 (§5.7).

![Emotion confusion matrices](analysis/results/phase2/figures/emotion_confusion.png)

*Figure 13. Emotion test recall per model family and front end.*

<details>
<summary>Intonation confusion matrices (Figure 14)</summary>

![Intonation confusion matrices](analysis/results/phase2/figures/intonation_confusion.png)

*Figure 14. Intonation test recall per model family and front end.*

</details>

### 5.6 Input attribution: what the models use

#### 5.6.1 Validating the attributions

- **The models are the trained ones.** Every one of the 40 models was rebuilt from W0 and its
  checkpoint and rescored on its whole test split. All match their saved test macro-F1 within .0024.
- **A bin the model never reads gets no attribution.** IG on mel bin 79, which the fbank front end
  never reads, is exactly 0.0000 for every fbank model. Patch, which does read it, gives it .01-.05.
- **The zero baseline is degenerate for this encoder.** W0 has zero biases, so near the all-zero
  input every LayerNorm sees an almost-zero vector and switches on abruptly. More integration steps
  and Gauss-Legendre nodes did not help. The silence and blur baselines make IG complete for head
  only and LoRA.

**Median completeness gap per model:**

| Task | Zero: head + LoRA | Zero: full rank | Silence: head + LoRA | Silence: full rank | Blur: head + LoRA | Blur: full rank |
|---|---|---|---|---|---|---|
| Phoneme | .12-.28 | .007-.046 | .000-.004 | .000-.002 | .000-.002 | .000-.001 |
| Intonation | .20-1.25 | .07-.14 | .000-.005 | .07-.10 | .000-.002 | .07-.09 |
| Emotion | .21-.48 | .23-.25 | .000-.002 | .23 | .000-.001 | .06-.11 |
| Speaker ID | .18-.30 | .06 | .000-.001 | .01-.03 | .000 | .01-.03 |

Full rank keeps a moderate gap on intonation and emotion under every baseline, because its function
bends sharply along the integration path. Per item, profiles over input channels agree between the
silence and blur baselines (median Pearson .71-.98; patch phoneme and patch speaker ID .45-.83).
**Unless noted, numbers below use the blur baseline over every sampled item.**

**How to read the example figures (Figures 16-23).** Every example is an item that all ten models
(five per front end) classify correctly, and the title gives the correct and predicted labels. Each
figure has two columns on a shared time axis:
- **Top rows:** the waveform and a 4 ms-window spectrogram (0-8 kHz), with nothing drawn on them.
- **One row per model:** head only, LoRA r8, r64, r256, full rank. The left column is IG from the
  blur baseline, the right column Grad-CAM.
- **IG palette:** IG is signed, so it uses a diverging palette. Red cells raised the predicted
  class's score, blue cells lowered it, and white cells did not matter.
- **Grad-CAM palette:** Grad-CAM is non-negative, so it uses a sequential palette, from black (0) to
  bright.
- **Scaling:** each row is scaled to its own maximum (IG: its 99.5th percentile of |IG|). The rows
  show where a model looks, not how strongly one model relies on the input compared with another.

#### 5.6.2 Phoneme

**Where in time.** For each region, the table gives the density of |IG| per frame relative to an
even spread over the utterance, and the share of |IG| lying more than 300 ms away from the phone.
Values are fbank / patch.

| Model | Inside the phone | ≤ 50 ms away | 60-150 ms away | Share > 300 ms away |
|---|---|---|---|---|
| Head only | 9.7× / 7.9× | 3.7× / 3.5× | 2.1× / 2.2× | .63 / .65 |
| LoRA r8 | 12.5× / 13.0× | 7.3× / 7.3× | 2.8× / 2.6× | .54 / .54 |
| LoRA r64 | 11.6× / 12.1× | 7.4× / 7.3× | 3.0× / 2.8× | .54 / .54 |
| LoRA r256 | 11.6× / 12.1× | 7.5× / 7.4× | 3.1× / 2.9× | .54 / .54 |
| Full rank | 9.7× / 10.1× | 7.0× / 6.9× | 3.6× / 3.4× | .52 / .53 |

**Occlusion: accuracy on the sampled items.** Values are fbank / patch.

| Model | Intact | Phone removed (context only) | Context removed (phone only) |
|---|---|---|---|
| Head only | .61 / .64 | .07 / .10 | .11 / .16 |
| LoRA r8 | .81 / .80 | .13 / .13 | .14 / .12 |
| LoRA r256 | .86 / .87 | .18 / .16 | .22 / .19 |
| Full rank | .93 / .93 | .25 / .28 | .30 / .25 |

- **All models focus on the phone**, at 8-13× the average density.
- **Training doubles the weight on the immediate context.** Within 50 ms of the phone, LoRA and full
  rank give 7× the average density, head only 3.6×. They also lean less on context beyond 300 ms.
  Rank beyond r8 changes little.
- **Phone and context are used together.** Removing either one drops accuracy to 7-30%. Full rank
  names the right phone from its context alone a quarter of the time, against about 3% chance:
  coarticulation and phonotactics.
- **An earlier rank trend was an artifact.** Under the zero baseline, focus on the phone seemed to
  rise with rank (head 6.1×, LoRA 6.7-7.7×, full 9.2×). The faithful baselines do not confirm it.

**Where in frequency, inside the phone.** Each cell is the share of the segment's |IG| (±2 frames)
in one frequency region, over every sampled segment (fbank). The mel bins per region are
.20 / .14 / .19 / .22 / .25. The last column correlates the attribution profile with the segment's
own mean normalised log-mel.

| Group (n) | Model | < 500 Hz | 0.5-1 kHz | 1-2 kHz | 2-4 kHz | 4-8 kHz | Correlation with the segment's spectrum |
|---|---|---|---|---|---|---|---|
| Vowels (600) | head only | .20 | .20 | .23 | .20 | .17 | .64 |
| | LoRA r8 | .20 | .20 | .23 | .20 | .16 | .69 |
| | LoRA r256 | .20 | .20 | .24 | .20 | .15 | .69 |
| | full rank | .21 | .19 | .26 | .21 | .13 | .86 |
| Sibilants (158) | head only | .18 | .10 | .12 | .22 | .38 | .60 |
| | LoRA r8 | .20 | .12 | .13 | .20 | .35 | .47 |
| | full rank | .20 | .10 | .13 | .21 | .36 | .61 |
| Nasals (120) | head only | .24 | .13 | .18 | .25 | .20 | .36 |
| | full rank | .24 | .16 | .19 | .25 | .16 | .57 |
| Stops (240) | head only | .20 | .14 | .19 | .24 | .22 | −.20 |
| | full rank | .24 | .13 | .19 | .22 | .21 | −.18 |

- **Vowels:** the attribution follows the vowel's own formant structure (F1/F2, 300-1,500 Hz). The
  more the encoder trains, the more closely it does so: correlation .64 for head only, .69 for LoRA
  and .86 for full rank.
- **Sibilants:** 33-39% of the attribution lies above 4 kHz, where 25% of the bins are: the
  frication noise.
- **Nasals:** .23-.32 of the attribution lies below 500 Hz, where 20% of the bins are: the nasal
  murmur.
- **Stops:** the attribution is broadband, from the burst. The segment's spectrum is mostly closure,
  so the correlation is near zero or negative.
- **Robustness:** the silence baseline gives the same ordering of models. **Rank changes how much of
  the input is used and how cleanly, not which frequencies.**

![Frequency profile of IG inside the phone, by manner group, two baselines](analysis/results/phase2/figures/phoneme_segment_spectra_baselines_fbank.png)

*Figure 15. Frequency profile of |IG| inside the target phone (±2 frames), per phone group and
model, under the silence and blur baselines (fbank, every sampled segment).*

![/s/ example, fbank](analysis/results/phase2/figures/examples/phoneme_fbank_item1120_S_zoom.png)

*Figure 16. /s/ (6.98-7.13 s), fbank, zoomed to the phone ±0.4 s.*
- **Both methods:** every model's evidence sits on the frication noise at 4-8 kHz.
- **Grad-CAM:** the LoRA models show it as one blob. Full rank's Grad-CAM also lights up a stop burst
  at 7.42 s, a later sound in the same utterance.

![/s/ example, patch](analysis/results/phase2/figures/examples/phoneme_patch_item1120_S_zoom.png)

*Figure 17. The same /s/ with the patch front end. IG gives the same picture. Patch Grad-CAM is the
least reliable map: that front end is a single linear map with no nonlinearity, and its Grad-CAM
often marks silence where IG marks the phone (for example the /t/ burst). In general, Grad-CAM's
spectral profiles correlate only weakly with IG's (median Spearman .23).*

<details>
<summary>More phoneme examples: /t/ (burst and closure), /iy/ (high F2), /m/ (murmur), whole-utterance /s/ (Figures 18a-d)</summary>

![/t/ example, fbank](analysis/results/phase2/figures/examples/phoneme_fbank_item1202_T_zoom.png)

*Figure 18a. /t/: evidence on the release burst across frequencies and on the closure before it.*

![/iy/ example, fbank](analysis/results/phase2/figures/examples/phoneme_fbank_item0681_IY_zoom.png)

*Figure 18b. /iy/: evidence on the high second formant of a close front vowel.*

![/m/ example, fbank](analysis/results/phase2/figures/examples/phoneme_fbank_item0840_M_zoom.png)

*Figure 18c. /m/: evidence on the low-frequency nasal murmur.*

![/s/ whole utterance, fbank](analysis/results/phase2/figures/examples/phoneme_fbank_item1120_S_full.png)

*Figure 18d. /s/ in its whole utterance: attribution concentrates on and around the target phone.*

The same items with the patch front end are in `analysis/results/phase2/figures/examples/phoneme_patch_*`.

</details>

#### 5.6.3 Intonation

Values are for fbank. "Removed" columns give the accuracy after occluding that part of the input.

| Model | Accuracy | Pitch removed | Mel removed | Final 300 ms removed | First 300 ms removed | IG share in the final 300 ms (density) | IG on pitch channels |
|---|---|---|---|---|---|---|---|
| Head only | .60 | .33 | .36 | .42 | .56 | .13 (0.8×) | .13 |
| LoRA r8 | .94 | .33 | .77 | .35 | .93 | .39 (3.1×) | .27 |
| LoRA r256 | .94 | .33 | .78 | .37 | .93 | .39 (3.1×) | .28 |
| Full rank | .93 | .33 | .93 | .33 | .93 | .49 (4.1×) | .66 |

The trained models read the pitch contour inside the window from which the labels were computed.
- **Pitch is necessary.** Removing the two pitch channels drops every model to chance (.33).
- **The phrase end is necessary.** Removing the final 300 ms also drops every model to chance, while
  removing the first 300 ms changes nothing.
- **Full rank ignores the log-mel input.** Removing it costs nothing, and its Grad-CAM at the mel
  front end is zero for a quarter of the fbank items.
- **Patch** shows the same pattern; its LoRA models lose almost nothing without mel (.91-.93).

![Rising phrase](analysis/results/phase2/figures/examples/intonation_fbank_item0400_rise.png)

*Figure 19. A rising phrase (fbank). The trained models' IG concentrates on the phrase end.
Grad-CAM shows only the log-mel side of the evidence, because it cannot see the pitch channels.*

<details>
<summary>A falling phrase (Figure 20)</summary>

![Falling phrase](analysis/results/phase2/figures/examples/intonation_fbank_item0001_fall.png)

*Figure 20. A falling phrase (fbank).*

</details>

#### 5.6.4 Emotion

Values are for fbank; patch values are in brackets in the last column.

| Model | Accuracy | Pitch removed | Mel removed | IG on pitch channels | IG on low-energy frames relative to their share of frames |
|---|---|---|---|---|---|
| Head only | .54 | .39 | .22 | .16 | .61 (patch .58) |
| LoRA r8 | .60 | .38 | .29 | .20 | .45 (.46) |
| LoRA r256 | .61 | .40 | .28 | .22 | .44 (.44) |
| Full rank | .62 | .54 | .25 | .10 | .26 (.30) |

Low-energy frames are those in the bottom quarter of the clip's own energy range, 45% of frames on
average.
- **The spectrum carries most of the evidence**, and pitch adds to it. The evidence is spread across
  bands: no single 10-bin band matters.
- **The less the encoder trains, the more the model leans on silence.** CREMA-D's leading and
  trailing silences get .58-.61 of a proportional share of the attribution from head only, .42-.47
  from LoRA and .26-.30 from full rank.
- **Full rank concentrates on the speech in the middle of the clip.** It puts .85 of its attribution
  on the middle 60% and .03 on the first and last tenths. Head only puts .75 and .10.

![IG on low-energy frames relative to their share, per baseline](analysis/results/phase2/figures/low_energy_ratio_baselines.png)

*Figure 21. Attribution on low-energy frames relative to their share of frames, per task, model and
IG baseline. The silence baseline gives pauses almost no attribution by construction, so the
low-energy measures use the blur baseline.*

![Anger example](analysis/results/phase2/figures/examples/emotion_fbank_item0000_ANG.png)

*Figure 22. An anger clip (fbank), with all models correct.*

<details>
<summary>A sad clip (Figure 22b)</summary>

![Sad example](analysis/results/phase2/figures/examples/emotion_fbank_item0682_SAD.png)

*Figure 22b. A sad clip (fbank).*

</details>

#### 5.6.5 Speaker ID

**Accuracy lost when one mel band is set to the mean (fbank):**

| Model | 42-279 Hz | 310-632 | 674-1112 | 1169-1765 | 1842-2652 | 2757-3860 | 4002-5502 | 5696-7736 |
|---|---|---|---|---|---|---|---|---|
| Head only | .32 | .09 | .01 | .05 | .04 | .17 | .14 | .27 |
| LoRA r8 | .15 | .03 | .01 | .02 | .00 | .04 | .06 | .09 |
| LoRA r256 | .06 | .02 | .00 | .01 | .01 | .02 | .02 | .03 |
| Full rank | .06 | .03 | −.01 | .00 | .00 | .01 | .01 | .03 |

- **The evidence sits at the edges of the spectrum.** It lies in the lowest band (F0 and nasal
  resonances) and the highest bands (fine vocal-tract and fricative detail), which are classic
  speaker cues.
- **Higher capacity spreads the evidence.** No single band then matters much.
- **IG has the same U shape.** Full rank puts .26 below 500 Hz and .26 in 4-8 kHz.

![Speaker ID band occlusion](analysis/results/phase2/figures/speaker_id_occlusion_bands.png)

*Figure 23. Speaker ID: accuracy lost when each mel band is set to the mean, per model and front
end.*

<details>
<summary>A speaker-ID example (Figure 23b)</summary>

![Speaker example](analysis/results/phase2/figures/examples/speaker_id_fbank_item0004_1069.png)

*Figure 23b. A test utterance of speaker 1069 (fbank), with all models correct.*

</details>

### 5.7 Speaker ID: why it stops at about .8

The speaker-ID test set comes from a recording session never seen in training (Figure 1). Every
model fails completely on some speakers. We traced the cause in four steps.

**1. Pauses are not the cause.** Accuracy on 4,180 test utterances (chance .005), fbank / patch:

| Model | As is | Pauses removed | Same amount of speech removed | Pauses only |
|---|---|---|---|---|
| Head only | .565 / .766 | .557 / .729 | .551 / .756 | .064 / .076 |
| LoRA r8 | .791 / .793 | .783 / .797 | .787 / .788 | .083 / .078 |
| LoRA r64 | .809 / .811 | .815 / .812 | .801 / .806 | .101 / .075 |
| LoRA r256 | .827 / .821 | .828 / .820 | .819 / .816 | .105 / .085 |
| Full rank | .821 / .822 | .811 / .818 | .821 / .821 | .226 / .093 |

- **Pauses carry some identity.** With pauses alone, models name the speaker 13-47× more often than
  chance.
- **The models do not depend on pauses.** Cutting them out changes accuracy by −.010 to +.006, about
  as much as cutting the same amount of speech. The exception is patch head only.
- **Pauses do not explain the failures.** The 19-42 speakers each model never recognises stay
  unrecognised without pauses (recall ≤ .02).

![Pause test](analysis/results/phase2/figures/speaker_pause_test.png)

*Figure 24. Speaker-ID accuracy as is, with pauses removed, with the same amount of speech removed,
and with pauses only.*

**2. The failures are systematic and come from the session.**
- **Within a known session, identification is solved.** Under the earlier same-session dev split,
  all 48 runs scored dev macro-F1 1.000 and .72-.77 on the held-out chapter.
- **Which speakers fail barely depends on the model.** Per-speaker recall correlates at .90 between
  runs (median) across all 58 runs. 135 speakers average at least .95; 9 fail in every run and 24 in
  at least half.
- **A failing speaker is read as one specific other person.** Their test utterances mostly go to one
  wrong speaker (80% median for LoRA r256 and full rank). Most runs pick the same wrong speaker (71%
  of runs, median), usually of the same sex.

**What predicts failure?** We compared the speakers who fail in at least half the runs with the
others:

| Covariate (held-out chapter against training chapters) | AUC (failing higher) | Median, failing | Median, others | Spearman with mean recall |
|---|---|---|---|---|
| Long-term spectrum shift (RMS, z units) | **.86** | .31 | .13 | −.60 |
| Energy-floor shift | .82 | .49 | .13 | −.44 |
| Spectral-tilt shift | .81 | .28 | .09 | −.37 |
| F0 shift (semitones) | .75 | 1.1 | 0.6 | −.27 |
| Speaking-rate change | .55 | | | −.07 |
| Number of training chapters | .49 | | | .10 |
| Training minutes | .42 | | | .05 |

**Recall by quartile of the long-term spectrum shift:**

| Quartile | Mean recall | Failing speakers |
|---|---|---|
| Q1 (.03-.10) | .98 | 0 / 53 |
| Q2 (.10-.15) | .95 | 2 / 52 |
| Q3 (.15-.22) | .76 | 5 / 52 |
| Q4 (.22-1.08) | .53 | 17 / 52 |

The amount of training speech does not matter; how different the new recording is does. Test
chapters from a book the speaker also read in training shift less (.13 against .19) and score
higher (.86 against .71 mean recall).

A classifier with no model at all, assigning each test utterance to the speaker whose
training-session LTAS is nearest, scores .41 (85× chance). Its per-speaker recall correlates .70
with the models', and it scores .04 on the failing speakers.

![Session shift against recall](analysis/results/phase2/figures/speaker_session_shift.png)

*Figure 25. Per-speaker recall on the held-out chapter against the session shift (long-term
spectrum, F0, energy floor, training minutes).*

**3. The embeddings separate speakers in the new session, but in the wrong place.** Test accuracy
with the same embeddings and three kinds of speaker prototype (fbank / patch):

| Model | Trained class weights | Centroid of 20 training-session utterances | Centroid of 5 utterances from the new session |
|---|---|---|---|
| Head only | .565 / .766 | .709 / .765 | .980 / .991 |
| LoRA r8 | .791 / .793 | .802 / .789 | .994 / .994 |
| LoRA r256 | .827 / .821 | .832 / .823 | .996 / .997 |
| Full rank | .821 / .822 | .820 / .822 | .982 / .983 |

A failing speaker's test utterances are as tightly clustered as anyone's: their cosine to their own
test centroid is .93-.96. That cluster sits far from the speaker's training-session centroid (cosine
.09-.58, against .89-.99 for the others): a coherent, displaced voice, not noise.

**4. Swapping the long-term spectrum shows it is the cause.** Each test utterance's per-bin mean
over time was replaced, leaving the frame-to-frame structure alone (fbank / patch):

| Model | As is | Own LTAS removed | Speaker's training-session LTAS (oracle) | Another same-sex speaker's LTAS | ...predicted as that speaker |
|---|---|---|---|---|---|
| Head only | .565 / .766 | .012 / .034 | .818 / .971 | .010 / .002 | .57 / .90 |
| LoRA r8 | .791 / .793 | .198 / .103 | .923 / .955 | .052 / .016 | .51 / .75 |
| LoRA r256 | .827 / .821 | .313 / .156 | .928 / .961 | .100 / .028 | .45 / .73 |
| Full rank | .821 / .822 | .242 / .161 | .934 / .948 | .082 / .040 | .47 / .65 |

- **Identity lives mostly in the long-term spectrum.** Without it, an utterance is almost
  unidentifiable (.01-.31).
- **Matching the spectrum restores accuracy.** Giving the held-out session the speaker's
  training-session spectrum lifts LoRA and full rank to .92-.96. Failing speakers go from .00-.11
  recall to .51-.87.
- **Another speaker's spectrum carries that speaker's identity.** It turns 45-90% of utterances into
  that speaker.

![Prototypes and spectrum swaps](analysis/results/phase2/figures/speaker_prototypes_and_spectrum.png)

*Figure 26. Left: the same embeddings classified with three kinds of prototype. Right: test accuracy
after removing or swapping the long-term average spectrum.*

```mermaid
flowchart LR
    A["New recording session<br/>held-out chapter"] --> B["Long-term spectrum shifts<br/>microphone, room, gain, noise floor"]
    B --> C["The speaker's embeddings move together<br/>and stay tightly clustered"]
    C --> D["The nearest trained prototype<br/>is another speaker"]
    D --> E["The speaker fails:<br/>recall near 0, errors to one wrong speaker"]
    B -.->|"oracle spectrum match: .93-.96"| G["Recovered"]
    C -.->|"5 enrolment utterances: .98-.997"| G
```

*Figure 27. The speaker-ID failure mechanism and the two interventions that remove it.*

**Conclusion of the speaker analysis.** Speaker ID on this split measures cross-session robustness.
- **Rank cannot fix it.** Every model, the frozen random encoder included, learns identity largely as
  a long-term spectrum. A session that shifts that spectrum moves the whole voice elsewhere in the
  embedding space.
- **The probe points to the remedies.** A few utterances from the new session, or a matched session
  spectrum, give .93-.997. In training, channel normalisation, augmentation and more sessions per
  speaker are the standard remedies.

### 5.8 Representations (t-SNE)

**Table: 10-nearest-neighbour accuracy of test items against training items (fbank; patch within
.05).**

| Representation | Head only | r8 | r16 | r32 | r64 | r128 | r256 | Full rank |
|---|---|---|---|---|---|---|---|---|
| Phoneme, encoder | .08 | .56 | .60 | .64 | .65 | .69 | .66 | .91 |
| Phoneme, decoder | .42 | .69 | .74 | .76 | .78 | .80 | .81 | .93 |
| Intonation, encoder | .37 | .94 | .94 | .94 | .94 | .94 | .94 | .94 |
| Emotion, encoder | .39 | .59 | .61 | .62 | .62 | .61 | .62 | .62 |
| Emotion, decoder | .54 | .60 | .62 | .61 | .60 | .62 | .61 | .63 |
| Speaker ID, decoder | .54 | .50 | .50 | .51 | .50 | .50 | .50 | .51 |

The speaker-ID sample is 12 always-failing and 12 never-failing speakers, so its 10-NN accuracy is
about .50 by construction.

![t-SNE phoneme encoder](analysis/results/phase2/figures/tsne/tsne_phoneme_fbank_encoder.png)

*Figure 28. Phoneme, pooled encoder output (fbank), train and test, coloured by manner.*
- **Random encoder:** no phone structure (.08).
- **LoRA:** a continuum ordered by manner, with vowels on one side and stops, fricatives, affricates
  and nasals on the other. Phones overlap within it.
- **Full rank:** the encoder output is already about 39 separate phone clusters (.91).

The full-rank advantage is an encoder that separates phones itself. LoRA's encoder delivers manner,
and the decoder does the rest (decoder 10-NN .69-.81).

<details>
<summary>Phoneme decoder space (Figure 28b)</summary>

![t-SNE phoneme decoder](analysis/results/phase2/figures/tsne/tsne_phoneme_fbank_decoder.png)

*Figure 28b. Phoneme, decoder's last hidden layer (fbank).*

</details>

![t-SNE intonation encoder](analysis/results/phase2/figures/tsne/tsne_intonation_fbank_encoder.png)

*Figure 29. Intonation, encoder output (fbank). From LoRA r8 upward there are three regions, with
level between rise and fall, the natural order of a pitch movement. Test items fall on the training
regions (.94 at every rank).*

![t-SNE emotion encoder](analysis/results/phase2/figures/tsne/tsne_emotion_fbank_encoder.png)

*Figure 30. Emotion, encoder output (fbank). Training clips form clean clusters per emotion from r16
upward, and anger stays separate on the test set. Test clips from unseen actors spread between the
other clusters, so 10-NN accuracy stays at about .60 for every model. The limit is generalisation to
new actors, not separability of the training data.*

![t-SNE speaker decoder](analysis/results/phase2/figures/tsne/tsne_speaker_id_fbank_decoder.png)

*Figure 31. Speaker ID, decoder embedding (fbank). Arrows run from each speaker's training centre to
its test centre.*
- **Speakers that never fail:** their test utterances lie on their training cluster.
- **Failing speakers:** their test utterances form an equally tight cluster elsewhere (long arrows),
  at every rank and for full rank. This is the displaced voice of §5.7.

---

## 6 Discussion

### 6.1 Answers to the research questions

- **RQ1 (property induction).** Phonetic structure appears in a fixed order as capacity grows.
  - The random encoder with a trained decoder already respects **voicing** (68% of errors keep it)
    and **manner** (55%).
  - The smallest adapter (r8) raises manner preservation to 62% and starts to resolve **place**.
  - Full rank resolves place (53% of errors keep it, chance 35%).

  Inside a phone, all models use the textbook cues (formants, frication, murmur, burst). Training
  sharpens the vowel attribution towards the vowel's own spectrum (correlation .64 → .86) and adds
  weight on the immediate coarticulatory context.
- **RQ2 (redundancy threshold).** There is no sharp threshold. Phoneme macro-F1 grows roughly
  log-linearly with diminishing returns, from .80 at r8 to .87 at r256, against .94 at full rank. The
  feature error per token falls from .062 (head only) to .028 (r8), .018 (r256) and .009 (full rank).
  Most of the gain comes from the first 0.26%.
- **RQ3 (class sensitivity).** All manner classes need similar relative capacity (83-91% of full
  rank at r8). Vowels are the lowest-scoring class at every capacity. Stops gain the most over the
  whole capacity axis (+.43 from head only to full rank, against +.39 for vowels and nasals). Among
  the LoRA ranks, nasals and stops gain the most (+.08 from r8 to r256, vowels +.07). Liquids and
  fricatives are the easiest.
- **RQ4 (task dependence).** Redundancy is task-dependent:
  - intonation, a low-dimensional pitch-contour decision, saturates at r8;
  - emotion saturates immediately, at a ceiling set by unseen actors;
  - speaker ID climbs with rank to full rank at r256;
  - phoneme is the only task still clearly rank-limited at r256.
- **RQ5 (input evidence).** Covered in §5.6-§5.8:
  - phoneme: local spectral cues plus about ±50 ms of context;
  - intonation: the pitch contour in the final 300 ms;
  - emotion: the spectrum, with lower-capacity models leaning on silence;
  - speaker ID: the low and high spectral bands and, above all, the long-term average spectrum.

### 6.2 Expected outcomes in the proposal against the observed results

| Proposal's expectation (§6) | Observed | Verdict |
|---|---|---|
| Training 20% of parameters from a random initialisation recovers over 80% of full-rank phoneme F1 | 0.26% recovers 85%; 8.2% recovers 92% | **Exceeded**, with about 77× fewer trainable parameters than expected |
| The 80% of frozen random weights act as a rich random-projection reservoir | Head only gives 61-65% of full rank on phoneme and up to 92% on speaker ID (patch); a rank-8 update lifts every task close to its ceiling | **Supported**, with a nuance: the reservoir alone is weak for phonemes, so a small learned update is what unlocks it |
| Vowel formants and nasal sonorants are induced readily in low-rank subspaces, while burst plosives need higher rank | Vowels are the lowest class at every rank; nasals are mid-table; stops gain the most over the whole capacity axis, but are no further from full rank than vowels at r8 (83% against 84%) | **Not supported for vowels**, partly supported for plosives. The vowel difficulty is confusability between neighbouring and reduced vowels (AH/IH), not missing formant cues: attribution shows formant use at every rank |

### 6.3 Why a frozen random encoder works

- **A random Conformer is a reasonable feature map but a poor organiser.**
  - Head only reaches .57-.61 on phoneme, yet the encoder output alone has no phone structure (10-NN
    .08). The decoder extracts what the random projections preserve.
  - A small update to the attention projections changes which frames each frame attends to. This
    removes temporal over-smoothing and organises the space by manner of articulation.
- **Full rank goes further.** It uses the feed-forward and convolution weights too, 84% of the
  parameters, which LoRA never touches, and turns the manner continuum into phone clusters.
- **Two interpretations remain open.** The remaining 7-point phoneme gap may reflect the *location*
  of the trainable parameters (attention only) as much as their *number*. LoRA on the feed-forward
  layers (§10) would separate the two.

### 6.4 What limits each task

| Task | Bottleneck | Evidence |
|---|---|---|
| Phoneme | encoder capacity, in the attention-only low-rank update | the only task rising at every rank doubling; full-rank encoder clusters, LoRA continuum |
| Intonation | none at r8 (label noise and level/rise ambiguity) | flat from r8; occlusion shows it is solved from pitch in the label window |
| Emotion | generalisation to unseen actors; acted labels | clean training clusters, test clips between them; arousal kept, valence at chance |
| Speaker ID | recording-session shift | §5.7: AUC .86 for the spectrum shift; enrolment gives .98-.997 |

---

## 7 Deviations from the proposal

The proposal (`SAL_Proposal.pdf`) planned four things:
- CTC phoneme recognition over multilingual IPA on IPAPack++, Buckeye, L2-ARCTIC and TIMIT;
- LoRA ranks 8-64 to train "5-20%" of the parameters;
- three heads (broad phonemes, PanPhon IPA, articulatory features);
- a comparison with full-rank training, a random-projection probe and pre-trained POWSM, plus
  layer-wise SVD of the adapters.

The table lists every deviation. The reasons column gives the evidence we have and the most likely
cause; where the decision was a judgement call, that is stated.

| # | Aspect | Proposal | What was done | Possible reason for the deviation | Effect on the conclusions |
|---|---|---|---|---|---|
| 1 | **Corpora** | IPAPack++ (17k h, 88 languages), Buckeye, L2-ARCTIC, TIMIT | LibriSpeech train-clean-100 / dev / test (audio from IPAPack++'s LibriSpeech shards) with MFA alignments; CREMA-D | **Storage and file limits:** the project disk allows 100 GB and 10,000 files, and home 50 GB, so the full IPAPack++ is out of reach. **Licensing:** Buckeye needs a licence from Ohio State and TIMIT is LDC-licensed. **Compute:** a 232-run sweep is affordable on 100 h, not on 17k h. The LibriSpeech slice of IPAPack++ (7.2 GB in 6 archives) plus public MFA alignments gives time-aligned phones within the limits | Results are for read English only; no conversational (Buckeye) or accented (L2-ARCTIC) speech |
| 2 | **Language and inventory** | multilingual IPA (PanPhon symbols) | English, 39 ARPAbet phones | Alignments exist for LibriSpeech in ARPAbet. A single language keeps the inventory fixed, so the capacity axis is not confounded with language coverage | The multilingual claim of the proposal is untested |
| 3 | **Task formulation** | CTC phone-sequence recognition | classification of force-aligned phone segments (the whole utterance is encoded, the segment's frames are pooled) | **Isolation:** it separates the acoustic-to-phonetic mapping, the question asked, from segmentation and alignment, which CTC must also learn. **Analysis:** it gives per-class F1 and confusion matrices directly, as the proposal's own analysis (§3.3) needs, and it makes per-segment attribution possible. **Stability:** it trains stably from a frozen random encoder | Numbers are not comparable with published PERs (§5.3); the internal comparisons, as fractions of full rank, are unaffected |
| 4 | **Metrics** | PER, PFER, class-wise macro-F1 | macro-F1, segment error, PanPhon distance of errors against chance, feature error per token (PFER analogue) | Follows from #3: without sequence decoding there are no insertions or deletions to count | PFER analogue reported (§5.5); PER not reported |
| 5 | **Heads** | broad phoneme head; fine-grained PanPhon IPA head (~6,000 tokens); articulatory-feature head | broad phoneme head only. A place / manner / voicing task is built and smoke-tested (`tasks/place_manner`) but not run | **IPA head:** meaningless for English-only ARPAbet labels. **Articulatory-feature head:** GPU time went to the four-task sweep. Manner, place and voicing are instead read off the phoneme confusions (§5.5), which answers the same question without separate models | No direct test of whether articulatory features alone need less rank than phones |
| 6 | **Tasks** | phoneme recognition only | phoneme, intonation, emotion, speaker ID | Added as controls: is low-rank sufficiency specific to phonetic information? (RQ4) | Shows that redundancy is task-dependent (§6.4) |
| 7 | **Encoder shape** | a "standard 100M Conformer" (typically 16+ blocks) | 4 blocks of width 1024 (102.3M); rotary positions; LayerNorm in the convolution module | **Depth:** deep random stacks collapse; a 16-block random encoder made every frame of an utterance about 99% identical, and phoneme training stayed at chance (§4.2). **Frozen means fixed:** rotary positions add no weights, and BatchNorm statistics would drift under a "frozen" encoder | Conclusions are for a shallow-wide random encoder; deeper encoders would need a different initialisation |
| 8 | **LoRA scaling** | ΔW = (α/r)·BA | rsLoRA, α/r = 4/√r | With α = r, r256 runs diverged by step 2k (§5.4) | None; it makes high ranks trainable |
| 9 | **Ranks and budget** | r ∈ {8, 16, 32, 64} (§3.1: {16, 32, 64}), stated as "5-20% of parameters" | r ∈ {8, ..., 256}: 0.26-8.2% of the encoder | **Arithmetic:** attention-only LoRA on this encoder trains 32,768·r parameters, so r = 64 is 2%, not 5-20%; 20% would need r ≈ 625. **Extension:** ranks 128 and 256 were added to cover more of the gap. Ranks 512 and 1024 were not run because of compute | The proposal's 20% budget was never reached. The result is stronger, since 0.26% already exceeds the expectation |
| 10 | **Baselines** | full-rank scratch; random-projection probe with a linear head; pre-trained POWSM (350M) | full rank and head only from the same W0 (head only uses the same MLP decoder as every model); published reference points instead of POWSM | **POWSM:** a multilingual sequence model with IPA outputs; comparing it with ARPAbet segment classification would need a separate evaluation pipeline and a 350M model on 12 GB GPUs. The team decided to compare against a size-matched English self-supervised encoder instead, and that like-for-like run is still to do. **MLP head:** keeps the decoder identical across modes, so only the encoder differs | No like-for-like pre-trained comparison yet (§10) |
| 11 | **Additions to the training design** | none | two front ends (conv, patch); SSL masked reconstruction and VICReg conditions; pitch branch | **Auxiliary objectives:** to test whether helping the random encoder's representation matters (collapse). **Front ends:** to test whether front-end design matters. **Pitch:** intonation is at chance without it (§5.4) | Both auxiliary objectives turn out to be unnecessary (§5.2) |
| 12 | **Layer analysis** | gradient magnitudes and SVD of the LoRA matrices across early and late layers | not reported. Effective ranks of the LoRA updates, block outputs and decoder inputs are logged per epoch (`epochs.jsonl`) but not analysed. Phase 2 focused on input attribution, confusions, t-SNE and the speaker probe | The team chose to direct the interpretability phase at "what in the input drives the prediction". Time went to validating the attributions (three baselines) and the speaker-ID diagnosis | The question of *where* in the encoder the abstraction happens is still open (§10) |
| 13 | **Compute** | a single 16-24 GB GPU, bf16 | 12 GB RTX 3080 Ti GPUs on a shared cluster, up to 4 at a time, two LoRA runs per GPU, bf16 | Hardware available on the cluster; batches were sized by frame budget to fit 12 GB | None on the results |
| 14 | **Schedule** | four two-week phases (setup; sweep; multi-head and linguistic evaluation; comparison and SVD) | two phases: training (all 232 runs) and interpretability | The sweep grew (four tasks, two front ends, four conditions), so the multi-head work (#5), the POWSM comparison (#10) and the SVD (#12) gave way | Listed as future work |
| 15 | **Replicates** | not specified | one seed (one W0) | Compute went to breadth (232 configurations) rather than replicates | No confidence intervals; small differences on emotion and speaker ID are within noise (§8) |

---

## 8 Limitations

- **One seed.** Every number comes from one W0 and one training run per configuration, and GPU
  kernels are not bitwise deterministic. Differences under about .01 on phoneme and .03 on emotion
  should not be over-read.
- **Small test sets for two tasks.** Emotion has 820 clips (standard error about .017) and speaker
  ID 4,180 utterances, 20 per speaker.
- **Segment classification is easier than recognition.** Boundaries are given, so the phoneme scores
  are upper bounds relative to sequence recognition.
- **Intonation labels are automatic.** They are derived from F0 with a fixed rule; the task tests
  learnability of that rule, not perceived intonation.
- **Emotion labels are intended, not perceived.** In CREMA-D's audio-only crowd votes, 52% of clips
  are perceived as neutral.
- **LoRA adapts attention only.** The comparison with full rank mixes "fewer parameters" with
  "different parameters" (§6.3).
- **Attribution limits.**
  - Full-rank IG keeps a completeness gap of .06-.23 on intonation and emotion.
  - Grad-CAM is coarse, blind to pitch and unreliable for the linear patch front end.
  - Attribution figures show correct predictions only.
- **No like-for-like pre-trained baseline.** The published reference points differ in pre-training
  and, for phoneme and emotion, in metric, labels or split.

---

## 9 Conclusion

A Conformer that has never seen speech, frozen at its random initialisation, can be turned into a
competent phoneme classifier by training a rank-8 update of its attention projections: 0.26% of its
parameters, 85% of full-rank macro-F1. With 8.2% of the parameters it reaches 92%. This is far
beyond the proposal's expectation of 80% from 20%, and strong evidence that the dense parameters of
a speech encoder are highly redundant for phonetic categorisation.

**Rank matters only for phoneme.** Intonation, emotion and speaker ID reach their ceilings at small
ranks.

**What the low-rank models learn is genuinely phonetic:**
- their errors stay inside natural classes;
- they rely on formants, frication, murmur and bursts;
- their encoders arrange phones by manner of articulation.

What separates them from full-rank training is fine phone identity, which full rank builds into the
encoder and LoRA leaves to the decoder.

**The other ceilings come from the data, not from capacity.** Emotion is limited by unseen actors.
Speaker ID is limited by recording-session shift, carried in the long-term spectrum: it is
recovered by five enrolment utterances (.98-.997) or by a matched spectrum (.93-.96).

---

## 10 Future work

1. **Replicates.** Seeds 1-3 (new W0 each) for confidence intervals on every curve.
2. **Like-for-like pre-trained baselines.** WavLM Base+ (95M) and WavLM Large (317M), frozen and with
   LoRA, through this pipeline and these attribution tools. This would make the pre-training effect
   a measured quantity.
3. **The proposal's open items:**
   - CTC phone recognition scored by PER and PFER;
   - the place / manner / voicing task, which is already built;
   - IPA heads on multilingual data (IPAPack++ subsets), Buckeye and L2-ARCTIC;
   - the POWSM comparison.
4. **Where capacity matters.**
   - LoRA on the feed-forward and convolution layers (`TARGETS["attn+ffn"]`, `"all"`) and ranks
     512 and 1024.
   - DoRA and VeRA.
   - Other depth and width choices and initialisations, for example scaled-down output projections,
     which kept a 16-block random encoder at probe F1 .41 in a pilot.
5. **Geometry of the learned updates** (proposal §3.3). SVD and effective rank of ΔW per block and
   projection for LoRA and full rank, and subspace overlap across ranks, conditions and tasks. Is the
   full-rank update itself low-rank?
6. **Layer-wise probes.** Phone, speaker, emotion and intonation probes per block for head only,
   LoRA and full rank.
7. **Speaker ID across sessions.** Spectral normalisation during training, channel augmentation
   (noise, reverberation, equalisation), more sessions per speaker, enrolment adaptation, and a
   VoxCeleb evaluation for comparison with SUPERB.
8. **Emotion.** Actor normalisation, perceived-label scoring, cross-corpus tests.
9. **Attribution.** More integration steps for full rank, and comparison of attributions with Praat
   formant tracks.

---

## References

- Aghajanyan, A., Zettlemoyer, L., Gupta, S. (2021). Intrinsic dimensionality explains the effectiveness of language model fine-tuning. *ACL 2021*, 7319-7328.
- Baevski, A., Zhou, Y., Mohamed, A., Auli, M. (2020). wav2vec 2.0: A framework for self-supervised learning of speech representations. *NeurIPS 2020*.
- Banse, R., Scherer, K. R. (1996). Acoustic profiles in vocal emotion expression. *Journal of Personality and Social Psychology*, 70(3), 614-636.
- Bardes, A., Ponce, J., LeCun, Y. (2022). VICReg: Variance-invariance-covariance regularization for self-supervised learning. *ICLR 2022*.
- Belinkov, Y., Glass, J. (2017). Analyzing hidden representations in end-to-end automatic speech recognition systems. *NeurIPS 2017*.
- Boersma, P., Weenink, D. Praat: doing phonetics by computer. https://www.praat.org.
- Cao, H., Cooper, D. G., Keutmann, M. K., Gur, R. C., Nenkova, A., Verma, R. (2014). CREMA-D: Crowd-sourced emotional multimodal actors dataset. *IEEE Transactions on Affective Computing*, 5(4), 377-390.
- Chen, S., et al. (2022). WavLM: Large-scale self-supervised pre-training for full stack speech processing. *IEEE Journal of Selected Topics in Signal Processing*, 16(6). arXiv:2110.13900.
- Chen, Z.-C., Fu, C.-L., Liu, C.-Y., Li, S.-W., Lee, H.-y. (2022). Exploring efficient-tuning methods in self-supervised speech models. *IEEE SLT 2022*.
- Choi, K., et al. (2024). Self-supervised speech representations are more phonetic than semantic. *Interspeech 2024*.
- De Looze, C., Hirst, D. (2008). Detecting changes in key and range for the automatic modelling and coding of intonation. *Speech Prosody 2008*.
- Deng, J., Guo, J., Xue, N., Zafeiriou, S. (2019). ArcFace: Additive angular margin loss for deep face recognition. *CVPR 2019*.
- Desplanques, B., Thienpondt, J., Demuynck, K. (2020). ECAPA-TDNN: Emphasized channel attention, propagation and aggregation in TDNN based speaker verification. *Interspeech 2020*.
- Ding, S., Chen, T., Wang, Z. (2022). Audio lottery: Speech recognition made ultra-lightweight, noise-robust, and transferable. *ICLR 2022*.
- Frankle, J., Carbin, M. (2019). The lottery ticket hypothesis: Finding sparse, trainable neural networks. *ICLR 2019*.
- Frankle, J., Schwab, D. J., Morcos, A. S. (2021). Training BatchNorm and only BatchNorm: On the expressive power of random features in CNNs. *ICLR 2021*.
- Furui, S. (1981). Cepstral analysis technique for automatic speaker verification. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 29(2), 254-272.
- Gong, Y., Chung, Y.-A., Glass, J. (2021). AST: Audio spectrogram transformer. *Interspeech 2021*.
- Gulati, A., et al. (2020). Conformer: Convolution-augmented transformer for speech recognition. *Interspeech 2020*, 5036-5040.
- Hsu, W.-N., Bolte, B., Tsai, Y.-H. H., Lakhotia, K., Salakhutdinov, R., Mohamed, A. (2021). HuBERT: Self-supervised speech representation learning by masked prediction of hidden units. *IEEE/ACM TASLP*, 29.
- Hu, E. J., et al. (2022). LoRA: Low-rank adaptation of large language models. *ICLR 2022*.
- Huang, G.-B., Zhu, Q.-Y., Siew, C.-K. (2006). Extreme learning machine: Theory and applications. *Neurocomputing*, 70(1-3), 489-501.
- Jadoul, Y., Thompson, B., de Boer, B. (2018). Introducing Parselmouth: A Python interface to Praat. *Journal of Phonetics*, 71, 1-15.
- Jaeger, H. (2001). The "echo state" approach to analysing and training recurrent neural networks. *GMD Report 148*.
- Kalajdzievski, D. (2023). A rank stabilization scaling factor for fine-tuning with LoRA. arXiv:2312.03732.
- Kopiczko, D. J., Blankevoort, T., Asano, Y. M. (2024). VeRA: Vector-based random matrix adaptation. *ICLR 2024*.
- Lai, C.-I. J., et al. (2021). PARP: Prune, adjust and re-prune for self-supervised speech recognition. *NeurIPS 2021*.
- Li, C., Farkhoor, H., Liu, R., Yosinski, J. (2018). Measuring the intrinsic dimension of objective landscapes. *ICLR 2018*.
- Li, C.-J., Chang, K., Bharadwaj, S., Yeo, E., Choi, K., Zhu, J., Mortensen, D. R., Watanabe, S. (2026). POWSM: A phonetic open Whisper-style speech foundation model. arXiv:2510.24992.
- Lialin, V., Muckatira, S., Shivagunde, N., Rumshisky, A. (2024). ReLoRA: High-rank training through low-rank updates. *ICLR 2024*.
- Liu, A. T., Yang, S.-w., Chi, P.-H., Hsu, P.-c., Lee, H.-y. (2020). Mockingjay: Unsupervised speech representation learning with deep bidirectional transformer encoders. *ICASSP 2020*.
- Liu, A. T., Li, S.-W., Lee, H.-y. (2021). TERA: Self-supervised learning of transformer encoder representation for speech. *IEEE/ACM TASLP*, 29.
- Liu, S.-Y., et al. (2024). DoRA: Weight-decomposed low-rank adaptation. *ICML 2024*.
- Ma, Z., et al. (2024). EmoBox: Multilingual multi-corpus speech emotion recognition toolkit and benchmark. *Interspeech 2024*. arXiv:2406.07162.
- van der Maaten, L., Hinton, G. (2008). Visualizing data using t-SNE. *JMLR*, 9, 2579-2605.
- McAuliffe, M., Socolof, M., Mihuc, S., Wagner, M., Sonderegger, M. (2017). Montreal Forced Aligner: Trainable text-speech alignment using Kaldi. *Interspeech 2017*.
- Mortensen, D. R., Littell, P., Bharadwaj, A., Goyal, K., Dyer, C., Levin, L. (2016). PanPhon: A resource for mapping IPA segments to articulatory feature vectors. *COLING 2016*, 3475-3484.
- Panayotov, V., Chen, G., Povey, D., Khudanpur, S. (2015). LibriSpeech: An ASR corpus based on public domain audio books. *ICASSP 2015*.
- Park, D. S., et al. (2019). SpecAugment: A simple data augmentation method for automatic speech recognition. *Interspeech 2019*.
- Pasad, A., Chou, J.-C., Livescu, K. (2021). Layer-wise analysis of a self-supervised speech representation model. *IEEE ASRU 2021*.
- Pasad, A., Shi, B., Livescu, K. (2023). Comparative layer-wise analysis of self-supervised speech models. *ICASSP 2023*.
- Peng, J., Stafylakis, T., Gu, R., Plchot, O., Mošner, L., Burget, L., Černocký, J. (2023). Parameter-efficient transfer learning of pre-trained transformer models for speaker verification using adapters. *ICASSP 2023*.
- Pons, J., Serra, X. (2019). Randomly weighted CNNs for (music) audio classification. *ICASSP 2019*.
- Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., Sutskever, I. (2023). Robust speech recognition via large-scale weak supervision. *ICML 2023*, 28492-28518.
- Rahimi, A., Recht, B. (2007). Random features for large-scale kernel machines. *NeurIPS 2007*.
- Ramanujan, V., Wortsman, M., Kembhavi, A., Farhadi, A., Rastegari, M. (2020). What's hidden in a randomly weighted neural network? *CVPR 2020*.
- Ravanelli, M., Bengio, Y. (2018). Speaker recognition from raw waveform with SincNet. *IEEE SLT 2018*. arXiv:1808.00158.
- Saxe, A. M., Koh, P. W., Chen, Z., Bhand, M., Suresh, B., Ng, A. Y. (2011). On random weights and unsupervised feature learning. *ICML 2011*.
- Scherer, K. R. (2003). Vocal communication of emotion: A review of research paradigms. *Speech Communication*, 40(1-2), 227-256.
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV 2017*.
- Stevens, K. N. (1998). *Acoustic Phonetics*. MIT Press.
- Sturmfels, P., Lundberg, S., Lee, S.-I. (2020). Visualizing the impact of feature attribution baselines. *Distill*.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., Liu, Y. (2021). RoFormer: Enhanced transformer with rotary position embedding. arXiv:2104.09864.
- Sundararajan, M., Taly, A., Yan, Q. (2017). Axiomatic attribution for deep networks. *ICML 2017*.
- Wu, H., et al. (2024). EMO-SUPERB: An in-depth look at speech emotion recognition. arXiv:2402.13018.
- Yang, S.-w., et al. (2021). SUPERB: Speech processing universal PERformance benchmark. *Interspeech 2021*. arXiv:2105.01051.
- Yang, X., Yang, Y., Jin, Z., Cui, Z., Wu, W., Li, B., Zhang, C., Woodland, P. (2026). SPEAR: A unified SSL framework for learning speech and audio representations. *ICML 2026*. arXiv:2510.25955.
- Zeiler, M. D., Fergus, R. (2014). Visualizing and understanding convolutional networks. *ECCV 2014*.
- Zhao, J., Zhang, Z., Chen, B., Wang, Z., Anandkumar, A., Tian, Y. (2024). GaLore: Memory-efficient LLM training by gradient low-rank projection. *ICML 2024*.
- Zhu, J., Samir, F., Chodroff, E., Mortensen, D. R. (2025). ZIPA: A family of efficient models for multilingual phone recognition. *ACL 2025*, 19568-19585.

---

## Appendix A: Test macro-F1 of every run

Conditions: b = base, m = masked reconstruction, v = VICReg, vm = both. Head-only runs exist for b
only.

| Task | Front end | Cond. | Head only | LoRA r8 | r16 | r32 | r64 | r128 | r256 | Full rank |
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

The fbank speaker-ID head-only run peaked on dev at step 1,500 (.51) and fell to .38 by step 10,000
(the decoder overfits); its test score is from the step-1,500 checkpoint.

## Appendix B: Parameter breakdown of the d1024_L4 encoder (fbank)

| Component | Parameters | Share |
|---|---|---|
| Feed-forward modules (2 per block) | 67.11M | 65.6% |
| Attention projections q, k, v, o (LoRA targets) | 16.78M | 16.4% |
| Convolution pointwise layers | 12.58M | 12.3% |
| Front end, depthwise convolutions, norms, biases | 5.82M | 5.7% |
| **Encoder total** | **102.29M** | 100% |
| Patch front end instead of fbank | −0.80M | (101.50M total) |
| Pitch branch (intonation, emotion; frozen unless full rank) | 15,360 | |
| Task decoder: phoneme / intonation / emotion / speaker ID | 0.338M / 0.591M / 0.592M / 0.644M | |
| SSL reconstruction head (training only, conditions m and vm) | 0.345M | |

## Appendix C: Reproduction

From the repository (see [README.md](README.md) for environment, data rebuilding and cluster
layout):

```
python -m precompute.download && python -m precompute.features ... && python -m precompute.labels && python -m precompute.audit
python -m tasks.sweep phoneme [--frontend patch]            # 24 LoRA runs of one task (GPU)
python -m tasks.phoneme.train --mode full|head              # baselines from the same W0
python -m analysis.rank_plot                                # Figure 10
python -m analysis.report_figures                           # Figures 9 and 12
python -m analysis.confusion                                # §5.5, Figures 11, 13, 14
python -m analysis.attribution <task> --verify              # IG (zero baseline), Grad-CAM, occlusion
python -m analysis.attribution <task> --ig-baseline blur    # IG from the blur / silence baselines
python -m analysis.summary --baselines                      # §5.6 tables, Figures 15, 21
python -m analysis.figures examples <task> --ig-baseline blur   # example figures
python -m analysis.pause_test                               # §5.7 step 1, Figure 24
python -m analysis.speaker_deep stats|probe|figures         # §5.7 steps 2-4, Figures 25, 26
python -m analysis.tsne extract <task> && python -m analysis.tsne plot   # §5.8
```

Summaries behind every table in §5.5-§5.8 are in `analysis/results/phase2/*.json`. Every run's
`config.json`, `results.json` and `best.pt` are under `runs/<task>/<encoder>/`.
