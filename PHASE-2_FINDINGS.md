# Phase 2 findings: what the models use from the input

Seed 0, the Phase 1 models ([PHASE-1_FINDINGS.md](PHASE-1_FINDINGS.md)), analysed 2026-11-02. Code:
`analysis/` (attribution, confusion, figures, summary, rank_plot). Summaries:
`analysis/results/phase2/` holds `attribution.json` (zero-baseline IG, Grad-CAM, occlusion),
`attribution_baselines.json` (IG from the silence and blur baselines, every item), `confusion.json`
and `speaker_pause_test.json`; figures are in `analysis/results/phase2/figures/`. The full set of
example figures (86 files) is in `~/SAL_Project/runs/attribution/figures/examples/`.

## Summary

- **Errors follow phonetics.** 55-62% of phoneme errors keep the true phone's manner (chance about
  23%). Their articulatory distance is 0.14-0.15 of PanPhon's 24 features, against 0.24 by chance.
  - **Head only** keeps voicing in 68% of its errors but crosses place freely.
  - **Full rank** fixes place (54% of its errors keep it, chance 35%). Its remaining errors are
    mostly voicing pairs (D/T, Z/S): only 53% of them keep voicing, about chance.
  - **Vowels** are the hardest manner class at every rank. Stops gain most from rank.
- **Inside a phone, every model reads the textbook cues** (every sampled segment, under both the
  silence and the blur baseline):
  - Vowels: F1/F2 (300-1500 Hz). The attribution follows the vowel's own spectrum more closely the
    more the encoder trains: correlation .64 for head only, .69 for LoRA, .86 for full rank.
  - Sibilants: frication. 33-39% of the segment's attribution is above 4 kHz, where 25% of the mel
    bins are.
  - Nasals: the murmur below 500 Hz (.23-.32 of the attribution against .20 of the bins).
  - Stops: broadband burst plus closure.

  Rank changes how much of the input the models use and how cleanly, not which frequencies.
- **Training moves attribution onto the phone's immediate context and off silence.**
  - Every model concentrates on the target phone (8-13x the utterance average per frame).
  - LoRA and full rank also weight the 50 ms either side about twice as much as head only does
    (7x against 3.6x), and lean less on context beyond 300 ms (.52-.54 of |IG| against .63-.65).
  - Rank beyond r8 changes little. The rank trend in the first (zero-baseline) analysis was mostly
    that baseline's artifact.
  - Removing the phone's own frames, or everything except them, both drop accuracy to 7-30%. So
    every model uses the segment and its context together.
- **Emotion: the less the encoder trains, the more the model uses silence.** Relative to their
  duration, CREMA-D's leading and trailing silences get .58-.61 of a proportional share of the
  attribution from head only, .42-.47 from LoRA and .26-.30 from full rank (blur baseline, all
  820 clips).
- **Intonation is read from pitch, at the phrase end.** For every model, removing the two pitch
  channels drops accuracy to chance (.33), and so does removing the final 300 ms (the label window).
  Removing the first 300 ms changes nothing. The final 300 ms holds .47-.49 of full rank's
  attribution, .33-.40 of LoRA's and .13 of head only's (blur baseline).
- **Speaker ID uses the lowest and highest bands; pauses are not why some speakers fail.**
  - Masking 42-279 Hz or 5.7-7.7 kHz costs head only .32 and .27 accuracy, LoRA r8 .15 and .09.
    Larger ranks spread the evidence and no single band matters much.
  - Pauses alone identify the speaker 6-10% of the time (fbank full rank 23%; chance 0.5%), but
    cutting them out of the held-out chapters costs no more than cutting the same amount of speech
    (within .01 for every model but patch head only). The 19-42 speakers each model never
    recognises on the unseen chapter stay unrecognised without pauses: their failure is in the speech.
  - What fails is the recording session. Within known sessions identification is solved (macro-F1
    1.000 with the earlier same-session dev); per-speaker recall is the same across all 58 runs
    (correlation .90). The shift of the held-out chapter's long-term spectrum from the training
    chapters predicts failure (AUC .86): speakers with the smallest shifts average .98 recall, those
    with the largest .53. Training minutes and chapters do not matter (AUC .42-.49).
  - The models carry identity mostly in the long-term average spectrum. Removing it leaves .01-.31
    accuracy; replacing the held-out session's with the speaker's training-session spectrum lifts
    LoRA r256 and full rank from .82 to .93-.96; another speaker's spectrum turns 45-90% of utterances into that
    speaker. The embeddings still separate speakers within the new session: 5 enrolment utterances
    from it give .98-.997 for every model, head only included.

## F1 against rank

![F1 vs rank](analysis/results/phase2/figures/rank_all_tasks.png)

One panel per task (also `rank_<task>.png`). Thick lines are LoRA means over the four conditions;
thin lines are the individual conditions. Dashed lines are full rank, with a band for the range across
conditions; dotted lines are head only. The guides mark r = 512 and r = 1024.

**What LoRA rank corresponds to full rank?** There are two ways to match it.
- **By expressiveness: r = 1024.** Every adapted matrix is 1024 x 1024, so at r = 1024 the update
  BA can be any update of that matrix.
- **By parameter count: no rank.** LoRA here adapts only the attention projections: 16.78M of the
  encoder's 102.29M parameters (16.4%). The rest is the feed-forward modules (67.11M, 65.6%), the
  convolution's pointwise layers (12.58M, 12.3%), and the front end, depthwise convolution, norms and
  biases (5.82M).
  - Attention-only LoRA trains 32,768 x r parameters.
  - At r = 512 it equals the attention matrices it adapts.
  - Matching the full-rank baseline's 102.29M would need r of about 3,122, beyond the maximum
    meaningful rank of 1024.
  - With LoRA on every linear layer of the blocks, the break-even with those layers would be
    r of about 714, and r of about 757 would match the whole encoder.
  - The largest rank run, r256, trains 8.39M: 8.2% of full rank's trainable parameters, and a
    quarter of the attention matrices' rank.

## Confusion-matrix analysis

All 232 runs' saved test confusions (`analysis/confusion.py`). "Chance" spreads each true class's
errors over the other classes in proportion to how often the model predicts them.

**Phoneme error structure.** Each cell is observed / chance share of errors, mean over conditions,
fbank. Patch is within .02.

| Model | Same manner | Same place (consonants) | Same voicing (consonants) | Feature distance of errors | Feature error per token |
|---|---|---|---|---|---|
| head only | .55 / .22 | .29 / .28 | .68 / .50 | .15 / .24 | .062 |
| LoRA r8 | .62 / .23 | .38 / .32 | .61 / .50 | .14 / .24 | .028 |
| LoRA r64 | .62 / .23 | .44 / .34 | .58 / .49 | .14 / .24 | .020 |
| LoRA r256 | .62 / .23 | .45 / .34 | .57 / .49 | .14 / .24 | .018 |
| full rank | .59 / .24 | .53 / .35 | .54 / .50 | .14 / .24 | .009 |

The random encoder already separates voicing; rank buys place. The top full-rank confusions are
AH/IH (reduced vowels), D/T, T/D, D/N, Z/S, R/ER and S/Z.

**Phoneme F1 by manner class** (fbank, LoRA mean over conditions; patch within .01-.04):

| Manner | Head only | r8 | r16 | r32 | r64 | r128 | r256 | Full | r8 / full | r256 / full |
|---|---|---|---|---|---|---|---|---|---|---|
| stop | .521 | .787 | .819 | .841 | .853 | .860 | .868 | .949 | 83% | 91% |
| affricate | .552 | .784 | .812 | .829 | .850 | .853 | .863 | .945 | 83% | 91% |
| fricative | .636 | .832 | .856 | .872 | .881 | .884 | .893 | .954 | 87% | 94% |
| nasal | .574 | .810 | .843 | .867 | .879 | .886 | .892 | .959 | 84% | 93% |
| liquid | .689 | .877 | .894 | .906 | .911 | .915 | .919 | .964 | 91% | 95% |
| glide | .600 | .834 | .855 | .873 | .882 | .884 | .889 | .952 | 88% | 93% |
| vowel | .541 | .780 | .808 | .827 | .837 | .842 | .849 | .929 | 84% | 91% |

The proposal expected vowels to be learned readily at low rank and plosives to need more. Here
vowels are the lowest class at every rank, and stops and affricates are as far from full rank as
vowels (83-84% at r8). Liquids and fricatives are the easiest.

**Emotion.** Errors keep the true class's arousal more often than chance (.48-.59 against .40-.43)
but its valence only at chance (.39-.43 against .41-.44). The models confuse emotions of similar
energy (ANG/HAP, SAD/NEU), the classic acoustic pattern. For LoRA and full rank, recall is highest
for ANG and NEU (.73-.88) and lowest for DIS and FEA (.36-.56).

**Intonation.** Head only misses rises (recall .39-.44). Every LoRA rank reaches .96-.97 on fall and
rise; level stays hardest (.88).

**Speaker ID.** 82-92% of errors pick a speaker of the true speaker's sex (chance 50%). Recall per
speaker is two-sided: the median speaker scores 1.0 and the bottom 10% score 0, failing completely
on the unseen chapter.

## Input attribution

`analysis/attribution.py`. For each task and front end, five models (head only, LoRA r8 / r64 /
r256, full rank, base condition) explain their *predicted* class on test items:

| Task | Items |
|---|---|
| Phoneme | 1,558 segments, 40 per phone, from utterances of at most 10 s |
| Intonation | 600 phrases, 200 per class |
| Emotion | all 820 clips |
| Speaker ID | 836 utterances, 4 per speaker |

Three established methods:
- **Integrated Gradients** (Sundararajan et al., 2017) on the normalised log-mel input and the pitch
  channels, 64 steps, from three baselines (see below).
- **Grad-CAM** (Selvaraju et al., 2017) at the front end's last time x frequency layer.
- **Occlusion** (Zeiler and Fergus, 2014): mel bands, the pitch channels, the phone segment, its
  context, and the first or final 300 ms are set to the mean.

Every model was rebuilt from W0 and `best.pt` and rescored on its whole test split; all 40 match
their saved test macro-F1 within 0.0024.

**Integrated Gradients baselines.** IG attributes the change in the score from a baseline input to
the real one, so the baseline decides what counts as evidence. Three baselines were run on the same
items:
- **zero**: the all-zero input, i.e. the training-mean frame everywhere. This was the first
  analysis.
- **silence**: every frame is the mean of the item's own quietest 10% of frames, with the pitch
  channels unvoiced. It asks what each cell adds over this recording's background, so pauses get
  almost no attribution by construction.
- **blur**: the input smoothed with a Gaussian of 100 ms x 8 mel bins (Sturmfels et al., 2020). It
  asks what the fine structure adds (formants, harmonics, bursts, pitch movements) over the slow
  energy envelope.

The zero baseline is degenerate for this encoder. W0 has zero biases, so near the zero input every
LayerNorm sees an almost-zero vector and switches on abruptly, and the attributions of head only and
LoRA do not add up to the change in score. Completeness gap |sum IG - (f(x) - f(baseline))| /
|f(x) - f(baseline)|, median per model:

| Task | Zero: head and LoRA | Zero: full rank | Silence: head and LoRA | Silence: full rank | Blur: head and LoRA | Blur: full rank |
|---|---|---|---|---|---|---|
| Phoneme | .12-.28 | .007-.046 | .000-.004 | .000-.002 | .000-.002 | .000-.001 |
| Intonation | .20-1.25 | .07-.14 | .000-.005 | .07-.10 | .000-.002 | .07-.09 |
| Emotion | .21-.48 | .23-.25 | .000-.002 | .23 | .000-.001 | .06-.11 |
| Speaker ID | .18-.30 | .06 | .000-.001 | .01-.03 | .000 | .01-.03 |

With silence or blur, IG is complete for head only and LoRA. Full rank keeps a moderate gap on
emotion and intonation under every baseline (its function bends sharply along the path; more steps
would be needed). Per item, the attribution profiles over channels agree between baselines (median
Pearson .71-.98, except patch phoneme and patch speaker ID, .45-.83). Unless noted, the numbers below
use the blur baseline over every sampled item.

**Reading the example figures.** One figure per example item, two columns on one time axis. Each
column starts with the waveform and a spectrogram (4 ms window, 0-8 kHz), with nothing drawn on
either; the target phone and its time span are in the title. Below them, one row per model (head
only, LoRA r8, r64, r256, full rank), on the spectrogram's frequency axis, so a row reads across both
methods:

- **Left column, Integrated Gradients** from the blur baseline, signed. Each cell is one 10 ms frame x
  one mel bin of the model's input. Red means that cell raised the model's score for the class it
  predicted (relative to a blurred copy of the input); blue means it lowered it; white means it did
  not matter. The palette
  is diverging (red-white-blue) because the quantity has a sign.
- **Right column, Grad-CAM**. It weights the front end's last time-frequency feature maps by their
  average gradient for the predicted class and keeps the positive part, so it is never negative. The
  palette is sequential (black = 0, bright = most). It is coarser than IG (40 ms x 19 frequency rows
  for fbank, x 9 patches for patch) and cannot see the pitch channels.

Each model row is scaled to its own maximum (IG: its 99.5th percentile of |IG|). Rows show where a
model looks, not how strongly one model relies on the input compared with another.

Every example is an item that all the models classify correctly, chosen from the saved per-item
predictions of all ten models, fbank and patch (24-52% of the sampled items qualify, depending on the task); fbank and patch figures show the same items. Each title gives the
correct label and the predicted label, and each row repeats its model's prediction. The maps
explain correct decisions only.

### Phoneme

**Where in time.** Per-frame density of |IG| relative to an even spread over the utterance, and the
share beyond 300 ms; blur baseline, all 1,558 segments, fbank / patch:

| Model | Inside the phone | 1-5 frames (<= 50 ms) | 6-15 (<= 150 ms) | Share > 300 ms away |
|---|---|---|---|---|
| head only | 9.7x / 7.9x | 3.7x / 3.5x | 2.1x / 2.2x | .63 / .65 |
| LoRA r8 | 12.5x / 13.0x | 7.3x / 7.3x | 2.8x / 2.6x | .54 / .54 |
| LoRA r64 | 11.6x / 12.1x | 7.4x / 7.3x | 3.0x / 2.8x | .54 / .54 |
| LoRA r256 | 11.6x / 12.1x | 7.5x / 7.4x | 3.1x / 2.9x | .54 / .54 |
| full rank | 9.7x / 10.1x | 7.0x / 6.9x | 3.6x / 3.4x | .52 / .53 |

The silence baseline gives the same picture: 10-11x inside the phone for every model, .56-.61 beyond
300 ms for head only and LoRA, and .50 for full rank. The zero baseline had shown a rank trend inside
the phone (head only 6.1x, LoRA 6.7-7.7x, full rank 9.2x), which these baselines do not confirm.

**Occlusion of the segment and its context.** Accuracy on the sampled items:

| Model | Intact | Phone removed (context only) | Context removed (phone only) |
|---|---|---|---|
| head only (fbank / patch) | .61 / .64 | .07 / .10 | .11 / .16 |
| LoRA r8 | .81 / .80 | .13 / .13 | .14 / .12 |
| LoRA r256 | .86 / .87 | .18 / .16 | .22 / .19 |
| full rank | .93 / .93 | .25 / .28 | .30 / .25 |

Full rank names the right phone from its context alone a quarter of the time (chance about 3%):
coarticulation and phonotactics.

**Where in frequency, inside the phone.** Share of the segment's |IG| (±2 frames) per region, every
sampled segment, blur baseline, fbank. Mel bins per region are .20 / .14 / .19 / .22 / .25. The last
column correlates the attribution profile with the segment's own spectrum (its mean normalised
log-mel).

| Group (n) | Model | < 500 Hz | 0.5-1 k | 1-2 k | 2-4 k | 4-8 k | Correlation with the segment's spectrum |
|---|---|---|---|---|---|---|---|
| vowel (600) | head only | .20 | .20 | .23 | .20 | .17 | .64 |
| | LoRA r8 | .20 | .20 | .23 | .20 | .16 | .69 |
| | LoRA r256 | .20 | .20 | .24 | .20 | .15 | .69 |
| | full rank | .21 | .19 | .26 | .21 | .13 | .86 |
| sibilant (158) | head only | .18 | .10 | .12 | .22 | .38 | .60 |
| | LoRA r8 | .20 | .12 | .13 | .20 | .35 | .47 |
| | full rank | .20 | .10 | .13 | .21 | .36 | .61 |
| nasal (120) | head only | .24 | .13 | .18 | .25 | .20 | .36 |
| | full rank | .24 | .16 | .19 | .25 | .16 | .57 |
| stop (240) | head only | .20 | .14 | .19 | .24 | .22 | -.20 |
| | full rank | .24 | .13 | .19 | .22 | .21 | -.18 |

The silence baseline puts more weight where the segment has energy (sibilants .33-.39 above 4 kHz,
nasals .27-.32 below 500 Hz; correlation with the segment's spectrum .61-.85 for vowels, sibilants
and nasals), with the same ordering of models. Stops are the exception under both baselines: their segment spectrum is mostly closure,
and the attribution is broadband (the burst), so the correlation is near zero or negative. Patch is
the same within .02.

![phoneme segment spectra, both baselines](analysis/results/phase2/figures/phoneme_segment_spectra_baselines_fbank.png)

The first analysis drew these profiles from the stored example maps only (3 per phone, zero
baseline): `phoneme_segment_spectra_fbank.png`.

Example: /s/ (6.98-7.13 s), zoomed to the phone +-0.4 s. In both methods every model's evidence
sits on the frication noise at 4-8 kHz. Grad-CAM shows it as one blob for the LoRA models; full
rank's Grad-CAM also lights up the stop burst at 7.42 s, a later sound in the same utterance.

![/s/, fbank](analysis/results/phase2/figures/examples/phoneme_fbank_item1120_S_zoom.png)

The same item with the patch front end:

![/s/, patch](analysis/results/phase2/figures/examples/phoneme_patch_item1120_S_zoom.png)

More, each for fbank and patch (`phoneme_fbank_...`, `phoneme_patch_...`): `/t/` (burst and closure,
`..._T_zoom.png`), `/iy/` (high F2, `..._IY_zoom.png`), `/m/` (murmur, `..._M_zoom.png`), and the whole
utterance for /s/ (`..._S_full.png`).

### Intonation

| Model (fbank) | Accuracy | Pitch removed | Mel removed | Final 300 ms removed | First 300 ms removed | IG share in final 300 ms (density) | IG on pitch channels |
|---|---|---|---|---|---|---|---|
| head only | .60 | .33 | .36 | .42 | .56 | .13 (0.8x) | .13 |
| LoRA r8 | .94 | .33 | .77 | .35 | .93 | .39 (3.1x) | .27 |
| LoRA r256 | .94 | .33 | .78 | .37 | .93 | .39 (3.1x) | .28 |
| full rank | .93 | .33 | .93 | .33 | .93 | .49 (4.1x) | .66 |

(occlusion: accuracy after removing a part of the input; IG: blur baseline, all 600 phrases. The zero
baseline gave .15 / .36-.37 / .69 in the final 300 ms and .16 / .24 / .72 on pitch.)

Patch is the same pattern; its LoRA models lose almost nothing without mel (.91-.93). The trained
models read the pitch contour inside the window the labels were computed from. Full rank ignores the
log-mel input: removing it costs nothing, and its Grad-CAM at the mel front end is zero for a quarter
of the fbank items.

![rise](analysis/results/phase2/figures/examples/intonation_fbank_item0400_rise.png)

### Emotion

| Model (fbank) | Accuracy | Pitch removed | Mel removed | IG on pitch channels | IG on low-energy frames, relative to their share of frames |
|---|---|---|---|---|---|
| head only | .54 | .39 | .22 | .16 | .61 (patch .58) |
| LoRA r8 | .60 | .38 | .29 | .20 | .45 (.46) |
| LoRA r256 | .61 | .40 | .28 | .22 | .44 (.44) |
| full rank | .62 | .54 | .25 | .10 | .26 (.30) |

(IG: blur baseline, all 820 clips; low-energy frames are those in the bottom quarter of the clip's
own energy range, 45% of the frames on average.)

The spectrum carries most of the evidence and pitch adds to it. No single 10-bin band matters,
because the evidence is spread across bands. In time, head only spreads more over the whole clip
(.75 of its attribution on the middle 60%, .10 on the first and last tenths). Full rank concentrates
on the speech in the middle (.85 and .03).

![anger](analysis/results/phase2/figures/examples/emotion_fbank_item0000_ANG.png)

### Speaker ID

Accuracy lost when one mel band is set to the mean (fbank):

| Model | 42-279 Hz | 310-632 | 674-1112 | 1169-1765 | 1842-2652 | 2757-3860 | 4002-5502 | 5696-7736 |
|---|---|---|---|---|---|---|---|---|
| head only | .32 | .09 | .01 | .05 | .04 | .17 | .14 | .27 |
| LoRA r8 | .15 | .03 | .01 | .02 | .00 | .04 | .06 | .09 |
| LoRA r256 | .06 | .02 | .00 | .01 | .01 | .02 | .02 | .03 |
| full rank | .06 | .03 | -.01 | .00 | .00 | .01 | .01 | .03 |

Full rank's IG has the same U shape: .26 below 500 Hz and .26 in 4-8 kHz, against .21 and .23 for
head only. Evidence sits where F0 and nasal resonances (low band) and fine vocal-tract and fricative
detail (high band) are, which are classic speaker cues. Over all 836 utterances (blur baseline),
low-energy frames get at most their duration share of the attribution (.72-.97 of it), not more. The
1.1-1.7x seen on the 12 stored examples does not hold.

**Do the models identify speakers from pauses (the recording channel)?** The test set is one held-out
chapter (recording session) per speaker, and every model fails on some speakers entirely. If the
models leaned on channel cues in pauses learned from the training chapters, those cues would mislead
them on a new session. Every test utterance was scored four ways (`analysis/pause_test.py`):
- as is;
- with its pauses cut out (frames no MFA phone covers, 17.5% of the frames on average);
- with the same number of frames cut out of the speech instead, in random 200 ms blocks (a duration
  control);
- with pauses only (4,157 of 4,180 utterances have at least 300 ms of pause).

| Model | As is | Pauses removed | Same amount of speech removed | Pauses only |
|---|---|---|---|---|
| head only (fbank / patch) | .565 / .766 | .557 / .729 | .551 / .756 | .064 / .076 |
| LoRA r8 | .791 / .793 | .783 / .797 | .787 / .788 | .083 / .078 |
| LoRA r64 | .809 / .811 | .815 / .812 | .801 / .806 | .101 / .075 |
| LoRA r256 | .827 / .821 | .828 / .820 | .819 / .816 | .105 / .085 |
| full rank | .821 / .822 | .811 / .818 | .821 / .821 | .226 / .093 |

(accuracy on 4,180 test utterances; chance .005; all 8 ranks are in `speaker_pause_test.json`)

- **Pauses carry some identity.** With nothing but pauses, models name the speaker 13-22x more often
  than chance, and fbank full rank 47x.
- **The models do not depend on it.** Removing pauses changes accuracy by -.010 to +.006, about the same as
  removing the same amount of speech (.000 to -.014). The exception is patch head only (-.037 against
  -.010), the one model that leans on pauses.
- **Pauses do not explain the failures.** The speakers a model never recognises on the held-out chapter
  (19-42 per model) score at most .02 recall with pauses removed, at most .006 with speech removed
  instead, and at most .04 on pauses alone. Their failure lies in the speech of the new session, not
  in misleading pause cues.

![speaker pause test](analysis/results/phase2/figures/speaker_pause_test.png)

**Why speaker ID reaches about .8, and why some speakers fail completely**
(`analysis/speaker_deep.py stats`, all 58 speaker-ID runs, `speaker_deep.json`)

1. **The ceiling is set by the recording session, not the model.**
   - With the earlier split, dev came from unseen utterances of the *training* chapters (same
     sessions). All 48 of those runs scored dev macro-F1 1.000; on the held-out chapter they scored
     .72-.77. Within a known session, identification is solved; across sessions it is not.
   - Per-speaker recall barely depends on the model. Across all 58 runs (head only, every LoRA rank and
     condition, full rank, both front ends), per-speaker recall correlates at .90 (median between runs).
     135 speakers average at least .95 recall; 9 fail (recall 0) in every run and 24 in at least half.
     Rank and front end move the total by rescuing borderline speakers; the core fails everywhere.
   - The failures are systematic. A failing speaker's 20 test utterances mostly go to one wrong speaker
     (80% median for LoRA r256 and full rank), and most runs pick the same wrong speaker (71% of runs,
     median), usually of the same sex (79%). To the models, the new session is a different, specific
     person.
2. **What predicts failure is how much the session changed.** For each speaker, the held-out chapter
   was compared with the training chapters: long-term average spectrum (mean normalised log-mel),
   energy floor (10th percentile of frame energy), spectral tilt, median F0, speaking rate (MFA).
   Speakers failing in at least half the runs, against the rest:

   | Measure | AUC (failing higher) | Median, failing | Median, others | Spearman with mean recall |
   |---|---|---|---|---|
   | Long-term spectrum shift | .86 | .31 | .13 | -.60 |
   | Energy-floor shift | .82 | .49 | .13 | -.44 |
   | Spectral-tilt shift | .81 | .28 | .09 | -.37 |
   | F0 shift (semitones) | .75 | 1.1 | 0.6 | -.27 |
   | Speaking-rate change | .55 | | | -.07 |
   | Training chapters | .49 | | | .10 |
   | Training minutes | .42 | | | .05 |

   | Long-term spectrum shift, quartile | Mean recall | Failing speakers |
   |---|---|---|
   | Q1 (.03-.10) | .98 | 0 / 53 |
   | Q2 (.10-.15) | .95 | 2 / 52 |
   | Q3 (.15-.22) | .76 | 5 / 52 |
   | Q4 (.22-1.08) | .53 | 17 / 52 |

   The amount of training speech does not matter; how different the new recording is does. Test
   chapters from a book the speaker also read in training (the same LibriVox project, probably the same
   setup) shift less (.13 against .19) and score higher (.86 against .71 mean recall); only 42% of
   failing speakers have such a chapter, against 69% of the others.
3. **The models follow the long-term spectrum.** A classifier with no model at all, giving each test
   utterance to the speaker whose training-session average spectrum is nearest, scores .41 (85x
   chance). Its per-speaker recall correlates .70 with the models' mean recall, and it scores .04 on the
   failing speakers. Together with the pause test (pauses carry identity but are not relied on), this
   points to recording-session characteristics present throughout the speech (microphone and room
   colouring, gain, noise floor) together with the voice's own average resonances. The models learn
   them as part of each speaker's identity, so a session that changes them reads as someone else.

![speaker session shift](analysis/results/phase2/figures/speaker_session_shift.png)

4. **The embeddings still tell speakers apart in the new session; they just sit in the wrong place.**
   (`speaker_deep.py probe`; head only, LoRA r8, LoRA r256, full rank, both front ends; all 4,180 test
   utterances.) Test accuracy with the same embeddings and three kinds of speaker prototype:

   | Model (fbank / patch) | Trained class weights | Centroid of 20 training-session utterances | Centroid of 5 utterances from the new session |
   |---|---|---|---|
   | head only | .565 / .766 | .709 / .765 | .980 / .991 |
   | LoRA r8 | .791 / .793 | .802 / .789 | .994 / .994 |
   | LoRA r256 | .827 / .821 | .832 / .823 | .996 / .997 |
   | full rank | .821 / .822 | .820 / .822 | .982 / .983 |

   Five enrolment utterances from the held-out chapter (its dev utterances, not test items) give
   .98-.997 for every model, the frozen random encoder included. A failing speaker's test utterances
   are as tightly clustered as anyone's (cosine to their own test centroid .93-.96), but that cluster
   is far from their training-session centroid (cosine .09-.58, against .89-.99 for the others): a
   coherent, displaced voice, not noise.
5. **Swapping the long-term spectrum shows it is the cause.** Each test utterance's long-term average
   spectrum (its per-bin mean over time) was replaced, leaving the frame-to-frame structure alone:

   | Model (fbank / patch) | As is | Own spectrum removed | Speaker's training-session spectrum (oracle) | Another same-sex speaker's spectrum | ...then predicted as that speaker |
   |---|---|---|---|---|---|
   | head only | .565 / .766 | .012 / .034 | .818 / .971 | .010 / .002 | .57 / .90 |
   | LoRA r8 | .791 / .793 | .198 / .103 | .923 / .955 | .052 / .016 | .51 / .75 |
   | LoRA r256 | .827 / .821 | .313 / .156 | .928 / .961 | .100 / .028 | .45 / .73 |
   | full rank | .821 / .822 | .242 / .161 | .934 / .948 | .082 / .040 | .47 / .65 |

   - Without its long-term spectrum an utterance is almost unidentifiable (.01-.31): the models carry
     speaker identity mostly in it.
   - Giving the held-out session the speaker's training-session spectrum lifts accuracy to .92-.96
     for LoRA and full rank, and head only's to .82 / .97 (macro-F1 .53-.78 to .80-.97). The failing
     speakers go from .00-.11 recall to .51-.87, the others from .63-.93 to .85-.99. This is an oracle (it uses the true speaker), so it is a diagnosis, not
     a method.
   - Giving it another speaker's spectrum makes 45-90% of utterances that speaker. Identity follows the
     long-term spectrum, the patch front end even more than fbank.
   - The models' own errors go to the speaker whose training spectrum is nearest 11-18% of the time
     (chance .5%).

![speaker prototypes and spectrum swaps](analysis/results/phase2/figures/speaker_prototypes_and_spectrum.png)

What this means for the comparison of models: speaker ID on this split measures cross-session
robustness. The .8 ceiling and the roughly 10% of speakers who fail come from LibriSpeech's per-chapter
recording variability, which rank cannot fix: every model, the frozen random encoder included, learns
identity largely as a long-term spectrum, and a session that shifts it moves the whole voice to
another place in the embedding space. The probe also says how to fix it: with a few utterances of the
new session, or with that session's spectrum matched, accuracy is .93-.997. Channel normalisation
during training, augmentation (noise, reverberation, equalisation), more sessions per speaker, or
enrolment from the new session are the standard remedies.

### Checks and caveats

- **Verification.** Rebuilt models reproduce the saved test macro-F1 (largest difference .0024).
- **An unseen bin carries no attribution.** IG on mel bin 79, which the fbank front end never reads
  (README), is 0.0000 for every fbank model. Patch, which does read it, gives it .01-.05.
- **Integrated Gradients completeness.** With the zero baseline the attributions of head only and
  LoRA did not add up to the change in score (gap .12-1.25): that baseline drives the zero-bias W0's
  LayerNorms into a near-zero regime, and more steps or Gauss-Legendre nodes do not help
  (`analysis/attribution.py`, `quadrature`). The silence and blur baselines bring the gap to at most
  .005 for those models. Full rank keeps .01-.23 on intonation, emotion and speaker ID under every
  baseline (phoneme: at most .002). The zero-baseline whole-utterance spectra (`attribution.json`, `*_spectrum.png`) lean
  towards |input| and are close to uniform per mel bin; use the baseline comparison instead.
- **Baselines answer different questions.** The silence baseline gives pauses almost no attribution by
  construction, so the low-energy measures use the blur baseline. The blur baseline keeps the slow
  envelope, so slow cues (a gradual pitch movement) get less than under silence; the ordering of
  models is the same under both.
- **Methods agree only partly.** Grad-CAM at the front end resolves only 19 (fbank) or 9 (patch)
  frequency rows and sees no pitch. For patch it is the least reliable: that front end is one linear
  map of 16-bin patches with no nonlinearity, and in the examples its Grad-CAM often marks silence where
  IG marks the phone (e.g. the /t/ burst). Its spectral profiles correlate weakly with IG (median Spearman
  .23, range -.04 to .89). IG and occlusion band profiles agree well for fbank phoneme LoRA r64 and
  above and full rank (.79-.86) and for fbank full-rank speaker ID (.90), and poorly elsewhere.
- **Samples.** The baseline comparison covers every sampled item (phoneme 1,558, intonation 600,
  emotion 820, speaker ID 836 per model). The example figures show 24 items per front end, chosen so
  that every model is correct. One seed throughout.

## Representations: t-SNE of the train and test sets

`analysis/tsne.py`; figures `analysis/results/phase2/figures/tsne/tsne_<task>_<front end>_<encoder|decoder>.png`,
scores `analysis/results/phase2/tsne_knn.json`. For every task, front end and model (head only, LoRA
r8 ... r256, full rank; base condition), two representations of the same sampled items:
- the encoder output pooled per item, which is what the decoder receives;
- the decoder's last hidden layer, the input of its output layer.

Train and test samples are embedded together (PCA to 50 dimensions, then t-SNE), so the train and test
panels of a model share coordinates. Samples:
- phoneme: 30 segments per phone per split, coloured by manner;
- intonation: 300 phrases per class;
- emotion: 150 clips per class from train, and every test clip;
- speaker ID: 24 speakers, the 12 that fail most and 12 that never fail, 20 utterances per split.

Each title gives the 10-nearest-neighbour accuracy: each test item is labelled by its 10 most similar
training items in the original representation.

| 10-NN accuracy, fbank (patch within .05) | head only | r8 | r16 | r32 | r64 | r128 | r256 | full rank |
|---|---|---|---|---|---|---|---|---|
| phoneme, encoder | .08 | .56 | .60 | .64 | .65 | .69 | .66 | .91 |
| phoneme, decoder | .42 | .69 | .74 | .76 | .78 | .80 | .81 | .93 |
| intonation, encoder | .37 | .94 | .94 | .94 | .94 | .94 | .94 | .94 |
| emotion, encoder | .39 | .59 | .61 | .62 | .62 | .61 | .62 | .62 |
| emotion, decoder | .54 | .60 | .62 | .61 | .60 | .62 | .61 | .63 |
| speaker ID, decoder | .54 | .50 | .50 | .51 | .50 | .50 | .50 | .51 |

- **Phoneme.** The random encoder has no phone structure (.08). LoRA's encoder output is a continuum
  ordered by manner: vowels on one side, stops, fricatives, affricates and nasals on the other. Phones
  overlap within it (.56-.69, rising with rank), and the decoder sharpens it (.69-.81). Full rank's
  encoder output is already about 39 separate phone clusters (.91). The full-rank advantage is an
  encoder that separates phones itself; LoRA's encoder delivers manner, and the decoder does the rest.
- **Intonation.** The random encoder has no structure (.37). From LoRA r8 upward the encoder output
  forms three regions, with level between rise and fall, the natural order of a pitch movement. Test
  items fall on the training regions (.92-.94 at every rank): one adapter of the smallest rank
  suffices, as the F1 curve showed.
- **Emotion.** The training clips form clean clusters per emotion from r16 upward, and anger stays
  separate on the test set too. The test clips (unseen actors) spread between the other clusters
  (disgust, fear, sadness, neutral), so the 10-NN accuracy stays at about .60 for every model. The
  limit is generalisation to new actors, not separability of the training data.
- **Speaker ID.** The test panel draws an arrow from each speaker's training centre to its test centre.
  Speakers that never fail have their test utterances on top of their training cluster, so their arrows
  barely show. Failing speakers' test utterances form an equally tight cluster somewhere else (long
  arrows), at every rank and for full rank: the displaced voice of the probe above. The 10-NN accuracy
  is .50 by construction (half the speakers were chosen because they fail).

![t-SNE phoneme fbank encoder](analysis/results/phase2/figures/tsne/tsne_phoneme_fbank_encoder.png)

![t-SNE speaker ID fbank decoder](analysis/results/phase2/figures/tsne/tsne_speaker_id_fbank_decoder.png)

## Next

- Done 2026-11-02: IG from silence and blur baselines with per-item segment profiles (above), and
  the speaker-ID pause test (above).
- More IG steps (or a finer path near the input) for the full-rank emotion and intonation models,
  whose completeness gap stays at .06-.23.
- Run the like-for-like comparison: pre-trained encoders (WavLM Base+ 95M, WavLM Large 317M) through
  this pipeline and these attribution tools.
