# Phase 2 findings: what the models use from the input

Seed 0, the Phase 1 models ([PHASE-1_FINDINGS.md](PHASE-1_FINDINGS.md)), analysed 2026-11-02. Code:
`analysis/` (attribution, confusion, figures, summary, rank_plot). Summaries:
`analysis/results/phase2/attribution.json`, `analysis/results/phase2/confusion.json`. Figures: `analysis/results/phase2/figures/`;
the full set of example figures (88 files) is in `~/SAL_Project/runs/attribution/figures/`.

## Summary

- **Errors follow phonetics.** 55-62% of phoneme errors keep the true phone's manner (chance about
  23%). Their articulatory distance is 0.14-0.15 of PanPhon's 24 features, against 0.24 by chance.
  - **Head only** keeps voicing in 68% of its errors but crosses place freely.
  - **Full rank** fixes place (54% of its errors keep it, chance 35%). Its remaining errors are
    mostly voicing pairs (D/T, Z/S): only 53% of them keep voicing, about chance.
  - **Vowels** are the hardest manner class at every rank. Stops gain most from rank.
- **Inside a phone, every model reads the textbook cues.**
  - Vowels: F1/F2 (300-1500 Hz).
  - Sibilants: frication (39-44% of the segment's attribution above 4 kHz, where 25% of the mel
    bins are).
  - Nasals and glides: about 300 Hz.
  - Stops: broadband burst plus closure. Full rank adds weight below 200 Hz, the voice bar.

  What rank changes is where in time the models look, not which frequencies.
- **More trainable rank means more focus on the segment and less on silence.**
  - Per-frame attribution inside the target phone is 4.5-6x the utterance average for head
    only, 6-8x for LoRA, 9x for full rank.
  - Full rank moves weight from far context to the ±150 ms around the phone.
  - Removing the phone's own frames, or everything except them, both drop accuracy to 7-30%. So
    every model uses the segment and its context together.
- **Emotion: head only and LoRA also use silence.** On CREMA-D's leading and trailing silence,
  head only puts attribution in proportion to duration (55% of it), LoRA slightly less, and full
  rank only a third of that.
- **Intonation is read from pitch, at the phrase end.** For every model, removing the two pitch
  channels drops accuracy to chance (.33), and so does removing the final 300 ms (the label window).
  Removing the first 300 ms changes nothing. Full rank puts 66-69% of its attribution in the final
  300 ms; LoRA 32-38%; head only 15%.
- **Speaker ID uses the lowest and highest bands, and pauses.**
  - Masking 42-279 Hz or 5.7-7.7 kHz costs head only .32 and .27 accuracy, LoRA r8 .15 and .09.
    Larger ranks spread the evidence and no single band matters much.
  - Every model draws on low-energy frames 1.1-1.7x more than their duration implies. That points
    to recording-channel cues, which fits the 10% of speakers with zero recall on an unseen chapter.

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
  channels, with the training-mean frame as baseline and 64 steps.
- **Grad-CAM** (Selvaraju et al., 2017) at the front end's last time x frequency layer.
- **Occlusion** (Zeiler and Fergus, 2014): mel bands, the pitch channels, the phone segment, its
  context, and the first or final 300 ms are set to the mean.

Every model was rebuilt from W0 and `best.pt` and rescored on its whole test split; all 40 match
their saved test macro-F1 within 0.0024.

**Reading the example figures.** One figure per example item, two columns on one time axis. Each
column starts with the waveform and a spectrogram (4 ms window, 0-8 kHz), with nothing drawn on
either; the target phone and its time span are in the title. Below them, one row per model (head
only, LoRA r8, r64, r256, full rank), on the spectrogram's frequency axis, so a row reads across both
methods:

- **Left column, Integrated Gradients**, signed. Each cell is one 10 ms frame x one mel bin of the
  model's input. Red means that cell raised the model's score for the class it predicted (relative to
  the average-speech baseline); blue means it lowered it; white means it did not matter. The palette
  is diverging (red-white-blue) because the quantity has a sign.
- **Right column, Grad-CAM**. It weights the front end's last time-frequency feature maps by their
  average gradient for the predicted class and keeps the positive part, so it is never negative. The
  palette is sequential (black = 0, bright = most). It is coarser than IG (40 ms x 19 frequency rows
  for fbank, x 9 patches for patch) and cannot see the pitch channels.

Each model row is scaled to its own maximum (IG: its 99.5th percentile of |IG|). Rows show where a
model looks, not how strongly one model relies on the input compared with another.

Every example is an item that all five models classify correctly, chosen from the saved per-item
predictions of all ten models, fbank and patch (24-52% of the sampled items qualify, depending on the task); fbank and patch figures show the same items. Each title gives the
correct label and the predicted label, and each row repeats its model's prediction. The maps
explain correct decisions only.

### Phoneme

**Where in time** (share of |IG| / density relative to an even spread; fbank; patch is similar):

| Model | Inside the phone | 1-5 frames (<= 50 ms) | 6-15 (<= 150 ms) | 16-30 (<= 300 ms) | > 300 ms |
|---|---|---|---|---|---|
| head only | .08 / 6.1x | .04 / 2.5x | .06 / 1.6x | .08 / 1.6x | .73 / 0.8x |
| LoRA r8 | .09 / 6.7x | .07 / 3.9x | .06 / 1.7x | .06 / 1.2x | .71 / 0.8x |
| LoRA r64 | .11 / 7.5x | .08 / 4.8x | .07 / 2.0x | .06 / 1.2x | .68 / 0.8x |
| LoRA r256 | .11 / 7.7x | .09 / 5.0x | .07 / 2.1x | .06 / 1.2x | .67 / 0.8x |
| full rank | .14 / 9.2x | .11 / 6.6x | .12 / 3.4x | .10 / 2.0x | .53 / 0.6x |

**Occlusion of the segment and its context.** Accuracy on the sampled items:

| Model | Intact | Phone removed (context only) | Context removed (phone only) |
|---|---|---|---|
| head only (fbank / patch) | .61 / .64 | .07 / .10 | .11 / .16 |
| LoRA r8 | .81 / .80 | .13 / .13 | .14 / .12 |
| LoRA r256 | .86 / .87 | .18 / .16 | .22 / .19 |
| full rank | .93 / .93 | .25 / .28 | .30 / .25 |

Full rank names the right phone from its context alone a quarter of the time (chance about 3%):
coarticulation and phonotactics.

**Where in frequency, inside the phone.** Share of the segment's |IG| (±2 frames) per region, from
the stored example maps (3 per phone), fbank. Mel bins per region are .20 / .14 / .19 / .22 / .25.

| Group (n) | Model | < 500 Hz | 0.5-1 k | 1-2 k | 2-4 k | 4-8 k | Correlation with the segment's spectrum |
|---|---|---|---|---|---|---|---|
| vowel (45) | head only | .20 | .18 | .22 | .21 | .19 | .53 |
| | LoRA r8 | .21 | .19 | .22 | .20 | .18 | .59 |
| | full rank | .21 | .19 | .25 | .20 | .15 | .80 |
| sibilant (12) | head only | .15 | .09 | .09 | .22 | .44 | .69 |
| | LoRA r8 | .17 | .10 | .11 | .22 | .40 | .68 |
| | full rank | .16 | .08 | .11 | .24 | .41 | .78 |
| nasal (9) | head only | .23 | .12 | .15 | .24 | .26 | .14 |
| | full rank | .22 | .14 | .17 | .25 | .23 | .32 |
| stop (18) | head only | .22 | .12 | .18 | .23 | .25 | .03 |
| | full rank | .25 | .12 | .18 | .23 | .23 | .20 |

![phoneme segment spectra](analysis/results/phase2/figures/phoneme_segment_spectra_fbank.png)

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
| head only | .60 | .33 | .36 | .42 | .56 | .16 (1.0x) | .16 |
| LoRA r8 | .94 | .33 | .77 | .35 | .93 | .36 (2.9x) | .24 |
| LoRA r256 | .94 | .33 | .78 | .37 | .93 | .38 (3.0x) | .24 |
| full rank | .93 | .33 | .93 | .33 | .93 | .69 (5.9x) | .72 |

Patch is the same pattern; its LoRA models lose almost nothing without mel (.91-.93). The trained
models read the pitch contour inside the window the labels were computed from. Full rank ignores the
log-mel input: removing it costs nothing, and its Grad-CAM at the mel front end is zero for a quarter
of the fbank items.

![rise](analysis/results/phase2/figures/examples/intonation_fbank_item0400_rise.png)

### Emotion

| Model (fbank) | Accuracy | Pitch removed | Mel removed | IG on pitch channels | IG on low-energy frames / their share |
|---|---|---|---|---|---|
| head only | .54 | .39 | .22 | .16 | .58 / .55 (1.05x) |
| LoRA r8 | .60 | .38 | .29 | .21 | .47 / .55 (0.85x) |
| LoRA r256 | .61 | .40 | .28 | .22 | .47 / .55 (0.84x) |
| full rank | .62 | .54 | .25 | .14 | .19 / .55 (0.34x) |

The spectrum carries most of the evidence and pitch adds to it. No single 10-bin band matters,
because the evidence is spread across bands. In time, head only spreads over the whole clip,
silence included. LoRA puts more on the speech in the middle of the clip. Full rank puts 0.81 of
its attribution on the middle 60% of the clip and 0.07 on the first and last tenths.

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
detail (high band) are, which are classic speaker cues. On the example maps every model gives
low-energy frames 1.1-1.7x their duration share, so pauses carry information. That is consistent
with recording-session cues and with some speakers failing entirely on an unseen chapter.

### Checks and caveats

- **Verification.** Rebuilt models reproduce the saved test macro-F1 (largest difference .0024).
- **An unseen bin carries no attribution.** IG on mel bin 79, which the fbank front end never reads
  (README), is 0.0000 for every fbank model. Patch, which does read it, gives it .01-.05.
- **Integrated Gradients completeness gap.** The gap |sum IG - (f(x) - f(0))| / |f(x) - f(0)|
  differs by model:
  - full rank: median .007-.25;
  - head only and LoRA: .12-1.25.

  The cause is the baseline. With W0's zero biases, the all-mean input gives LayerNorm an almost-zero
  vector. Along the path, its output switches on within alpha of about 1e-3, faster than any uniform
  grid resolves; 256 steps or Gauss-Legendre nodes do not close the gap (`analysis/attribution.py`,
  `quadrature`).

  The attribution maps barely move between integration rules (profile correlation of at least .97
  across 6 rules on the test items), but sums over all frames lean towards |input| for those models:
  their whole-utterance spectra are close to uniform per mel bin. So:
  - spectral claims above use segment-restricted profiles and occlusion, which is causal;
  - temporal claims are backed by occlusion of the segment, its context and the final 300 ms.
- **Methods agree only partly.** Grad-CAM at the front end resolves only 19 (fbank) or 9 (patch)
  frequency rows and sees no pitch. For patch it is the least reliable: that front end is one linear
  map of 16-bin patches with no nonlinearity, and in the examples its Grad-CAM often marks silence where
  IG marks the phone (e.g. the /t/ burst). Its spectral profiles correlate weakly with IG (median Spearman
  .23, range -.04 to .89). IG and occlusion band profiles agree well for fbank phoneme LoRA r64 and
  above and full rank (.79-.86) and for fbank full-rank speaker ID (.90), and poorly elsewhere.
- **Small samples where noted.** Segment spectra and the low-energy shares come from the stored
  example maps: 117 phoneme, 18 emotion, 9 intonation and 12 speaker items per model. One seed.

## Next

- Re-run IG with a non-degenerate baseline (blurred input or a silence frame), and store
  segment-restricted profiles for every item rather than the examples only.
- Test the speaker-ID channel hypothesis: score held-out chapters with pauses removed.
- Run the like-for-like comparison: pre-trained encoders (WavLM Base+ 95M, WavLM Large 317M) through
  this pipeline and these attribution tools.
