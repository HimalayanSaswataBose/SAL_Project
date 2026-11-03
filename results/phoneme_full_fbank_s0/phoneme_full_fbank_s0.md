# Phoneme Classification — Full Training Baseline

## Experiment configuration

| Parameter | Value |
|---|---|
| Task | Phoneme identification |
| Dataset | LibriSpeech train-clean-100 / dev-clean / test-clean |
| Number of classes | 39 ARPAbet |
| Training segments | 3,528,037 |
| Development segments | 193,644 |
| Test segments | 189,327 |
| Encoder | d1024_L4 |
| Frontend | Fbank |
| Training mode | Full fine-tuning (no LoRA) |
| Seed | 0 |
| Learning rate | 3e-4 |
| Maximum steps | 20,000 |
| Training frame budget | 16,000 |
| Evaluation interval | 1,000 |
| Early-stopping patience | 5 |

## Final results

| Metric | Score |
|---|---:|
| Best development macro-F1 | 94.1675% |
| Test accuracy | 93.4051% |
| Test macro-F1 | **94.0068%** |
| Best checkpoint step | 20,000 |

## Per-phoneme observations

| Observation | Phoneme | F1 |
|---|---|---:|
| Lowest F1 | IH | 87.19% |
| Second-lowest | UH | 88.02% |
| Third-lowest | D | 89.79% |
| Strong performance | K | 97.52% |
| Strong performance | AY | 97.39% |
| Strong performance | SH | 97.37% |

## Artifacts

- Best checkpoint: `runs/phoneme/full_fbank_s0/best.pt`
- Configuration: `runs/phoneme/full_fbank_s0/config.json`
- Raw evaluation results: `runs/phoneme/full_fbank_s0/results.json`
- Training log: `data/reports/phoneme_full_fbank.log`
- Epoch history: `runs/phoneme/full_fbank_s0/epochs.jsonl`

## Notes

This experiment is the full-training, Fbank baseline. All 102,293,248 encoder parameters were trainable. No LoRA adapters, VICReg objective, or masked reconstruction objective were enabled.

The reported test metrics were produced by loading the best development checkpoint and evaluating it on the held-out test set.

Further work: compare against LoRA rank sweeps under matching evaluation conditions, inspect the 39-class confusion matrix, and evaluate additional encoder configurations.