"""Kaldi-compatible log-mel filterbank in numpy (matches torchaudio.compliance.kaldi.fbank).

Re-implemented without torch because the login node caps a session at 2 GiB and
importing torch alone costs ~350 MiB. `python -m precompute.fbank <tar>` checks this
against torchaudio on real utterances.

Settings: 16 kHz, 25 ms povey window, 10 ms shift, snip_edges framing, DC removal,
pre-emphasis 0.97, 512-point power spectrum, 80 mel bins over 20-8000 Hz, no dither.
Frame k is centred at 12.5 + 10k ms.
"""
import numpy as np

SR, WIN, HOP, NFFT, N_MELS = 16000, 400, 160, 512, 80
EPS = float(np.finfo(np.float32).eps)


def n_frames(n_samples):
    return 0 if n_samples < WIN else 1 + (n_samples - WIN) // HOP


def _mel(f):
    return 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_banks(n_mels=N_MELS, nfft=NFFT, sr=SR, low=20.0, high=SR / 2):
    width = sr / nfft
    lo, hi = _mel(low), _mel(high)
    delta = (hi - lo) / (n_mels + 1)
    b = np.arange(n_mels)[:, None]
    left, center, right = lo + b * delta, lo + (b + 1) * delta, lo + (b + 2) * delta
    mel = _mel(width * np.arange(nfft // 2))[None, :]
    banks = np.maximum(0.0, np.minimum((mel - left) / (center - left), (right - mel) / (right - center)))
    return np.pad(banks, ((0, 0), (0, 1)))  # Nyquist bin gets zero weight, as in Kaldi


_BANKS = mel_banks().T  # (257, 80)
_WINDOW = np.hanning(WIN) ** 0.85  # povey window (symmetric Hann ^ 0.85)


def fbank(samples: np.ndarray) -> np.ndarray:
    """samples: 1-D int16 (or int16-scaled float) audio at 16 kHz -> (n_frames, 80) float32."""
    x = np.asarray(samples, dtype=np.float64)
    n = n_frames(len(x))
    if n == 0:
        return np.zeros((0, N_MELS), np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP][:n].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1].copy()
    frames[:, 0] -= 0.97 * frames[:, 0]
    frames *= _WINDOW
    power = np.abs(np.fft.rfft(frames, n=NFFT, axis=1)) ** 2
    return np.log(np.maximum(power @ _BANKS, EPS)).astype(np.float32)


if __name__ == "__main__":
    import io
    import sys
    import tarfile

    import soundfile as sf
    import torch
    import torchaudio

    worst, checked = 0.0, 0
    with tarfile.open(sys.argv[1], "r|") as tf:
        for m in tf:
            if not m.name.endswith(".flac"):
                continue
            x, _ = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype="int16")
            ref = torchaudio.compliance.kaldi.fbank(torch.from_numpy(x.astype(np.float32))[None],
                                                    num_mel_bins=80, dither=0.0).numpy()
            ours = fbank(x)
            assert ours.shape == ref.shape, (ours.shape, ref.shape)
            worst = max(worst, float(np.abs(ours - ref).max()))
            checked += 1
            if checked == 20:
                break
    print(f"{checked} utterances: max |numpy - torchaudio| = {worst:.2e} (log-mel units)")
