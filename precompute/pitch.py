"""Two-pass, speaker-adaptive Praat pitch (autocorrelation method).

Pass 1 uses a wide 60-700 Hz range on a sample of the speaker's audio; pass 2 reruns
every utterance with floor = 0.75 * q25 and ceiling = k * q75 of the pass-1 voiced F0
(De Looze & Hirst, 2008), which removes most octave jumps. k = 1.5 for read speech
and 2.0 for acted emotional speech, whose excursions are wider.
"""
import numpy as np
import parselmouth

WIDE = (60.0, 700.0)


def praat_f0(samples, sr, floor, ceiling):
    """-> (frame_times, f0_hz with 0 = unvoiced, voicing strength), or None if too short."""
    snd = parselmouth.Sound(np.asarray(samples, dtype=np.float64) / 32768.0, sampling_frequency=sr)
    try:
        p = snd.to_pitch_ac(time_step=0.01, pitch_floor=floor, pitch_ceiling=ceiling)
    except parselmouth.PraatError:
        return None
    sel = p.selected_array
    return np.asarray(p.xs()), sel["frequency"], sel["strength"]


def speaker_range(samples_list, sr, ceiling_factor, max_seconds=120.0):
    """Pass 1 on up to `max_seconds` of a speaker's audio -> (floor, ceiling) for pass 2."""
    voiced, used = [], 0.0
    for x in samples_list:
        r = praat_f0(x, sr, *WIDE)
        if r is not None:
            voiced.append(r[1][r[1] > 0])
        used += len(x) / sr
        if used >= max_seconds:
            break
    v = np.concatenate(voiced) if voiced else np.zeros(0)
    if len(v) < 200:  # too little voicing to trust the statistics
        return WIDE
    q25, q75 = np.percentile(v, [25, 75])
    return float(max(50.0, 0.75 * q25)), float(min(800.0, ceiling_factor * q75))


def to_fbank_frames(result, n):
    """Map Praat frames onto fbank frame centres (12.5 + 10k ms) -> (n, 2) [f0, strength]."""
    out = np.zeros((n, 2), np.float32)
    if result is None or len(result[0]) == 0:
        return out
    xs, f0, strength = result
    idx = np.rint((0.0125 + 0.01 * np.arange(n) - xs[0]) / 0.01).astype(np.int64)
    ok = (idx >= 0) & (idx < len(xs))
    out[ok, 0], out[ok, 1] = f0[idx[ok]], strength[idx[ok]]
    return out
