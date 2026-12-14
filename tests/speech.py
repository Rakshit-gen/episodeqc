"""Speech-like test audio: syllables of shaped noise with pauses between phrases.

White noise is a poor stand-in for speech when testing spectra and
fingerprints, because every stretch of it looks the same. Here each 120 ms
"syllable" gets its own random formant peaks and level, so different
stretches really differ, and the same stretch copied really matches.
"""

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt


def speech(seconds=20.0, rate=48000, seed=0, level=0.1, top=None):
    rng = np.random.default_rng(seed)
    out = np.zeros(round(seconds * rate))
    pos = 0
    while pos < len(out):
        if rng.random() < 0.12:  # pause between phrases
            pos += int(rng.uniform(0.25, 0.6) * rate)
            continue
        n = int(rng.uniform(0.08, 0.2) * rate)
        x = rng.standard_normal(n)
        y = np.zeros(n)
        if rng.random() < 0.2:  # a fricative: "s", "sh", "f" reach well past 10 kHz
            lo = rng.uniform(3000, 6000)
            y += sosfilt(butter(4, lo, "highpass", fs=rate, output="sos"), x) * 0.5
        for _ in range(3):
            f = rng.uniform(250, 3500)
            sos = butter(2, [f * 0.85, f * 1.15], "bandpass", fs=rate, output="sos")
            y += sosfilt(sos, x) * rng.uniform(0.3, 1.0)
        y *= np.hanning(n) * rng.uniform(0.4, 1.0)
        end = min(len(out), pos + n)
        out[pos:end] += y[: end - pos]
        pos = end
    out *= level / (np.sqrt(np.mean(out**2)) + 1e-12)
    if top:  # rendered at 2 * top Hz and resampled up, like a 22.05 or 24 kHz TTS voice
        out = resample_poly(resample_poly(out, 2 * top, rate), rate, 2 * top)[: len(out)]
    return out
