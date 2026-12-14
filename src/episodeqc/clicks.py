"""Clicks: one-sample jumps in the waveform.

Where a pipeline glues takes or TTS sentences together without a crossfade,
the waveform jumps from one value to another in a single sample. That jump
shows up as a spike in the fourth difference of the signal, much bigger
than anything around it. Speech, even a sharp "s", changes smoothly over
many samples, and each difference shrinks it further, so its fourth
difference stays near its neighbours'. (Second differences, tried first,
flagged hundreds of ordinary TTS syllable onsets; see scripts/eval.py.)

We keep the largest fourth difference in each 2 ms block (500 numbers a
second) and, at the end, call a block a click when it is CLICK_RATIO times
the median of the blocks around it and above an absolute floor, so hiss in
silence never counts.
"""

import numpy as np
from scipy.ndimage import median_filter

BLOCK_SECONDS = 0.002
NEIGHBOURS = 21  # blocks in the median window: about 40 ms
CLICK_RATIO = 12.0
ORDER = 4
MIN_STEP = 0.017  # smallest jump we look for, in full scale: about -35 dBFS
MIN_PEAK = 3 * MIN_STEP  # a step of size s gives a fourth difference of 3s


class ClickFinder:
    def __init__(self, rate: int):
        self.block = max(4, round(rate * BLOCK_SECONDS))
        self._prev = np.zeros(0)  # last ORDER samples, for the difference
        self._carry = np.zeros(0)  # differences of a partial block
        self._peaks: list[np.ndarray] = []

    def feed(self, mono: np.ndarray) -> None:
        x = np.concatenate([self._prev, mono])
        self._prev = x[-ORDER:]
        d = np.concatenate([self._carry, np.abs(np.diff(x, n=ORDER))])
        n = len(d) // self.block
        if n:
            self._peaks.append(d[: n * self.block].reshape(n, self.block).max(axis=1))
        self._carry = d[n * self.block :]

    def finish(self) -> np.ndarray:
        """Sample positions of clicks (to the block), in order."""
        if not self._peaks:
            return np.zeros(0, dtype=np.int64)
        peaks = np.concatenate(self._peaks)
        local = median_filter(peaks, size=NEIGHBOURS, mode="nearest")
        hits = np.flatnonzero((peaks > CLICK_RATIO * local) & (peaks > MIN_PEAK))
        # A step at a block edge lights up both blocks: count it once.
        hits = hits[np.diff(hits, prepend=-2) > 1]
        return hits * self.block + ORDER // 2
