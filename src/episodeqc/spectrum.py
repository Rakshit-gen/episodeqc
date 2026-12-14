"""Short-time spectrum of the mono mix, kept small.

Two things survive the pass:

- the long-term average spectrum (one row of bins), for bandwidth and timbre,
  from back-to-back 80 ms frames at the file's own rate
- a 32-bit fingerprint every 20 ms, for finding the same audio twice, from
  320 ms windows of a copy decimated to 5-10 kHz

The fingerprint is the one from Haitsma and Kalker (2002): 33 log-spaced
bands from 300 to 2000 Hz, and each bit says whether the energy difference
between two neighbouring bands went up or down since the previous frame.
It survives level changes and re-encoding, and two different stretches of
speech agree on about half the bits, like coin flips.
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt

HOP_SECONDS = 0.02  # 20 ms: a whole number of samples at every common rate
FP_WINDOW_HOPS = 16  # 320 ms windows: a copy shifted by part of a hop still matches
LTAS_SECONDS = 0.08
FP_LOW, FP_HIGH, FP_BANDS = 300.0, 2000.0, 33
FP_MIN_RATE = 5000  # the fingerprint only needs up to 2 kHz, so it runs on a decimated copy
QUIET_DB = -50.0  # frames below this are not fingerprinted: silence matches all silence


@dataclass
class Spectrum:
    rate: int
    hop: float  # seconds between fingerprint frames
    ltas: np.ndarray  # mean power per FFT bin, over the whole file
    freqs: np.ndarray  # Hz per bin
    fp: np.ndarray  # uint32 per frame
    fp_valid: np.ndarray  # bool per frame: loud enough to compare


def _decimation(rate: int, hop: int) -> int:
    """Largest factor that divides the hop and keeps the rate over FP_MIN_RATE."""
    return max(f for f in range(1, hop + 1) if hop % f == 0 and rate / f >= FP_MIN_RATE)


class SpectrumAnalyzer:
    def __init__(self, rate: int):
        self.rate = rate
        hop = max(1, round(rate * HOP_SECONDS))
        self.hop_seconds = hop / rate

        # Long-term spectrum: plain back-to-back 80 ms frames at the full rate.
        self.n = max(2, round(rate * LTAS_SECONDS))
        self.window = np.hanning(self.n)
        self.freqs = np.fft.rfftfreq(self.n, 1 / rate)
        self._lbuf = np.zeros(0)
        self._ltas = np.zeros(len(self.freqs))
        self._lframes = 0

        # Fingerprint: low-pass, keep every f-th sample, then 320 ms windows every hop.
        self.factor = _decimation(rate, hop)
        drate = rate / self.factor
        self.dhop = hop // self.factor
        self.dn = self.dhop * FP_WINDOW_HOPS
        self.dwindow = np.hanning(self.dn)
        dfreqs = np.fft.rfftfreq(self.dn, 1 / drate)
        edges = np.geomspace(FP_LOW, min(FP_HIGH, drate / 2 * 0.9), FP_BANDS + 1)
        self.band_starts = np.searchsorted(dfreqs, edges[:-1])
        self.band_stop = int(np.searchsorted(dfreqs, edges[-1]))
        self._sos = butter(8, drate / 2 * 0.9, fs=rate, output="sos") if self.factor > 1 else None
        self._zi = None if self._sos is None else np.zeros((self._sos.shape[0], 2))
        self._phase = 0  # input samples to skip before the next kept one
        self._dbuf = np.zeros(0)
        self._prev = None  # band-difference row of the previous frame
        self._fp: list[np.ndarray] = []
        self._valid: list[np.ndarray] = []
        self._quiet = 10 ** (QUIET_DB / 10)

    def feed(self, mono: np.ndarray) -> None:
        self._feed_ltas(mono)
        if self._sos is not None:
            low, self._zi = sosfilt(self._sos, mono, zi=self._zi)
            kept = low[self._phase :: self.factor]
            self._phase = (self._phase - len(mono)) % self.factor
        else:
            kept = mono
        self._feed_fp(kept)

    def _feed_ltas(self, mono: np.ndarray) -> None:
        buf = np.concatenate([self._lbuf, mono])
        count = len(buf) // self.n
        if count:
            frames = buf[: count * self.n].reshape(count, self.n) * self.window
            self._ltas += (np.abs(np.fft.rfft(frames, axis=1)) ** 2).sum(axis=0)
            self._lframes += count
        self._lbuf = buf[count * self.n :]

    def _feed_fp(self, x: np.ndarray) -> None:
        buf = np.concatenate([self._dbuf, x])
        count = (len(buf) - self.dn) // self.dhop + 1 if len(buf) >= self.dn else 0
        if count <= 0:
            self._dbuf = buf
            return
        frames = np.lib.stride_tricks.sliding_window_view(buf, self.dn)[:: self.dhop][:count]
        self._dbuf = buf[count * self.dhop :]
        power = np.abs(np.fft.rfft(frames * self.dwindow, axis=1)) ** 2
        bands = np.add.reduceat(power[:, : self.band_stop], self.band_starts, axis=1)
        diff = np.diff(np.log(bands + 1e-20), axis=1)  # (count, 32)
        prev = diff[:1] if self._prev is None else self._prev
        bits = (diff - np.concatenate([prev, diff[:-1]])) > 0
        self._prev = diff[-1:]
        self._fp.append(np.packbits(bits, axis=1, bitorder="little").view("<u4")[:, 0])
        # Judge loudness on the middle hop of the window, so a frame's verdict
        # belongs to the moment it stands for.
        mid = frames[:, (self.dn - self.dhop) // 2 : (self.dn + self.dhop) // 2]
        self._valid.append(np.mean(mid**2, axis=1) > self._quiet)

    def finish(self) -> Spectrum:
        ltas = self._ltas / max(self._lframes, 1) / (self.window**2).sum()
        return Spectrum(
            rate=self.rate,
            hop=self.hop_seconds,
            ltas=ltas,
            freqs=self.freqs,
            fp=np.concatenate(self._fp) if self._fp else np.zeros(0, np.uint32),
            fp_valid=np.concatenate(self._valid) if self._valid else np.zeros(0, bool),
        )


def _db(x):
    with np.errstate(divide="ignore"):
        return 10 * np.log10(x)


BANDWIDTH_STEP = 250.0  # Hz
ABOVE_FLOOR_DB = 30.0
MIN_REL_DB = -60.0  # dB under the loudest band


def bandwidth(sp: Spectrum) -> float:
    """Highest frequency the audio really reaches, in Hz.

    A voice rendered at 22.05 kHz and saved at 48 kHz, or squeezed through a
    low-bitrate encoder, has content up to some frequency and next to nothing
    above it. We take the floor as the level of the top kilohertz, and the
    bandwidth as the top of the highest 250 Hz band that is both 30 dB over
    that floor and within 60 dB of the loudest band (resampler images and
    encoder noise sit lower than that). When the top kilohertz itself has
    content, nothing stands 30 dB over it and the answer is the Nyquist
    frequency.
    """
    nyq = sp.rate / 2
    edges = np.arange(1000.0, nyq + 1, BANDWIDTH_STEP)
    if len(edges) < 8 or not sp.ltas.any():
        return nyq
    idx = np.searchsorted(sp.freqs, edges)
    e = _db(np.add.reduceat(sp.ltas, idx)[:-1])
    e = np.maximum(e - e.max(), -200.0)  # relative to the loudest band; digital zero is -200
    floor = float(np.median(e[-4:]))
    need = max(floor + ABOVE_FLOOR_DB, MIN_REL_DB)
    over = np.flatnonzero(e >= need)
    if not len(over):
        return nyq
    top = float(edges[over[-1] + 1])
    # Content into the last kilohertz is just the converter's anti-alias slope.
    return nyq if top >= nyq - 1000 else top


SHAPE_EDGES = 1000 * 2 ** (np.arange(-10, 10) / 3)  # third octaves
SHAPE_LOW, SHAPE_HIGH = 100.0, 8000.0


def shape(sp: Spectrum) -> list[float]:
    """Third-octave levels from 100 Hz to 8 kHz, in dB around their own mean.

    Level is taken out, so two episodes of the same voice and mix have the
    same shape whether one is louder or not.
    """
    edges = SHAPE_EDGES[(SHAPE_EDGES >= SHAPE_LOW) & (SHAPE_EDGES <= SHAPE_HIGH)]
    edges = edges[edges < sp.rate / 2]
    idx = np.searchsorted(sp.freqs, edges)
    if len(edges) < 2 or not sp.ltas.any():
        return []
    levels = np.maximum(_db(np.add.reduceat(sp.ltas, idx)[:-1]), -200.0)
    return [round(float(v), 2) for v in levels - levels.mean()]


def shape_centers(rate: int) -> list[float]:
    edges = SHAPE_EDGES[(SHAPE_EDGES >= SHAPE_LOW) & (SHAPE_EDGES <= SHAPE_HIGH)]
    edges = edges[edges < rate / 2]
    return [float(np.sqrt(a * b)) for a, b in zip(edges[:-1], edges[1:], strict=True)]
