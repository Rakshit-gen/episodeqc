"""The same audio twice: inside one episode, or across two.

A TTS or editing pipeline that retries a paragraph can leave it in twice.
An upload job can publish episode 41 again as episode 42. Both show up as
two fingerprint sequences (see spectrum.py) that agree for a long stretch
at a fixed offset.

Matching works in two steps. Frames whose 32-bit fingerprints are exactly
equal vote for an offset (lag). For the offsets with enough votes we
compare every aligned frame pair by the share of bits that differ, smooth
that over half a second, and keep the stretches where it stays below
MAX_BIT_ERRORS. Unrelated audio differs in about half the bits; a copy,
even a re-encoded one shifted by part of a frame, in far fewer.
"""

import numpy as np

MAX_BIT_ERRORS = 0.3
SMOOTH_FRAMES = 25  # 0.5 s at 20 ms frames
MAX_OCCURRENCES = 8  # a fingerprint seen more often than this is a drone or a loop: no vote
MAX_LAGS = 40
MIN_SELF_LAG_SECONDS = 1.0

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def bit_errors(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fraction of the 32 bits that differ, per frame."""
    z = np.bitwise_xor(x.astype(np.uint32), y.astype(np.uint32))
    return _POPCOUNT[z.view(np.uint8)].reshape(-1, 4).sum(axis=1) / 32.0


def _votes(a, va, b, vb) -> tuple[np.ndarray, np.ndarray]:
    """(index in a, index in b) for every pair of valid frames with equal fingerprints."""
    ib = np.flatnonzero(vb)
    order = np.argsort(b[ib], kind="stable")
    keys, pos_b = b[ib][order], ib[order]
    ia = np.flatnonzero(va)
    lo = np.searchsorted(keys, a[ia], "left")
    hi = np.searchsorted(keys, a[ia], "right")
    n = hi - lo
    keep = (n > 0) & (n <= MAX_OCCURRENCES)
    ia, lo, n = ia[keep], lo[keep], n[keep]
    if not len(ia):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    first = np.repeat(np.cumsum(n) - n, n)
    within = np.arange(n.sum()) - first
    return np.repeat(ia, n), pos_b[np.repeat(lo, n) + within]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True))


def _match_at(a, va, b, vb, lag: int, min_frames: int) -> list[tuple[int, int, int]]:
    """Stretches where a[i] matches b[i - lag]: (start in a, start in b, frames)."""
    lo, hi = max(0, lag), min(len(a), len(b) + lag)
    if hi - lo < min_frames:
        return []
    i = np.arange(lo, hi)
    err = bit_errors(a[i], b[i - lag])
    both = va[i] & vb[i - lag]
    # Silence inside a copied stretch (a pause between lines) neither helps nor
    # breaks the match: average only over frames with sound in both.
    k = np.ones(SMOOTH_FRAMES)
    total = np.convolve(np.where(both, err, 0.0), k, "same")
    count = np.convolve(both.astype(float), k, "same")
    with np.errstate(invalid="ignore", divide="ignore"):
        smooth = total / count
    # Where there is too little sound to judge, carry on with the last verdict,
    # so a pause inside a copied stretch does not cut it in two.
    judged = count >= SMOOTH_FRAMES / 4
    last = np.maximum.accumulate(np.where(judged, np.arange(len(i)), -1))
    good = (last >= 0) & (smooth[np.maximum(last, 0)] < MAX_BIT_ERRORS)
    return [(lo + s, lo + s - lag, e - s) for s, e in _runs(good) if e - s >= min_frames]


def matches(a, va, b, vb, min_frames: int, same: bool = False) -> list[tuple[int, int, int]]:
    """Stretches of at least min_frames that a and b share: (start in a, start in b, frames).

    With same=True, a and b are one episode and only later-to-earlier
    matches count, so each repeat is reported once, as (second, first, frames).
    """
    ia, ib = _votes(a, va, b, vb)
    lags = ia - ib
    if same:
        lags = lags[lags >= max(min_frames, 1)]
    if not len(lags):
        return []
    values, counts = np.unique(lags, return_counts=True)
    need = max(3, min_frames // 20)
    order = np.argsort(-counts)[:MAX_LAGS]
    found = []
    for lag in values[order][counts[order] >= need]:
        found += [(s, t, n, int(lag)) for s, t, n in _match_at(a, va, b, vb, int(lag), min_frames)]
    # Neighbouring lags find the same stretch again: keep the longest.
    found.sort(key=lambda f: -f[2])
    kept: list[tuple[int, int, int, int]] = []
    for s, t, n, lag in found:
        if not any(abs(lag - k[3]) <= 3 and s < k[0] + k[2] and k[0] < s + n for k in kept):
            kept.append((s, t, n, lag))
    return sorted((s, t, n) for s, t, n, _ in kept)


def self_repeats(fp, valid, hop: float, min_seconds: float) -> list[tuple[float, float, float]]:
    """Audio that appears twice in one episode: (first at, again at, length), in seconds."""
    min_frames = max(1, round(min_seconds / hop))
    min_lag = max(min_frames, round(MIN_SELF_LAG_SECONDS / hop))
    out = []
    for s, t, n in matches(fp, valid, fp, valid, min_lag, same=True):
        if n >= min_frames:
            out.append((round(t * hop, 2), round(s * hop, 2), round(n * hop, 2)))
    return sorted(out)
