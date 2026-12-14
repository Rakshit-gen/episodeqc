"""Season-level checks: what you only see when you look at episodes side by side.

A folder is a season. Listeners binge. If episode 7 is 3 LU quieter than episodes 6 and 8, or the
narrator suddenly sounds thinner because that episode went through a
different voice model, they notice, even when every episode passes its spec
on its own. And a catalog that publishes daily can ship episode 41 twice
under two numbers, or skip episode 57, without any single file being wrong.

    series            loudness against the season median
    series-sound      tonal balance (voice, EQ, mix) against the season median
    series-bandwidth  an episode whose content stops far below the others'
    duplicate         two episodes that are mostly the same audio
    numbering         gaps and repeats in the episode numbers in file names
"""

import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .checks import FAIL, PASS, WARN, Result, clock
from .repeats import matches
from .report import EpisodeReport
from .spectrum import shape_centers

SEASON_CHECKS = ["series", "series-sound", "series-bandwidth", "duplicate", "numbering"]
MIN_EPISODES = 3  # for anything measured against a median
SOUND_TOLERANCE = 1.0  # dB, mean distance from the season's median shape
BANDWIDTH_RATIO = 0.75
DUPLICATE_SHARE = 0.5  # of the shorter episode
SHARED_MIN_SECONDS = 10.0  # shorter shared stretches (stings, intros) are not reported
MAX_GROUP = 6  # a fingerprint in more episodes than this is a series intro: no vote
MIN_VOTES = 20


def check_series(
    reports: list[EpisodeReport], tolerance: float = 1.5, disabled=frozenset()
) -> dict[str, float]:
    """Add season results to the reports. Returns each folder's median loudness.

    A folder is a season: a catalog checked in one run (shows/a/..., shows/b/...)
    gets one median per show. Duplicates are looked for across the whole run,
    since the same episode uploaded into two shows is still a duplicate.
    """
    medians = {}
    for folder, group in _by_folder(reports).items():
        if "series" not in disabled:
            median = _loudness(group, tolerance)
            if median is not None:
                medians[folder] = median
        if "series-sound" not in disabled:
            _sound(group)
        if "series-bandwidth" not in disabled:
            _bandwidth(group)
        if "numbering" not in disabled:
            _numbering(group)
    if "duplicate" not in disabled:
        _duplicates(reports)
    return medians


def _by_folder(reports) -> dict[str, list[EpisodeReport]]:
    out = defaultdict(list)
    for rep in reports:
        out[str(Path(rep.path).parent)].append(rep)
    return dict(out)


def _loudness(reports, tolerance) -> float | None:
    levels = [
        r.measurements.integrated for r in reports if not math.isinf(r.measurements.integrated)
    ]
    if len(levels) < MIN_EPISODES:
        return None
    median = statistics.median(levels)
    for rep in reports:
        lufs = rep.measurements.integrated
        if math.isinf(lufs):
            continue
        off = lufs - median
        msg = f"{off:+.1f} LU from the season median ({median:.1f} LUFS)"
        rep.results.append(Result("series", WARN if abs(off) > tolerance else PASS, msg))
    return median


def _sound(reports) -> None:
    have = [r for r in reports if r.measurements.spectrum_shape]
    if len(have) < MIN_EPISODES:
        return
    n = min(len(r.measurements.spectrum_shape) for r in have)
    shapes = np.array([r.measurements.spectrum_shape[:n] for r in have])
    median = np.median(shapes, axis=0)
    centers = shape_centers(max(r.measurements.rate for r in have))[:n]
    for rep, row in zip(have, shapes, strict=True):
        dev = row - median
        score = float(np.mean(np.abs(dev)))
        if score <= SOUND_TOLERANCE:
            msg = f"tonal balance within {score:.1f} dB of the season"
            rep.results.append(Result("series-sound", PASS, msg))
            continue
        top = np.argsort(-np.abs(dev))[:2]
        where = ", ".join(f"{dev[i]:+.1f} dB around {_hz(centers[i])}" for i in sorted(top))
        msg = (
            f"sounds different from the rest of the season ({score:.1f} dB off on average: "
            f"{where}); another voice, EQ or mix?"
        )
        rep.results.append(Result("series-sound", WARN, msg))


def _hz(f: float) -> str:
    return f"{f / 1000:.1f} kHz" if f >= 1000 else f"{f:.0f} Hz"


def _bandwidth(reports) -> None:
    have = [r for r in reports if r.measurements.bandwidth]
    if len(have) < MIN_EPISODES:
        return
    median = statistics.median(r.measurements.bandwidth for r in have)
    for rep in have:
        bw = rep.measurements.bandwidth
        msg = f"content stops at {bw / 1000:.1f} kHz, season median {median / 1000:.1f} kHz"
        if bw < BANDWIDTH_RATIO * median:
            rep.results.append(
                Result("series-bandwidth", WARN, msg + "; a different render or encoder?")
            )
        else:
            rep.results.append(Result("series-bandwidth", PASS, msg))


def candidate_pairs(prints: list) -> dict[tuple[int, int], int]:
    """Pairs of episodes that share fingerprints, with how many they share.

    Each episode's distinct fingerprints go into one sorted array. A value
    found in two to MAX_GROUP episodes is a vote for each pair of them; a
    value in more is a series intro or sting, which every episode has.
    """
    # One uint64 per (fingerprint, episode): value in the high half, episode in
    # the low half. Sorting that one array groups equal values, at a quarter
    # of the memory of argsorting separate arrays.
    key = np.empty(sum(int(valid.sum()) for _, valid, _ in prints), dtype=np.uint64)
    if not len(key):
        return {}
    end = 0
    for k, (fp, valid, _) in enumerate(prints):
        u = np.unique(fp[valid])
        key[end : end + len(u)] = (u.astype(np.uint64) << np.uint64(32)) | np.uint64(k)
        end += len(u)
    key = key[:end]
    key.sort()
    low = 0 if sys.byteorder == "little" else 1  # read the episode halves without a copy
    o = key.view(np.uint32)[low::2].astype(np.int32)
    key >>= np.uint64(32)
    # Almost every value is in one episode only. Work on the few places where
    # neighbours are equal: each run of those is one shared value.
    same = np.flatnonzero(key[1:] == key[:-1])
    del key
    if not len(same):
        return {}
    first = np.concatenate([[True], np.diff(same) != 1])
    starts = same[first]
    sizes = np.diff(np.concatenate([np.flatnonzero(first), [len(same)]])) + 1
    votes: dict[tuple[int, int], int] = defaultdict(int)
    n = len(prints)
    for size in range(2, MAX_GROUP + 1):
        group = starts[sizes == size]
        if not len(group):
            continue
        members = o[group[:, None] + np.arange(size)]
        for i in range(size):
            for j in range(i + 1, size):
                codes, counts = np.unique(
                    members[:, i].astype(np.int64) * n + members[:, j], return_counts=True
                )
                for c, k in zip(codes.tolist(), counts.tolist(), strict=True):
                    a, b = divmod(c, n)
                    votes[(min(a, b), max(a, b))] += k
    return votes


def _duplicates(reports) -> None:
    prints = [r.fingerprint for r in reports]
    idx = [k for k, p in enumerate(prints) if p is not None and len(p[0])]
    if len(idx) < 2:
        return
    votes = candidate_pairs([prints[k] for k in idx])
    findings = defaultdict(list)  # report index -> (other, shared seconds, share, at)
    for (i, j), count in votes.items():
        if count < MIN_VOTES:
            continue
        a, b = idx[i], idx[j]
        (fa, va, hop), (fb, vb, hop_b) = prints[a], prints[b]
        if abs(hop - hop_b) > 1e-6:
            continue
        found = matches(fb, vb, fa, va, round(SHARED_MIN_SECONDS / hop))
        if not found:
            continue
        shared = sum(n for _, _, n in found) * hop
        shorter = min(reports[a].measurements.duration, reports[b].measurements.duration)
        findings[b].append((a, shared, shared / max(shorter, 1e-9), found[0][0] * hop))
    for b, items in findings.items():
        rep = reports[b]
        for a, shared, share, at in sorted(items, key=lambda x: -x[1]):
            other = Path(reports[a].path).name
            if share >= DUPLICATE_SHARE:
                msg = (
                    f"{clock(shared)} ({share:.0%}) is the same audio as {other}; "
                    "the same episode published twice?"
                )
                rep.results.append(Result("duplicate", FAIL, msg))
            else:
                msg = f"shares {clock(shared)} with {other} from {clock(at)} (recap or intro)"
                rep.results.append(Result("duplicate", PASS, msg))


NUMBER = re.compile(r"(?i)(?:^|[^a-z])(?:episode|ep|e|chapter|ch|part|pt)[\s._-]*(\d+)")


def episode_number(path: str) -> int | None:
    """The episode number in a file name: after ep/e/episode/ch/part, or the only number."""
    stem = Path(path).stem
    m = NUMBER.findall(stem)
    if m:
        return int(m[-1])
    nums = re.findall(r"\d+", stem)
    return int(nums[0]) if len(nums) == 1 else None


def _numbering(reports) -> None:
    items = sorted(
        ((n, rep) for rep in reports if (n := episode_number(rep.path)) is not None),
        key=lambda x: x[0],
    )
    if len(items) < 2:
        return
    seen: dict[int, str] = {}
    prev = None
    for n, rep in items:
        if n in seen:
            msg = f"episode number {n} is also used by {Path(seen[n]).name}"
            rep.results.append(Result("numbering", WARN, msg))
        elif prev is not None and n > prev + 1:
            gap = f"{prev + 1}" if n == prev + 2 else f"{prev + 1} to {n - 1}"
            rep.results.append(Result("numbering", WARN, f"episode {gap} missing before this one"))
        seen.setdefault(n, rep.path)
        prev = n
