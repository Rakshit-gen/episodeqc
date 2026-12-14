"""Plant known defects in a TTS season and count what episodeqc catches.

    uv run python scripts/eval.py WORK_DIR [SEED]     (macOS: needs `say`, and ffmpeg)

SEED picks the stories (default 1). The thresholds in episodeqc were tuned
on seed 0; the README reports seed 1, which they never saw.

Builds two 12-episode seasons with scripts/season.py (Hindi, voice Lekha;
Indian English, voice Aman), then for every episode makes broken copies
and checks them with the audio-series profile:

    splice     5 cuts of 50-300 ms with no crossfade, as a bad TTS or edit join
    repeat     a 6-12 s stretch of the story played twice in a row
    duplicate  the previous episode, re-encoded to MP3 at 128 kbit/s, 2 dB quieter
    narrowband the episode rendered at 16 kHz (content stops near 8 kHz)
    voice      (English only) the episode read by another voice, Rishi
    brighter   +6 dB above 3 kHz, as from a different mastering chain
    quieter    3 dB down

and counts false alarms on the untouched seasons. Prints a Markdown table.
"""

import copy
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

sys.path.insert(0, str(Path(__file__).parent))
import season  # noqa: E402

from episodeqc.checks import FAIL, PASS  # noqa: E402
from episodeqc.cli import check_file  # noqa: E402
from episodeqc.profiles import BUILTIN  # noqa: E402
from episodeqc.series import SEASON_CHECKS, check_series  # noqa: E402

RATE = season.RATE
PROFILE = BUILTIN["audio-series"]
RNG = np.random.default_rng(42)
SEASONS = [("hi", "Lekha"), ("en", "Aman")]
EPISODES = 12


def build(work: Path, seed: int) -> dict[str, list[Path]]:
    out = {}
    for lang, voice in SEASONS:
        d = work / lang
        have = sorted(d.glob("ep*.wav"))
        out[lang] = have if len(have) == EPISODES else season.build(d, lang, EPISODES, voice, seed)
    d = work / "en-rishi"
    have = sorted(d.glob("ep*.wav"))
    out["en-rishi"] = (
        have if len(have) == EPISODES else season.build(d, "en", EPISODES, "Rishi", seed)
    )
    return out


def story_span(x: np.ndarray) -> tuple[int, int]:
    """Where the narration is: after the sting and recap, before the outro."""
    return int(30 * RATE), len(x) - int(3 * RATE)


def splice(x, n=5):
    """Cut n short pieces out with no crossfade. Returns audio and audible join positions."""
    lo, hi = story_span(x)
    cuts = np.sort(RNG.choice(np.arange(lo, hi - RATE, RATE // 2), n, replace=False))
    out, joins, prev = [], [], 0
    for c in cuts:
        length = int(RNG.uniform(0.05, 0.3) * RATE)
        out.append(x[prev:c])
        pos = sum(len(p) for p in out)
        if abs(x[c - 1] - x[c + length]) > 0.005:  # a join between near-equal samples is silent
            joins.append(pos)
        prev = c + length
    out.append(x[prev:])
    return np.concatenate(out), joins


def repeat(x):
    lo, hi = story_span(x)
    n = int(RNG.uniform(6, 12) * RATE)
    start = int(RNG.integers(lo, hi - n))
    piece = season.fade(x[start : start + n])
    a = season.fade(x[: start + n])
    b = season.fade(x[start + n :])
    return np.concatenate([a, piece, b]), (start / RATE, (start + n) / RATE, n / RATE)


def mp3_roundtrip(x, gain_db=-2.0):
    with tempfile.TemporaryDirectory() as d:
        wav, mp3 = Path(d) / "a.wav", Path(d) / "a.mp3"
        sf.write(wav, x * 10 ** (gain_db / 20), RATE, subtype="PCM_24")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", wav, "-b:a", "128k", mp3], check=True)
        y, _ = sf.read(mp3)
    return y if y.ndim == 1 else y.mean(axis=1)


def narrowband(x):
    return resample_poly(resample_poly(x, 160, 441), 441, 160)[: len(x)]


def brighter(x):
    sos = butter(2, 3000, "highpass", fs=RATE, output="sos")
    return season.limit(x + sosfilt(sos, x) * (10 ** (6 / 20) - 1))


def run(paths: list[Path], profile=PROFILE):
    reports = [check_file(p, profile) for p in paths]
    check_series(reports)
    return reports


def season_with(clean_reports, k, report):
    """The clean season with episode k swapped, season checks run fresh."""
    reports = []
    for j, rep in enumerate(clean_reports):
        rep = copy.copy(report if j == k else rep)
        rep.path = clean_reports[j].path  # same folder, so it is judged in this season
        rep.path = clean_reports[j].path  # same folder, so it is judged in this season
        rep.path = clean_reports[j].path  # same folder, so it is judged in this season
        rep.results = [r for r in rep.results if r.check not in SEASON_CHECKS]
        reports.append(rep)
    check_series(reports)
    return reports


def statuses(rep) -> dict[str, str]:
    out: dict[str, str] = {}
    for r in rep.results:
        if out.get(r.check) != FAIL:
            out[r.check] = r.status if r.status != PASS else out.get(r.check, PASS)
    return out


def flagged(rep, check) -> bool:
    return statuses(rep).get(check, PASS) != PASS


def main() -> None:
    work = Path(sys.argv[1])
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    seasons = build(work, seed)
    alarms: dict[str, int] = {}
    minutes = 0.0

    # False alarms on the untouched seasons.
    clean_reports = {}
    for lang, _ in SEASONS:
        clean_reports[lang] = run(seasons[lang])
        for rep in clean_reports[lang]:
            minutes += rep.measurements.duration / 60
            for check, st in statuses(rep).items():
                if st != PASS:
                    alarms[check] = alarms.get(check, 0) + 1

    caught = {k: [0, 0] for k in ["splice", "repeat", "duplicate", "narrowband",
                                  "voice", "brighter", "quieter"]}  # fmt: skip
    joins_found = joins_total = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for lang, _ in SEASONS:
            clean = seasons[lang]
            for k, path in enumerate(clean):
                x, _ = sf.read(path)

                y, joins = splice(x)
                p = tmp / f"{lang}-splice.wav"
                sf.write(p, y, RATE, subtype="PCM_24")
                rep = check_file(p, PROFILE)
                hits = np.array(rep.measurements.clicks_at) * RATE
                found = sum(any(abs(h - j) < 0.01 * RATE for h in hits) for j in joins)
                joins_found += found
                joins_total += len(joins)
                caught["splice"][0] += flagged(rep, "clicks")
                caught["splice"][1] += 1

                y, (a, b, n) = repeat(x)
                p = tmp / f"{lang}-repeat.wav"
                sf.write(p, y, RATE, subtype="PCM_24")
                rep = check_file(p, PROFILE)
                hit = any(abs(r[0] - a) < 1 and abs(r[1] - b) < 1 for r in rep.measurements.repeats)
                caught["repeat"][0] += hit and flagged(rep, "repeat")
                caught["repeat"][1] += 1

                # Season variants: swap this one episode, check the whole season.
                variants = {
                    "narrowband": (narrowband(x), "series-bandwidth"),
                    "brighter": (brighter(x), "series-sound"),
                    "quieter": (x * 10 ** (-3 / 20), "series"),
                }
                if k > 0:
                    prev, _ = sf.read(clean[k - 1])
                    variants["duplicate"] = (mp3_roundtrip(prev), "duplicate")
                if lang == "en":
                    rishi, _ = sf.read(seasons["en-rishi"][k])
                    variants["voice"] = (rishi, "series-sound")
                for name, (y, check) in variants.items():
                    p = tmp / f"{lang}-{name}" / path.name
                    p.parent.mkdir(exist_ok=True)
                    sf.write(p, y, RATE, subtype="PCM_24")
                    reports = season_with(clean_reports[lang], k, check_file(p, PROFILE))
                    # The broken episode is caught...
                    hit = flagged(reports[k], check)
                    if name == "narrowband":  # the episode's own spec check counts too
                        hit = hit or flagged(reports[k], "bandwidth")
                    caught[name][0] += hit
                    caught[name][1] += 1
                    # ...and the good ones next to it are not.
                    for j, rep in enumerate(reports):
                        if j != k and flagged(rep, check):
                            alarms[f"{check} (next to a {name})"] = (
                                alarms.get(f"{check} (next to a {name})", 0) + 1
                            )
            print(f"done {lang}", file=sys.stderr)

    print(f"Corpus: {2 * EPISODES} clean episodes, {minutes:.0f} min, seed {seed}\n")
    print("| Planted defect | Check | Caught |")
    print("|---|---|---|")
    labels = {
        "splice": ("5 hard cuts, no crossfade", "clicks"),
        "repeat": ("6-12 s played twice", "repeat"),
        "duplicate": ("previous episode again, MP3 128k, -2 dB", "duplicate"),
        "narrowband": ("rendered at 16 kHz", "bandwidth / series-bandwidth"),
        "voice": ("another narrator voice (English)", "series-sound"),
        "brighter": ("+6 dB above 3 kHz", "series-sound"),
        "quieter": ("3 dB down", "series"),
    }
    for name, (label, check) in labels.items():
        got, n = caught[name]
        print(f"| {label} | `{check}` | {got}/{n} |")
    print(f"\nSplice joins located to 10 ms: {joins_found}/{joins_total}\n")
    print("| False alarms | Episodes flagged |")
    print("|---|---|")
    for check, n in sorted(alarms.items()) or [("none", 0)]:
        print(f"| `{check}` | {n} |")


if __name__ == "__main__":
    main()
