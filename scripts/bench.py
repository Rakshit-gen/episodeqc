"""Time a check of one synthetic episode, or the season step of a catalog.

    uv run python scripts/bench.py [minutes]
    uv run python scripts/bench.py --season EPISODES [minutes]

The first writes a temporary stereo 48 kHz 16-bit WAV of speech-like noise
bursts, runs the full analysis on it (audio-series profile) and deletes it.

The second times what runs after every episode is analysed: the duplicate
search across all of them plus the per-folder season checks. It uses random
fingerprints, which is what unrelated speech looks like to the matcher (two
episodes agree on about half the bits), with one episode planted as a copy
of another so the matcher has a real pair to confirm.
"""

import resource
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from episodeqc.analyze import analyze_file
from episodeqc.checks import run_checks
from episodeqc.measure import measure
from episodeqc.profiles import BUILTIN

RATE = 48000


def write_episode(path: Path, minutes: float) -> None:
    rng = np.random.default_rng(0)
    with sf.SoundFile(str(path), "w", RATE, 2, subtype="PCM_16") as f:
        for _ in range(int(minutes * 60)):
            level = rng.uniform(0.02, 0.2) if rng.random() > 0.15 else 0.0
            f.write(level * rng.standard_normal((RATE, 2)))


def season(episodes: int, minutes: float) -> None:
    from test_checks import meas

    from episodeqc.checks import Result
    from episodeqc.report import EpisodeReport
    from episodeqc.series import check_series

    rng = np.random.default_rng(0)
    frames = int(minutes * 60 / 0.02)
    reports = []
    for k in range(episodes):
        fp = rng.integers(0, 2**32, frames, dtype=np.uint32)
        valid = rng.random(frames) > 0.15  # pauses
        reports.append(
            EpisodeReport(
                f"show/ep{k:04d}.wav",
                meas(duration=minutes * 60),
                [Result("x", "pass", "")],
                fingerprint=(fp, valid, 0.02),
            )
        )
    reports[-1].fingerprint = reports[0].fingerprint  # the last episode is the first again
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t = time.perf_counter()
    check_series(reports)
    took = time.perf_counter() - t
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    found = [
        r.message for r in reports[-1].results if r.check == "duplicate" and r.status == "fail"
    ]
    scale = 1 if sys.platform == "darwin" else 1024
    print(
        f"{episodes} episodes of {minutes:g} min: season checks {took:.2f} s, "
        f"peak RSS {peak * scale / 1e6:.0f} MB (fingerprints alone {before * scale / 1e6:.0f} MB); "
        f"planted duplicate {'found' if found else 'MISSED'}"
    )


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--season":
        sys.path.insert(0, str(Path(__file__).parent.parent / "tests"))
        season(int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 10)
        return
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 10
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "episode.wav"
        write_episode(path, minutes)
        size = path.stat().st_size / 1e6
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        times = []
        for _ in range(3):
            t = time.perf_counter()
            run_checks(measure(analyze_file(path)), BUILTIN["audio-series"])
            times.append(time.perf_counter() - t)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    scale = 1 if sys.platform == "darwin" else 1024  # bytes on macOS, KiB on Linux
    best = min(times)
    print(
        f"{minutes:g} min stereo 48 kHz ({size:.0f} MB): best of 3 {best:.2f} s, "
        f"{minutes * 60 / best:.0f}x real time"
    )
    print(f"peak RSS {peak * scale / 1e6:.0f} MB (before analysis {before * scale / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
