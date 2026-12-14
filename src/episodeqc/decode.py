"""Read audio in chunks: libsndfile when it knows the format, ffmpeg when it doesn't.

Streaming apps deliver AAC in .m4a or .mp4, which libsndfile cannot read.
If ffmpeg is installed we pipe the decoded samples through it instead, so
those files stream in chunks like everything else.
"""

import os
import shutil
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import soundfile as sf


class DecodeError(RuntimeError):
    pass


@contextmanager
def open_audio(path, chunk_seconds: float = 10.0):
    """Yield (rate, channels, chunks), where chunks yields float64 arrays of (n, channels)."""
    try:
        f = sf.SoundFile(str(path))
    except sf.LibsndfileError as e:
        if not os.path.isfile(path):
            raise
        if not shutil.which("ffmpeg"):
            raise DecodeError(f"{e}; install ffmpeg to read this format") from e
        with _ffmpeg(path, chunk_seconds) as opened:
            yield opened
        return
    with f:
        block = max(1, int(chunk_seconds * f.samplerate))
        yield f.samplerate, f.channels, f.blocks(blocksize=block, dtype="float64", always_2d=True)


def _probe(path) -> tuple[int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=sample_rate,channels", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )  # fmt: skip
    try:
        rate, channels = out.stdout.strip().splitlines()[0].split(",")[:2]
        return int(rate), int(channels)
    except (IndexError, ValueError):
        raise DecodeError(f"ffprobe found no audio stream ({out.stderr.strip()})") from None


@contextmanager
def _ffmpeg(path, chunk_seconds: float):
    rate, channels = _probe(path)
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0",
         "-f", "f64le", "-acodec", "pcm_f64le", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )  # fmt: skip
    frame_bytes = 8 * channels
    size = max(1, int(chunk_seconds * rate)) * frame_bytes

    def chunks() -> Iterator[np.ndarray]:
        while data := proc.stdout.read(size):
            data = data[: len(data) - len(data) % frame_bytes]
            yield np.frombuffer(data, dtype="<f8").reshape(-1, channels)

    try:
        yield rate, channels, chunks()
        if proc.wait() != 0:
            raise DecodeError(f"ffmpeg failed: {proc.stderr.read().decode().strip()}")
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        proc.stdout.close()
        proc.stderr.close()
