"""Build a test season of an audio series from the macOS text-to-speech voices.

    uv run python scripts/season.py OUT_DIR [--lang hi|en] [--episodes 12] [--voice NAME] [--seed N]

Each episode is laid out like a serialized audio show on a phone app:

    sting (4 s, the same in every episode)
    recap (the last 20 s of the previous episode's story)
    story (about 90 s of narration from sentence templates, so no two
           episodes say the same thing)
    outro (1 s of the bed alone)

with a quiet music bed under the narration, mixed to about -16 LUFS,
mono, 44.1 kHz, 24-bit WAV. The voices render at 22.05 kHz; the season is
resampled with a steep filter, so its content stops near 11 kHz, as a real
22.05 kHz TTS render would.

This is a stand-in, not real catalog audio: real shows have actors, rooms,
sound design and many more voices. It is here because it is reproducible on
any Mac and because the voices include Hindi and Indian English.
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

RATE = 44100
TTS_RATE = 22050

NAMES = {
    "hi": ["मीरा", "अर्जुन", "कबीर", "दादाजी", "सिया", "राघव", "इंस्पेक्टर वर्मा", "नैना"],
    "en": ["Meera", "Arjun", "Kabir", "the old man", "Siya", "Raghav", "Inspector Verma", "Naina"],
}
PLACES = {
    "hi": ["पुरानी हवेली", "रेलवे स्टेशन", "नदी के किनारे", "बाज़ार", "थाने", "छत पर", "गाँव के मंदिर"],
    "en": ["the old mansion", "the railway station", "the riverbank", "the market",
           "the police station", "the rooftop", "the village temple"],
}  # fmt: skip
THINGS = {
    "hi": ["एक पुराना खत", "चाबियों का गुच्छा", "टूटी घड़ी", "एक तस्वीर", "खून का धब्बा", "एक नक्शा"],
    "en": ["an old letter", "a bunch of keys", "a broken watch", "a photograph",
           "a stain of blood", "a map"],
}  # fmt: skip
TEMPLATES = {
    "hi": [
        "{a} धीरे से {p} की तरफ़ बढ़ा, और उसे वहाँ {t} मिला।",
        "{a} ने {b} से पूछा, तुम उस रात {p} में क्या कर रहे थे?",
        "{b} कुछ देर चुप रहा, फिर बोला, मुझे {t} के बारे में कुछ नहीं पता।",
        "रात के {n} बज चुके थे, और {p} में अजीब सी खामोशी थी।",
        "{a} को याद आया कि {n} साल पहले भी {p} में ऐसा ही हुआ था।",
        "दरवाज़े पर दस्तक हुई, और {b} के हाथ से {t} गिर गया।",
        "{a} ने तय किया कि वह कल सुबह {p} जाकर सच का पता लगाएगा।",
        "किसी ने {b} को {p} के पास {n} बार देखा था, पर उसने कभी नहीं बताया।",
    ],
    "en": [
        "{a} walked slowly towards {p}, and found {t} lying there.",
        "{a} asked {b}, what were you doing at {p} that night?",
        "{b} was quiet for a while, then said, I know nothing about {t}.",
        "It was already {n} o'clock, and {p} had gone strangely silent.",
        "{a} remembered that the same thing had happened at {p}, {n} years ago.",
        "Someone knocked at the door, and {t} slipped from {b}'s hand.",
        "{a} decided to go to {p} in the morning and find out the truth.",
        "Someone had seen {b} near {p} {n} times, but nobody ever said a word.",
    ],
}
VOICES = {"hi": "Lekha", "en": "Aman"}


def say(text: str, voice: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "x.aiff"
        subprocess.run(["say", "-v", voice, "-o", str(out), text], check=True)
        x, rate = sf.read(out)
    assert rate == TTS_RATE, rate
    return resample_poly(x, RATE // 100, TTS_RATE // 100)


def story(lang: str, rng: np.random.Generator, sentences: int) -> str:
    out: list[str] = []
    while len(out) < sentences:
        a, b = rng.choice(NAMES[lang], 2, replace=False)
        line = rng.choice(TEMPLATES[lang]).format(
            a=a, b=b, p=rng.choice(PLACES[lang]), t=rng.choice(THINGS[lang]),
            n=int(rng.integers(2, 12)),
        )  # fmt: skip
        # The voice is deterministic: a repeated clause is repeated audio, which
        # the repeat check would rightly flag. Keep every line's ending unique.
        if all(line.split()[-5:] != o.split()[-5:] for o in out):
            out.append(line)
    return " ".join(out)


def sting(seconds=4.0) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    notes = [220.0, 277.2, 329.6, 440.0]
    x = np.zeros_like(t)
    for i, f in enumerate(notes):
        on = (t >= i * 0.5) & (t < seconds)
        since = np.maximum(t - i * 0.5, 0)
        env = np.exp(-since * 1.5) * np.minimum(since / 0.005, 1) * on  # 5 ms attack
        x += env * (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t))
    return 0.25 * x / np.abs(x).max()


def bed(n: int, seed: int) -> np.ndarray:
    """A soft pad: slow chords of a few sines, different in every episode."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / RATE
    x = np.zeros(n)
    for base in rng.choice([110.0, 130.8, 146.8, 164.8], 3):
        for mult in (1, 1.5, 2):
            x += np.sin(2 * np.pi * base * mult * t + rng.uniform(0, 6.28))
    x *= 0.5 + 0.5 * np.sin(2 * np.pi * t / rng.uniform(6, 10)) ** 2
    return x / (np.sqrt(np.mean(x**2)) + 1e-12)


def fade(x: np.ndarray, seconds: float = 0.01) -> np.ndarray:
    """10 ms fades at both ends, so joins between parts do not click."""
    n = min(int(seconds * RATE), len(x) // 2)
    if n:
        x = x.copy()
        ramp = np.linspace(0, 1, n)
        x[:n] *= ramp
        x[-n:] *= ramp[::-1]
    return x


def lufs(x: np.ndarray) -> float:
    from episodeqc.analyze import analyze_array
    from episodeqc.loudness import integrated

    return integrated(analyze_array(x, RATE))


def mix(voice: np.ndarray, seed: int, bed_db: float = -24.0) -> np.ndarray:
    v_rms = np.sqrt(np.mean(voice[np.abs(voice) > 1e-4] ** 2))
    return voice + bed(len(voice), seed) * v_rms * 10 ** (bed_db / 20)


def limit(x: np.ndarray, ceiling_db: float = -2.0) -> np.ndarray:
    """A plain peak limiter with no clipping.

    The gain each sample needs is held for 40 ms, then smoothed over 20 ms.
    Because the hold is longer than the smoothing, the smoothed gain never
    rises above what any nearby peak needs, so peaks stay under the ceiling
    without the hard edges a clipper leaves.
    """
    from scipy.ndimage import minimum_filter1d, uniform_filter1d

    ceiling = 10 ** (ceiling_db / 20)
    need = np.minimum(1.0, ceiling / np.maximum(np.abs(x), 1e-12))
    gain = minimum_filter1d(need, int(0.04 * RATE))
    return x * uniform_filter1d(gain, int(0.02 * RATE))


def to_target(x: np.ndarray, target: float = -16.0) -> np.ndarray:
    for _ in range(4):  # limiting lowers the loudness a little: go round again
        x = limit(x * 10 ** ((target - lufs(x)) / 20))
    return x


def build(out: Path, lang: str, episodes: int, voice: str | None, seed: int = 0) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    voice = voice or VOICES[lang]
    rng = np.random.default_rng(seed)
    paths, prev_tail = [], None
    for ep in range(1, episodes + 1):
        narration = say(story(lang, rng, 14), voice)
        body = mix(narration, seed * 1000 + ep)
        parts = [sting(), np.zeros(int(0.3 * RATE))]
        if prev_tail is not None:
            parts += [prev_tail, np.zeros(int(0.5 * RATE))]
        parts += [body, 0.05 * bed(RATE, ep)]
        x = np.concatenate([fade(p) for p in parts])
        prev_tail = body[-20 * RATE :]
        x = to_target(x)
        path = out / f"ep{ep:02d}.wav"
        sf.write(path, x, RATE, subtype="PCM_24")
        paths.append(path)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--lang", choices=["hi", "en"], default="hi")
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--voice")
    ap.add_argument("--seed", type=int, default=0, help="picks the stories")
    args = ap.parse_args()
    for p in build(args.out, args.lang, args.episodes, args.voice, args.seed):
        print(p)


if __name__ == "__main__":
    main()
