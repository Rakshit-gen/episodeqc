import numpy as np
from speech import speech

from episodeqc.analyze import analyze_array
from episodeqc.repeats import matches, self_repeats

RATE = 48000


def sp(x):
    return analyze_array(x, RATE).spectrum


def test_a_pasted_paragraph_is_found():
    x = speech(60, seed=1)
    seg = x[10 * RATE + 7 : 17 * RATE + 7]  # 7 s, not aligned to the 20 ms grid
    y = np.concatenate([x[: 40 * RATE], seg, x[40 * RATE :]])
    s = sp(y)
    found = self_repeats(s.fp, s.fp_valid, s.hop, 2.0)
    assert len(found) == 1
    first, again, length = found[0]
    assert abs(first - 10) < 0.5 and abs(again - 40) < 0.5 and abs(length - 7) < 0.6


def test_no_repeats_in_fresh_speech():
    s = sp(speech(60, seed=2))
    assert self_repeats(s.fp, s.fp_valid, s.hop, 2.0) == []


def test_silence_never_matches():
    x = np.concatenate([speech(5, seed=3), np.zeros(10 * RATE), speech(5, seed=4)])
    s = sp(x)
    assert self_repeats(s.fp, s.fp_valid, s.hop, 2.0) == []


def test_matches_between_two_episodes():
    a = speech(30, seed=5)
    b = np.concatenate([speech(8, seed=6), 0.5 * a[: 12 * RATE]])  # b quotes 12 s of a
    x, y = sp(b), sp(a)
    found = matches(x.fp, x.fp_valid, y.fp, y.fp_valid, 250)
    assert len(found) == 1
    in_b, in_a, n = found[0]
    assert abs(in_b * x.hop - 8) < 0.5 and in_a * y.hop < 0.5 and abs(n * x.hop - 12) < 0.6
