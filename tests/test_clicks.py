import numpy as np
from helpers import noise, sine
from speech import speech

from episodeqc.analyze import analyze_array

RATE = 48000


def clicks(x):
    return analyze_array(x, RATE).click_samples


def test_clean_audio_has_no_clicks():
    assert len(clicks(speech(20, seed=1))) == 0
    assert len(clicks(sine(440, 5, amp=0.5)[:, 0])) == 0
    assert len(clicks(noise(5, channels=1)[:, 0])) == 0  # hiss is busy, not clicky


def test_a_hard_splice_is_found_where_it_is():
    x = sine(440, 4, amp=0.3)[:, 0]
    cut = int(1.5 * RATE)
    y = np.concatenate([x[:cut], x[cut + 37 :]])  # drop 37 samples, no crossfade
    found = clicks(y)
    assert len(found) == 1
    assert abs(int(found[0]) - cut) < RATE * 0.002


def test_a_dropout_to_digital_zero_is_two_clicks():
    x = sine(300, 4, amp=0.3)[:, 0].copy()
    x[RATE + 40 : RATE + 520] = 0  # 10 ms hole, starting mid-cycle
    assert len(clicks(x)) == 2


def test_clicks_across_chunk_edges():
    x = sine(440, 4, amp=0.3)[:, 0].copy()
    x[65536:] += 0.1  # a step exactly on analyze_array's chunk boundary
    assert len(clicks(x)) == 1


def test_small_steps_are_ignored():
    x = sine(440, 4, amp=0.3)[:, 0].copy()
    x[RATE:] += 0.005  # -46 dBFS: below MIN_STEP
    assert len(clicks(x)) == 0
