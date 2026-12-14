import numpy as np
import pytest
from helpers import noise, sine
from speech import speech

from episodeqc.analyze import analyze_array
from episodeqc.spectrum import bandwidth, shape


def spec(x, rate=48000):
    return analyze_array(x, rate).spectrum


def test_full_band_audio_reaches_nyquist():
    assert bandwidth(spec(noise(5, channels=1)[:, 0])) == 24000
    assert bandwidth(spec(speech(10, seed=2, rate=44100), 44100)) == 22050


@pytest.mark.parametrize("top", [8000, 11025, 12000])
def test_upsampled_render_stops_near_its_nyquist(top):
    # resample_poly's own transition band adds up to about 1.5 kHz.
    bw = bandwidth(spec(speech(10, seed=2, top=top)))
    assert top <= bw <= top + 1750


def test_silence_has_no_cliff():
    assert bandwidth(spec(np.zeros(48000 * 2))) == 24000


def test_shape_ignores_level():
    x = speech(10, seed=3)
    a, b = shape(spec(x)), shape(spec(0.1 * x))
    assert len(a) == 18  # third octaves from 100 Hz to 8 kHz
    np.testing.assert_allclose(a, b, atol=0.05)


def test_shape_sees_a_tilt():
    low, high = shape(spec(sine(200, 5)[:, 0])), shape(spec(sine(4000, 5)[:, 0]))
    assert np.argmax(low) < 5 < np.argmax(high)


def test_fingerprint_is_stable_under_gain_and_small_shift():
    from episodeqc.repeats import bit_errors

    x = speech(20, seed=4)
    a, b = spec(x), spec(0.5 * x[240:])  # 5 ms later, 6 dB down
    n = min(len(a.fp), len(b.fp))
    both = a.fp_valid[:n] & b.fp_valid[:n]
    assert bit_errors(a.fp[:n], b.fp[:n])[both].mean() < 0.15
    other = spec(speech(20, seed=5))
    both = a.fp_valid[:n] & other.fp_valid[:n]
    assert bit_errors(a.fp[:n], other.fp[:n])[both].mean() > 0.4
