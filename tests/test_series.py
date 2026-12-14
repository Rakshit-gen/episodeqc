import numpy as np
from helpers import noise
from speech import speech
from test_report import make

from episodeqc.analyze import analyze_array
from episodeqc.cli import check_file
from episodeqc.profiles import BUILTIN
from episodeqc.series import candidate_pairs, check_series, episode_number


def statuses(rep, check):
    return [r.status for r in rep.results if r.check == check]


def test_outlier_episode_is_flagged():
    # Every episode is inside the podcast tolerance, but ep3 stands out.
    reps = [make(f"ep{i}.wav", integrated=v) for i, v in enumerate([-16.2, -15.9, -16.0, -17.0])]
    assert check_series(reps, tolerance=0.8) == {".": -16.1}
    flagged = [r.path for r in reps if r.status == "warn"]
    assert flagged == ["ep3.wav"]
    assert "-0.9 LU" in [r for r in reps[3].results if r.check == "series"][0].message


def test_too_few_episodes():
    reps = [make("a.wav"), make("b.wav", integrated=-20.0)]
    assert check_series(reps) == {}
    assert all(r.results[-1].check != "series" for r in reps)


def test_each_folder_is_its_own_season():
    loud = [make(f"show-a/ep{i}.wav", integrated=-14.0) for i in range(3)]
    quiet = [make(f"show-b/ep{i}.wav", integrated=-18.0) for i in range(3)]
    medians = check_series(loud + quiet, tolerance=1.0)
    assert medians == {"show-a": -14.0, "show-b": -18.0}
    assert all(statuses(r, "series") == ["pass"] for r in loud + quiet)


def test_disabled_season_checks_do_not_run():
    reps = [make(f"ep{i}.wav", integrated=v) for i, v in enumerate([-16, -16, -20])]
    check_series(reps, disabled={"series"})
    assert all(not statuses(r, "series") for r in reps)


def test_sound_flags_the_episode_with_another_tone():
    shape = [0.0] * 10
    reps = [make(f"ep{i}.wav", spectrum_shape=shape) for i in range(4)]
    reps.append(make("ep4.wav", spectrum_shape=[-3.0] * 5 + [3.0] * 5))
    check_series(reps)
    assert [statuses(r, "series-sound") for r in reps] == [["pass"]] * 4 + [["warn"]]
    assert "another voice" in reps[4].results[-1].message


def test_bandwidth_outlier():
    reps = [make(f"ep{i}.wav", bandwidth=20000.0) for i in range(3)]
    reps.append(make("ep3.wav", bandwidth=8000.0))
    check_series(reps)
    assert statuses(reps[3], "series-bandwidth") == ["warn"]
    assert statuses(reps[0], "series-bandwidth") == ["pass"]


def test_episode_number():
    assert episode_number("show/ep07.wav") == 7
    assert episode_number("S02E14 final mix.wav") == 14
    assert episode_number("Chapter-3.flac") == 3
    assert episode_number("012.wav") == 12
    assert episode_number("ep07_v2.wav") == 7
    assert episode_number("mix 3 take 2.wav") is None


def test_numbering_gaps_and_repeats():
    reps = [make(n) for n in ["ep01.wav", "ep02.wav", "ep05.wav", "ep05_v2.wav"]]
    check_series(reps)
    assert "3 to 4 missing" in [r for r in reps[2].results if r.check == "numbering"][0].message
    assert "also used by ep05.wav" in reps[3].results[-1].message
    assert not statuses(reps[1], "numbering")


def _report(tmp_path, name, x, rate=48000):
    import soundfile as sf

    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, x, rate, subtype="PCM_24")
    return check_file(path, BUILTIN["audio-series"])


def test_duplicate_episode_is_caught_and_recap_is_not(tmp_path):
    rate = 48000
    a, b, c = (speech(40, seed=s) for s in (1, 2, 3))
    recap = np.concatenate([a[-15 * rate :], b])  # b opens with the end of a
    again = 0.8 * a[123:] + noise(len(a[123:]) / rate, channels=1, amp=1e-4, seed=9)[:, 0]
    reps = [
        _report(tmp_path, "ep01.wav", a),
        _report(tmp_path, "ep02.wav", recap),
        _report(tmp_path, "ep03.wav", c),
        _report(tmp_path, "ep04.wav", again),
    ]
    check_series(reps)
    assert statuses(reps[1], "duplicate") == ["pass"]  # a recap is fine...
    assert "recap" in [r for r in reps[1].results if r.check == "duplicate"][0].message
    assert "fail" in statuses(reps[3], "duplicate")  # ...the same episode twice is not
    assert "ep01.wav" in [r for r in reps[3].results if r.check == "duplicate"][0].message
    assert not statuses(reps[2], "duplicate")


def test_candidate_pairs_ignore_fingerprints_every_episode_has():
    fp = np.arange(100, dtype=np.uint32)
    common = (fp, np.ones(100, bool), 0.02)
    prints = [common] * 8  # the same 100 values in 8 episodes: an intro, no votes
    assert candidate_pairs(prints) == {}
    assert candidate_pairs(prints[:2]) == {(0, 1): 100}


def test_real_season_analysis_has_fingerprints():
    fr = analyze_array(speech(5, seed=1), 48000)
    assert fr.spectrum.fp.dtype == np.uint32
    assert len(fr.spectrum.fp) == len(fr.spectrum.fp_valid) > 200
