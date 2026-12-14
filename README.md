# episodeqc

Automated listening QC for audio-series catalogs: every episode checked
against the delivery spec, and every season checked as a whole, before
anything reaches a listener.

## The short version

Audio-series apps publish thousands of episodes a week. More and more of
them are voiced by text-to-speech and stitched together by pipelines, and
nobody can listen to all of them. The mistakes those pipelines make are
easy to hear once they reach a listener and easy to miss before:

| What the listener hears | What went wrong | Check |
|---|---|---|
| Episode 7 is much quieter than episode 6 | Mixed or normalized differently | `loudness`, `series` |
| A tick or pop in the middle of a sentence | Two takes or TTS chunks joined with no crossfade | `clicks` |
| The same paragraph twice | A pipeline retried a chunk and kept both | `repeat` |
| Yesterday's episode again under today's number | Upload or naming mistake | `duplicate` |
| The narrator suddenly sounds thinner or different | Another voice model, EQ or mastering chain | `series-sound` |
| A dull, muffled episode | Rendered at a low sample rate, or a low-bitrate encode upstream | `bandwidth`, `series-bandwidth` |
| Episode 57 never came out | A file is missing from the batch | `numbering` |
| Distortion on phone speakers | Clipping, peaks over the limit | `clipping`, `true-peak` |
| Long dead air in a scene | A gap in the edit | `dead-air` |

For each problem episodeqc says where it is (to the second), and for level
problems it gives the gain that fixes it.

**How well it works.** On a test catalog of 24 Hindi and Indian-English TTS
episodes it caught 154 of 154 planted defects, with 1
false alarm on the untouched episodes. The thresholds were tuned on a
different set of stories than the one reported here. While building that
catalog it also caught a real failure nobody planted: the macOS voice broke
down 40 seconds into one episode and rendered the rest as noise.
[Details below](#how-well-it-works).

**Cost.** A 10 minute episode takes 6.61 s on one laptop core
(91x real time). The season-wide duplicate search over 1,000 episodes
takes 3.71 s.

## Quickstart

```
uv tool install git+https://github.com/Rakshit-gen/episodeqc
episodeqc check -p audio-series shows/       # every show folder is a season
episodeqc check -f csv shows/ > qc.csv       # one row per episode, for a sheet
episodeqc normalize season1/ -o fixed/       # apply the suggested gain
```

On a season of six Hindi TTS episodes from scripts/season.py, with three
broken on purpose: ep03 has a paragraph pasted twice, ep04 has three hard
cuts, and ep06 is ep05 again, re-encoded to MP3 2 dB quieter. The repeat
flagged in ep05 was not planted: it is the one kind of false alarm the
evaluation below also saw, and ep06 inherits it as ep05's copy.

```
season1/ep01.wav  [PASS]
  -16.0 LUFS, LRA 1.5 LU, true peak -1.9 dBTP, 72.5 s
season1/ep02.wav  [PASS]
  -16.0 LUFS, LRA 1.4 LU, true peak -1.9 dBTP, 92.2 s
season1/ep03.wav  [FAIL]
  -16.0 LUFS, LRA 1.7 LU, true peak -1.9 dBTP, 105.8 s
  FAIL  repeat: same audio twice: 10.6 s at 1:03 again at 1:14
season1/ep04.wav  [FAIL]
  -16.0 LUFS, LRA 1.9 LU, true peak -1.9 dBTP, 93.9 s
  FAIL  clicks: 2 clicks (hard splices or dropouts) at 1:21, 1:29
season1/ep05.wav  [FAIL]
  -16.0 LUFS, LRA 1.6 LU, true peak -1.9 dBTP, 91.1 s
  FAIL  repeat: same audio twice: 5.1 s at 0:06 again at 1:04
season1/ep06.wav  [FAIL]
  -18.5 LUFS, LRA 1.6 LU, true peak -4.3 dBTP, 91.1 s
  FAIL  loudness: integrated -18.5 LUFS, target -16.0 ± 1.0
  FAIL  repeat: same audio twice: 5.1 s at 0:06 again at 1:04
  warn  series: -2.5 LU from the season median (-16.0 LUFS)
  FAIL  duplicate: 1:26 (95%) is the same audio as ep05.wav; the same episode published twice?
  fix   apply +2.5 dB
6 episodes: 2 passed, 0 with warnings, 4 failed
```

Exit codes: `0` all passed (warnings allowed), `1` something failed (or
warned, with `--strict`), `2` a file could not be read or the settings are
wrong.

## How well it works

`scripts/eval.py` builds two 12-episode seasons with the macOS
text-to-speech voices: Hindi (Lekha) and Indian English (Aman). Each
episode is laid out like a serialized show: a 4 s sting, a 20 s recap of
the previous episode, about 90 s of story over a quiet music bed, mixed to
-16 LUFS. Then it breaks every episode in seven ways, one at a time, and
checks whether the right check fires on the broken episode and stays quiet
on the other eleven.

| Planted defect | Check | Caught |
|---|---|---|
| 5 hard cuts, no crossfade | `clicks` | 24/24 |
| 6-12 s played twice | `repeat` | 24/24 |
| previous episode again, MP3 128k, -2 dB | `duplicate` | 22/22 |
| rendered at 16 kHz | `bandwidth / series-bandwidth` | 24/24 |
| another narrator voice (English) | `series-sound` | 12/12 |
| +6 dB above 3 kHz | `series-sound` | 24/24 |
| 3 dB down | `series` | 24/24 |

| False alarms | Episodes flagged |
|---|---|
| `repeat` | 1 |

How to read this:

- **The thresholds were tuned on seed 0 and are reported on seed 1**, a
  season with different stories the tuning never saw.
- **This is synthetic catalog audio.** One TTS engine, two voices, a simple
  music bed. Real shows have actors, rooms, sound design and dozens of
  voices, and the false alarm rate there will be higher than zero. Treat
  the numbers as "the detectors work and are not noisy on clean TTS", not
  as a guarantee for your catalog. Run `scripts/eval.py` against your own
  audio before switching `--strict` on.
- **Splices:** an episode counts as caught when `clicks` fails it. Of the
  individual audible joins, 86 of 117 were located to within 10 ms. Joins
  that land between two nearly equal samples make no sound and are not
  counted.
- **Recaps are not duplicates.** Every episode in the test seasons opens
  with 20 s of the previous one, and none of them was flagged; the shared
  stretch shows up as a passing `duplicate` note ("shares 0:20 with
  ep04.wav from 0:04 (recap or intro)").

### What tuning on real TTS changed

Each detector was first written against noise-based test signals, then run
on real TTS. Three of them needed changes:

- **Clicks.** Looking for spikes in the second difference of the waveform
  flagged hundreds of ordinary TTS syllable onsets. The fourth difference
  shrinks smooth speech much more than a one-sample jump, and a floor of
  about -35 dBFS on the jump took false alarms on 35 minutes of clean TTS
  from 39 to 0, while still finding 78% of individual audible joins.
- **Fingerprints.** With 80 ms analysis windows, a copy shifted by half a
  frame (10 ms) disagreed on 32% of its bits, too close to the 50% of
  unrelated audio. Fingerprinting a decimated copy with 320 ms windows, as
  the original Haitsma and Kalker design does, brought that to 10%.
- **Bandwidth.** Faint images left by resampling a 16 kHz render up to
  44.1 kHz read as content up to 17 kHz. A band now also has to be within
  60 dB of the loudest band to count.

Building the test catalog was itself a test. The first versions had hard
cuts between sting, recap and story, a limiter that clipped, and sentences
that repeated word for word (the voice is deterministic, so that is
repeated audio). episodeqc flagged every one of those, and the corpus
script now fades its joins, limits without clipping and never repeats a
line.

## Speed and scale

| What | Result | How measured |
|---|---|---|
| One 10 min episode, all checks | 6.61 s, 91x real time | `scripts/bench.py 10`: stereo 48 kHz 16-bit WAV, best of 3 |
| Same, before the new checks | 5.64 s, 106x real time | same script at the previous commit |
| Peak memory for that episode | 283 MB (103 MB of it before analysis) | `ru_maxrss` |
| Season checks, 100 episodes of 10 min | 0.36 s | `scripts/bench.py --season 100` |
| Season checks, 1,000 episodes | 3.71 s, 629 MB peak | `scripts/bench.py --season 1000` |
| Season checks, 2,000 episodes | 7.72 s, 1073 MB peak | `scripts/bench.py --season 2000` |
| Defect evaluation, 24 episodes | 6 min | `scripts/eval.py`, includes rendering the voices |

All on an Apple M4 laptop, Python 3.13, one core per file (`-j` runs
files in parallel). The season benchmark uses random fingerprints, which
is how unrelated speech looks to the matcher, with one planted copy; the
copy was found at every size. Each episode's fingerprint costs about
150 KB per 10 minutes, so a 1,000-episode run holds about 150 MB of them.

## How it works

One streaming pass reads each file in 10 second chunks, so memory does
not grow with episode length. Everything below comes out of that pass.

| Measurement | How |
|---|---|
| Integrated loudness (LUFS) | ITU-R BS.1770-4: K-weighting, 400 ms blocks, -70 LUFS absolute gate and -10 LU relative gate |
| Loudness range (LU) | EBU Tech 3342: 3 s short-term loudness every 100 ms, 10th to 95th percentile |
| True peak (dBTP) | 4x oversampling |
| Sample peak, RMS, noise floor | Plain dBFS; noise floor is the quietest half second, ignoring digital silence |
| Clipping | Runs of 3 or more samples at full scale |
| Silence | 100 ms frames below the profile's threshold: head, tail and gaps |
| Clicks | Largest fourth difference in each 2 ms block, against the median of the 40 ms around it |
| Bandwidth | Long-term spectrum in 250 Hz bands: the highest band 30 dB over the top kilohertz and within 60 dB of the loudest band |
| Tonal balance | Long-term spectrum in third octaves from 100 Hz to 8 kHz, with the level taken out |
| Fingerprint | Every 20 ms, 32 bits from 33 bands between 300 and 2000 Hz (Haitsma and Kalker 2002), on a copy decimated to 5-10 kHz |
| DC offset, dual mono | Per-channel mean; identical channels |

**Repeats and duplicates.** Frames with exactly equal fingerprints vote for
an offset between two places. At the offsets with the most votes, every
aligned pair of frames is compared by the share of bits that differ,
smoothed over half a second; stretches under 30% are the same audio.
Pauses inside a matched stretch neither break nor extend it. Inside one
episode this finds a paragraph played twice. Across a batch, each
episode's distinct fingerprints go into one sorted array, and only values
found in two to six episodes vote, so a series intro that every episode
shares does not make every pair a candidate. Candidate pairs are then
confirmed the same way. More than half of the shorter episode in common
is a duplicate; a shorter shared stretch, like a recap, is a passing note.

**Seasons.** Each folder is a season. Loudness, tonal balance and
bandwidth are compared with that folder's median, so `shows/` with fifty
shows in it gets fifty medians. Duplicates are searched across the whole
run, since the same episode uploaded into two shows is still a duplicate.

The K-weighting filter is computed for the file's own sample rate. At
48 kHz the coefficients match the BS.1770 tables, and the tests check
integrated loudness against [pyloudnorm](https://github.com/csteinmetz1/pyloudnorm)
on mixed-level material at 44.1 and 48 kHz (within 0.05 LU).

## Profiles

```
episodeqc profiles
```

| Profile | What it checks |
|---|---|
| `podcast` (default) | -16 LUFS ± 1, true peak ≤ -1 dBTP, LRA ≤ 15 LU, ≤ 2 s at the head, ≤ 5 s at the tail, no gap over 5 s |
| `audio-series` | The podcast levels, ≤ 1.5 s at the head, no gap over 4 s, no clicks, nothing over 5 s played twice, content up to at least 10 kHz |
| `ebu-r128` | -23 LUFS ± 0.5, true peak ≤ -1 dBTP |
| `acx` | RMS -23 to -18 dBFS, peak ≤ -3 dBFS, noise floor ≤ -60 dBFS, 0.5-1 s head, 1-5 s tail, 44.1 kHz, ≤ 120 min |

The 10 kHz bandwidth floor is set so that voices rendered at 22.05 kHz
(which reach about 10-11 kHz) pass and 16 kHz or phone-quality renders
fail. Raise it if all your voices render at 44.1 kHz.

Your own spec goes in a TOML file. It can extend a built-in profile, and
unknown keys are an error so a typo can't switch a check off unnoticed.
See [examples/audio-app.toml](examples/audio-app.toml):

```toml
extends = "audio-series"
max_gap = 4.0
lead_silence = [0.0, 1.0]
sample_rates = [44100, 48000]
```

Per episode: `loudness`, `true-peak`, `sample-peak`, `loudness-range`,
`lead-silence`, `tail-silence`, `dead-air`, `rms`, `noise-floor`,
`clipping`, `dc-offset`, `dual-mono`, `format`, `duration`, `bandwidth`,
`clicks`, `repeat`. Per season: `series`, `series-sound`,
`series-bandwidth`, `duplicate`, `numbering`. Any of them can be switched
off with `--disable`.

## Options

```
episodeqc check PATHS [-p PROFILE] [-f text|json|csv|github|markdown] [--strict]
                      [--disable CHECK] [--series-tolerance LU] [--no-series]
                      [-j JOBS] [-v]
episodeqc normalize PATHS -o OUT [-p PROFILE]
episodeqc profiles
```

`.episodeqc.toml` in the current folder (or `-c FILE`) sets defaults:

```toml
profile = "examples/audio-app.toml"
disable = ["dual-mono"]
strict = true
series_tolerance = 1.0
```

Input: anything libsndfile reads (WAV, FLAC, OGG, Opus, AIFF, MP3), plus
AAC in .m4a, .aac or .mp4 through ffmpeg when it is installed, streamed in
chunks like everything else.

`normalize` writes a copy with the suggested gain, in the input's own
format. It keeps the folder layout and won't overwrite the input. It only
applies plain gain: if reaching the target would push peaks over the
limit, it skips the file and says it needs a limiter.

## In CI

```yaml
- uses: Rakshit-gen/episodeqc@main
  with:
    paths: episodes/
    profile: examples/audio-app.toml
```

Problems show up as annotations on the run, and a table goes to the job
summary.

## Measured vs Claimed

| Claim | Value | How measured | Date |
|---|---|---|---|
| Defects caught | 154 of 154 planted, 1 false alarms | `scripts/eval.py WORK 1` (held-out seed), 24 TTS episodes | 2026-12-14 |
| Speed | 10 min episode in 6.61 s (91x real time) | `scripts/bench.py 10`, Apple M4, Python 3.13 | 2026-12-14 |
| Memory | 283 MB peak RSS, 103 MB of it before analysis | same run, `ru_maxrss` | 2026-12-14 |
| Season scale | 1,000 episodes in 3.71 s | `scripts/bench.py --season 1000` | 2026-12-14 |
| Bandwidth | MP3 at 64 and 128 kbit/s read 17.0 and 20.75 kHz; an independent FFT puts their cutoffs near 17 and 20.5 kHz | one-off check during tuning | 2026-12-14 |
| AAC input | an .m4a reads within 0.02 LU of its source | one-off check; `tests/test_cli.py` allows 0.2 | 2026-12-14 |
| Loudness accuracy | within 0.05 LU of pyloudnorm | `tests/test_reference.py`, 6 mixed-level signals | 2026-10-12 |
| BS.1770 filter | matches the 48 kHz coefficient tables to 1e-8 | `tests/test_kweight.py` | 2026-10-12 |

## Status and limits

Works: everything above, with 139 tests. The evaluation needs macOS
(for `say`) and ffmpeg; the tests run anywhere.

Not checked yet:

- **Music masking the voice.** A bed mixed too loud under dialogue is a
  common complaint, but telling voice from music needs a speech model,
  and this tool stays plain signal processing.
- **Mispronunciation, wrong language, wrong script.** Same reason: that
  needs speech recognition.
- **Garbled renders on their own.** The broken render in the evaluation
  was caught by comparing it with the rest of its season (`series-sound`).
  A season where every episode is broken the same way would pass.
- **Real catalog audio.** The detection numbers come from synthetic TTS
  seasons. Expect more false alarms on dramatised shows with sound
  effects, and tune `max_clicks` and `max_repeat` on your own audio.

`normalize` leaves limiting to a real mastering tool on purpose. Noise
floor and silence use unweighted levels, so low rumble counts the same as
hiss.
