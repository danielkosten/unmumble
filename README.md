# unmumble

The transcription half of [owlnotes](https://github.com/danielkosten/owlnotes), a meeting
note-taker for macOS. It works on its own too.

Audio in, clean speaker-labelled text out, on a Mac, entirely on the machine.

Whisper is very good at turning speech into words and surprisingly bad at turning
a real meeting into a usable transcript. It loops the same sentence for minutes,
writes fluent English over digital silence, and mishears every name your company
uses. unmumble is the layer that fixes that: a handful of small Python modules
around `whisper-cli`, each one the residue of a recording that came back wrong.

```bash
uv sync
```

```python
from pathlib import Path
from unmumble import corrections, quality_gates, transcribe
from unmumble.settings import SETTINGS

SETTINGS.whisper_cli = Path("/opt/homebrew/bin/whisper-cli")
SETTINGS.whisper_model = Path.home() / "models/ggml-large-v3.bin"
SETTINGS.vad_model = Path.home() / "models/ggml-silero-v5.1.2.bin"
SETTINGS.corrections_path = Path("corrections.md")

raw = transcribe.transcribe(Path("call.wav"), lang="en", diarize=True)
segments, counts = corrections.apply(raw)

if reason := quality_gates.garbage_reason(raw, segments, counts):
    print("not a transcript:", reason)
else:
    print(transcribe.render(segments))
```

## The thing you came here for

**`-mc 0`. One flag, and 700 hallucinated lines become 3.**

whisper.cpp carries the previous window's decoded text forward as context for the
next one. That is usually a small quality win. It is also the mechanism that turns
a single bad guess into a decode loop: once the model has written a sentence, that
sentence is in its own prompt, and it writes it again.

On one 126-minute recording the full-file run produced **805 segments, 700 of them
the same line**. Re-running the *same audio* with `-mc 0` gave **137 segments and
3 repeats**. The three-minute slice around the loop, transcribed on its own with a
fresh context, was always clean — which is what isolates carryover as the cause
rather than the audio, the model, or the language.

It costs a little accuracy on long sentences that straddle a window boundary. Take
the trade. `transcribe.py:196-206`.

## Silence is where the lying happens

Whisper has no way to say "nothing was said here". Given 38 minutes of digital
silence it produced 446 segments of confident, correctly punctuated English.

The fix is not to detect the lie afterwards. It is to not show the model the
silence: Silero VAD (voice activity detection) marks the stretches that contain
speech, and whisper only ever sees those. `transcribe.py:208-225` passes
`--vad -vm <model> -vmsd 10 -vsd 300`.

If the VAD model file is missing, transcription still runs — with a warning, and
with the hallucinations back. A missing optional model should never cost you a
recording.

## A vocabulary prompt can cut a transcript short (optional check)

`--prompt` with a list of names is a nudge that sometimes does more than nudge:
whisper stops part-way through the audio and closes with a line it invented
("Thanks for watching!"). The same audio without the prompt comes back whole.

Set `SETTINGS.prompt_cut_check = True` and unmumble transcribes a second time
without the prompt, then keeps the prompted transcript unless it has fewer than
90% of the plain run's words (`prompt_cut_ratio`). Invented sign-off lines are
counted out first, or a cut transcript padded with one would pass for whole. If
the second run fails, the prompted transcript is kept.

It is **off by default** because it doubles transcription time, and it does
nothing without a glossary.

## Speaker labels without a diarization model

Record the microphone and the system audio as **two separate files**, merge them
into one stereo WAV with the mic hard LEFT and the system hard RIGHT, and
`whisper-cli --diarize` labels every segment by comparing the two channels. No
diarization model, no download, no second pass.

The honest limitation: the meeting app mixes all the remote participants together
before your Mac ever sees them, so they arrive on one channel and cannot be told
apart from each other. **You vs the room** is the resolution this design can
offer. If you need per-person labels for remote participants, you need a real
diarization model and this will not give it to you.

The capture layer is [audiotap](https://github.com/danielkosten/audiotap) — two
Swift tools that record system audio and the mic to two WAVs with no kernel
extension and no screen recording permission.

## The rules engine refuses rules, at load time

A corrections table is `| Wrong | Canonical |` markdown rows you edit by hand,
applied after transcription where the whole transcript is visible at once. That is
where domain vocabulary actually gets fixed — two brand names that were already in
whisper's `--prompt` still came out mangled four different ways each.

`apply(apply(x)) == apply(x)` is a contract here, not a hope, because a pipeline
runs the pass more than once. Five classes of row are **rejected at load** with a
warning naming the row (`corrections.py`, `validate_rows`):

| Rejected row | What it would have done |
|---|---|
| Empty `Wrong` | Compiles to a zero-width alternation branch, so `\b(?:...\|)\b` matches at **every word boundary** and sprays the canonical through the entire transcript. |
| Empty `Canonical` | Loads a rule that deletes the word and logs the hit under an empty rule name. |
| `Wrong` opening or closing on punctuation | Can never satisfy the outer `\b` anchors, so it is a silent no-op the table's owner believes is working. |
| Duplicate `Wrong`, two canonicals | Whichever row sorted last silently wins. First occurrence is kept. |
| Row A's canonical contains row B's wrong | The cross-row hazard: a second pass re-fires B inside the text A just wrote. A true cycle drops both sides. |

Two more classes are **warned about but still loaded**, because only a human can
judge them: a `Wrong` of three characters or fewer (a three-letter code is a coin
flip against real speech), and one containing a common English word — a row for
`Or lease` will happily eat "buy or lease the car".

All rules compile into **one** alternation, longest-wrong-first, so the pattern
scans the original text once and never re-reads its own replacements.

## Repetition collapse, with a clock

A run of three or more near-identical consecutive segments collapses to one —
**but only if each repeat starts within 5 seconds of the last one ending**.

Both numbers are the point. Real speech repeats a short filler twice ("yeah.
yeah."), never three times; the decode loop repeats a full sentence back to back
under a second apart. And someone genuinely saying the same sentence again four
minutes later is a real utterance, which an adjacency-only rule would have
deleted. `repetition.py:20-33`.

The speaker label deliberately does not have to match. During a loop neither
channel is really saying the line, so `--diarize` flips the label at random — the
700-copy run alternated between the two speakers, and a same-speaker rule
collapsed none of it.

## Two hallucination detectors, both from incidents

`quality_gates.py` is pure predicates: segments in, a reason string or `None` out.
Nothing in it deletes or notifies. What to do about a bad transcript is your
policy, not this library's.

- **A single repeated non-Latin glyph** (`:32-47`). The signature of a misaligned
  merge: every segment was the one hiragana character `ん`. The cutoff at U+02AF
  clears Latin Extended and IPA, so accented real words never trip it. Paired with
  a high collapse ratio, never used alone.
- **One line dominating the transcript** (`:64-108`). 342 of 446 segments, 77%,
  byte-identical, on both channels — fluent English, so the glyph detector scored
  zero and the transcript was filed as real. Script-agnostic on purpose: what makes
  it garbage is the domination, not the alphabet.

Both run on the **corrected** segments, after repetition collapse. A real
conversation can legitimately be 82% one line before collapse — one fixture is 90
consecutive "uh huh"s — and running the detector on raw segments bins it. What
survives collapse is repetition that is not one continuous run, which is exactly
what the hallucination was.

The threshold is 50% over at least 30 segments. Measured across eight real
transcripts, the worst legitimate top-line share is 19%.

## The sample-rate lie

The system-audio tap writes `48000` into its WAV header regardless of what the
device is actually capturing at. Put AirPods in and the mic drops to 24 kHz; open
a Slack huddle and it drops to 16. The system file then claims to be half, or a
third, of its real length — and `join=inputs=2` **truncates to the shorter
input**, so the rest of the call silently disappears.

A fixed correction factor would have fixed the first case and broken the second.
The real relationship is that both tracks come off one device clock, so the system
track's true rate is always whatever the microphone declares. `record.py:447-483`
trusts whichever track's own duration already agrees with wall clock and corrects
the other by borrowing that track's declared rate — and only if doing so actually
brings it within 2% of wall clock. Guessing a number that does not fix the problem
is worse than leaving it alone.

Separately, both tracks are padded with silence to the longer one before the join,
because a track can simply stop early: on one recording the system tap died at 70
minutes while the mic ran to 112. The shortfall is **reported**, not raised — the
version that raised refused to transcribe 70 good minutes of a 126-minute call.

## A liveness check is not a watchdog

`is_alive()` asks whether the recorder process exists (`record.py:513-521`). A
recorder that has stopped writing passes that check happily, and nothing looks at
the file again until teardown. One recorder crashed 11 seconds into a 32-minute
call and `is_alive` was satisfied for the remaining 31.

`StallWatch` (`record.py:523-566`) watches the output file's **size**, with a
grace window because recorders buffer, and resets itself when handed a different
recording so a restarted recorder is judged on its own output.

Related: deleting audio goes through `retire()`, which moves the file to a
quarantine folder for a week rather than unlinking it. Every guard protecting a
live recording is a judgement call that can be wrong once.

## Starting a recording without a permission prompt

Core Audio publishes which processes are holding the microphone, and reading that
list costs **zero** privacy permissions. `detect.py` polls it forever without a
single prompt, so the expensive permission-carrying capture starts only when there
is actually something to record.

Two debounces: an event-driven one against `audioprocs --watch`, and a count-based
fallback when that child is missing, dead, or stale. The child is cross-checked
against a fresh one-shot read every 20 seconds, because a watcher can heartbeat
happily through a Mac sleeping and see nothing for 16 minutes afterwards.

## Requirements

- macOS 14.2+ (for [audiotap](https://github.com/danielkosten/audiotap)'s Core
  Audio process taps; the transcription half runs anywhere)
- Python 3.12+, `uv`
- `whisper-cli` from [whisper.cpp](https://github.com/ggml-org/whisper.cpp) —
  `brew install whisper-cpp`
- A Whisper model, `ggml-large-v3.bin` or similar
- `ffmpeg` and `ffprobe`, for the merge
- Optional but strongly recommended: a Silero VAD model in ggml form

Every path is a field on `unmumble.settings.SETTINGS`. Nothing reads the
environment or a config file on your behalf.

## Notes

- `examples/corrections.example.md` and `examples/glossary.example.md` document
  both table formats, including the rows the loader will refuse.
- The modules are independent. Run `quality_gates` over segments from a completely
  different transcriber, or `detect` with your own recorder.
- Every number in this README was measured on real recordings. The recordings
  themselves are not here, and the test fixtures are invented text with the same
  shape.
- Extracted from a larger private system, so the commit history starts here. Treat
  it as a working reference rather than a supported product.

MIT.
