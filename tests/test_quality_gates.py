"""The hallucination signatures, and where each threshold sits.

The regression that matters most is `test_a_real_conversations_top_line_share_is_not_garbage`
— a false positive here silently bins a real recording, which is the
unrecoverable direction.
"""

from __future__ import annotations

from unmumble import quality_gates
from unmumble.types import Segment

_HALLUCINATION = "What can you do to answer your question?"


def _segment(text: str, index: int, source: str = "system") -> Segment:
    speaker = "Me" if source == "microphone" else "Them"
    return Segment(start=str(index), end=str(index), speaker=speaker, text=text, source=source)


def test_one_line_dominating_the_transcript_is_garbage() -> None:
    """The measured incident: 38 of a 43-minute call recorded as digital silence
    by a macOS audio-device bug, whisper hallucinating fluent English over it,
    and 342 of 446 segments the byte-identical sentence below — 196 on the
    system track, 172 on the microphone. Latin script, real punctuation, so the
    glyph signature scored 0.0 and this was filed as a real recording."""
    segments = [
        _segment(_HALLUCINATION, i, "system" if i % 2 else "microphone") for i in range(342)
    ]
    segments += [_segment(f"real line {i}", 400 + i) for i in range(104)]

    reason = quality_gates.garbage_reason(segments, segments, {})

    assert reason is not None
    assert "342/446 segments (77%)" in reason
    assert _HALLUCINATION in reason
    assert "hallucination" in reason


def test_a_real_conversations_top_line_share_is_not_garbage() -> None:
    """THE regression test. Measured across eight real transcripts, the worst
    legitimate top-line share is 19% ("yeah."); typical is 6-13%. Those have to
    come through untouched, or the gate destroys what it exists to protect."""
    segments = [_segment("yeah.", i, "microphone") for i in range(19)]
    segments += [_segment(f"a real sentence {i}", 100 + i) for i in range(81)]

    assert quality_gates.garbage_reason(segments, segments, {}) is None


def test_case_and_trailing_punctuation_are_the_same_line() -> None:
    """Whisper varies capitalisation and the closing full stop between otherwise
    identical hallucinated segments (all three spellings of the measured line
    appeared), so counting them separately would halve the measured share and
    let the transcript through."""
    variants = ["Yeah.", "yeah", "YEAH!", "yeah."]
    segments = [_segment(variants[i % 4], i) for i in range(32)]
    segments += [_segment(f"distinct {i}", 100 + i) for i in range(8)]

    reason = quality_gates.garbage_reason(segments, segments, {})

    assert reason is not None
    assert "32/40 segments (80%)" in reason


def test_a_short_all_filler_recording_is_not_garbage() -> None:
    """ "yeah / yeah / okay / bye" is legitimately ~100% one line. A share only
    means something once there are enough segments to measure it, and a
    hallucination on silent audio is always long-form."""
    segments = [_segment("yeah.", i, "microphone") for i in range(4)]

    assert quality_gates.garbage_reason(segments, segments, {}) is None


def test_repeated_non_latin_glyph_signature_still_fires() -> None:
    """The other signature is not replaced by the newer one: a misaligned merge,
    `repetition_collapse=77` on ~401 raw segments, nearly every remaining
    segment the single hiragana glyph. Both detectors are independent and OR'd."""
    raw = [_segment("ん", i) for i in range(401)]
    segments = [_segment("ん", i) for i in range(20)]
    segments += [_segment(f"filler {i}", 100 + i, "microphone") for i in range(5)]

    reason = quality_gates.garbage_reason(raw, segments, {"repetition_collapse": 77})

    assert reason is not None
    assert "non-Latin glyph" in reason


def test_accented_latin_words_are_not_a_non_latin_glyph() -> None:
    """The cutoff at 0x2AF clears Latin Extended and IPA, so ordinary accented
    words never trip the detector."""
    assert quality_gates.is_repeated_non_latin_glyph("Bergström") is False
    assert quality_gates.is_repeated_non_latin_glyph("ん、ん。ん") is True
    assert quality_gates.is_repeated_non_latin_glyph("   ") is False


def test_decode_loop_repeat_in_a_real_conversation_survives_collapse() -> None:
    """19 distinct lines from one speaker plus a 90-segment "uh huh" decode-loop
    repeat from the other — 82% of the RAW segments are one line.
    `repetition.collapse_repetitions` folds that run to one before this gate
    sees it, which is exactly why the dominant-line check is measured on the
    CORRECTED segments and not the raw ones."""
    raw = [_segment(f"line {i}", i, "microphone") for i in range(40)]
    raw += [_segment("uh huh", 100 + i) for i in range(90)]
    corrected = [_segment(f"line {i}", i, "microphone") for i in range(40)]
    corrected += [_segment("uh huh", 100)]

    assert len(corrected) > 30  # past the min-segments floor, so this is a real verdict
    assert quality_gates.garbage_reason(raw, corrected, {"repetition_collapse": 89}) is None


# --- no speech at all -------------------------------------------------------


def test_only_non_speech_markers_is_not_speech() -> None:
    """Measured, verbatim: a 74-second recording whose entire transcript was
    three `*sad music*` segments was filed as a real note. It cleared every
    existing gate — long enough, mic share too mixed for solo narration, and no
    dominant *line* because three identical segments is below that threshold."""
    segments = [
        _segment("*sad music*", 0, source="system"),
        _segment("*sad music*", 1, source="microphone"),
        _segment("*sad music*", 2, source="microphone"),
    ]
    assert quality_gates.no_speech_reason(segments) is not None


def test_bracketed_and_musical_note_markers_are_not_speech() -> None:
    """The other shapes whisper emits for the same thing."""
    segments = [
        _segment("[Music]", 0),
        _segment("♪♪♪", 1),
        _segment("(applause)", 2),
        _segment("   ", 3),
    ]
    assert quality_gates.no_speech_reason(segments) is not None


def test_one_real_sentence_among_markers_is_speech() -> None:
    """A call that opens on hold music is still a call. One real utterance is
    enough — acting on this reason deletes audio, so it errs toward keeping."""
    segments = [
        _segment("[Music]", 0),
        _segment("*music*", 1),
        _segment("Right, shall we start?", 2, source="microphone"),
    ]
    assert quality_gates.no_speech_reason(segments) is None


def test_a_normal_conversation_is_speech() -> None:
    segments = [_segment(f"Line number {i} of an ordinary call.", i) for i in range(20)]
    assert quality_gates.no_speech_reason(segments) is None


def test_empty_transcript_is_not_speech() -> None:
    assert quality_gates.no_speech_reason([]) is not None


# --- solo narration ---------------------------------------------------------


def test_a_mic_only_transcript_is_solo_narration() -> None:
    segments = [_segment(f"note to self {i}", i, "microphone") for i in range(40)]
    reason = quality_gates.solo_narration_reason(segments)
    assert reason is not None
    assert "100% microphone" in reason


def test_a_two_sided_transcript_is_not_solo_narration() -> None:
    segments = [_segment(f"mine {i}", i, "microphone") for i in range(30)]
    segments += [_segment(f"theirs {i}", 100 + i) for i in range(10)]
    assert quality_gates.solo_narration_reason(segments) is None


def test_no_segments_at_all_is_reported() -> None:
    assert quality_gates.solo_narration_reason([]) == "no speech found"
