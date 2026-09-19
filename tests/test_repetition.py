"""Decode-loop runs that alternate speakers.

Measured on one real recording: 700 of 805 segments were the same sentence in
exactly-1.000 s slices, and `--diarize`'s channel comparison flipped the speaker
label back and forth across the run because neither channel was really saying
it. An earlier version of this rule required an identical speaker, so an
A/B/A/B run never reached the collapse threshold and the whole loop shipped
verbatim.
"""

from __future__ import annotations

from unmumble.repetition import collapse_repetitions, timestamp_seconds
from unmumble.types import Segment


def _seg(start: str, end: str, speaker: str, text: str) -> Segment:
    return Segment(start=start, end=end, speaker=speaker, text=text, source="microphone")


def test_collapses_a_run_that_flips_speaker_every_segment() -> None:
    segments = [
        _seg("00:20:31.000", "00:20:32.000", "Me", "I'm going to restart the server."),
        _seg("00:20:32.000", "00:20:33.000", "Them", "I'm going to restart the server."),
        _seg("00:20:33.000", "00:20:34.000", "Me", "I'm going to restart the server."),
        _seg("00:20:34.000", "00:20:35.000", "Them", "I'm going to restart the server."),
    ]
    collapsed, hits = collapse_repetitions(segments)
    assert [s.text for s in collapsed] == ["I'm going to restart the server."]
    assert hits == 3


def test_real_repeat_after_a_pause_still_survives() -> None:
    segments = [
        _seg("00:01:00.000", "00:01:02.000", "Me", "Yes."),
        _seg("00:05:00.000", "00:05:02.000", "Them", "Yes."),
        _seg("00:09:00.000", "00:09:02.000", "Me", "Yes."),
    ]
    collapsed, hits = collapse_repetitions(segments)
    assert len(collapsed) == 3
    assert hits == 0


def test_two_speakers_echoing_each_other_twice_is_not_a_loop() -> None:
    segments = [
        _seg("00:01:00.000", "00:01:01.000", "Me", "Okay."),
        _seg("00:01:01.000", "00:01:02.000", "Them", "Okay."),
        _seg("00:01:02.000", "00:01:04.000", "Them", "Let's do it."),
    ]
    collapsed, hits = collapse_repetitions(segments)
    assert len(collapsed) == 3
    assert hits == 0


def test_case_and_punctuation_differences_are_still_the_same_line() -> None:
    segments = [
        _seg("00:01:00.000", "00:01:01.000", "Me", "Okay."),
        _seg("00:01:01.000", "00:01:02.000", "Them", "okay"),
        _seg("00:01:02.000", "00:01:03.000", "Me", "OKAY!"),
    ]
    collapsed, hits = collapse_repetitions(segments)
    assert len(collapsed) == 1
    assert hits == 2


def test_an_unparseable_timestamp_falls_back_to_adjacency() -> None:
    """Synthetic timestamps make the gap unmeasurable. That degrades to the
    adjacency-only behaviour this gate was layered on top of, never to a crash
    and never to silently disabling collapse."""
    segments = [_seg("x", "x", "Me", "same line") for _ in range(4)]
    collapsed, hits = collapse_repetitions(segments)
    assert len(collapsed) == 1
    assert hits == 3


def test_timestamp_seconds_parses_and_rejects() -> None:
    assert timestamp_seconds("01:02:03.500") == 3723.5
    assert timestamp_seconds("nonsense") is None


def test_an_empty_transcript_collapses_to_nothing() -> None:
    assert collapse_repetitions([]) == ([], 0)
