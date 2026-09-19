"""Collapsing whisper's decode-loop repeats — the same sentence, many times over.

Separate from `corrections.py` because it is a different kind of fix: the
corrections table repairs words the model got wrong, this repairs the model
talking to itself.
"""

from __future__ import annotations

import re

from .types import Segment

# A run of consecutive, near-identical segments must be at least this long to
# collapse. Real speech repeats a short filler at most twice ("yeah. yeah.");
# whisper's decode-loop bug repeats a full sentence far more (measured 11x on
# one real transcript, 700x on another). 3 separates the bug from natural
# repetition without needing to guess an exact whisper-specific number.
_REPEAT_COLLAPSE_THRESHOLD = 3
RULE_NAME = "repetition_collapse"

# Maximum gap, in seconds, between one repeat and the next for a run to still
# count as the SAME decode-loop bug. Measured on a real 11x run: consecutive
# repeats are back-to-back, well under 1 s apart (`end` of one == `start` of the
# next). A genuine repeated line — someone says the same sentence again minutes
# later — is a real utterance, not an artifact, and must survive. 5 s is a
# generous margin over the measured back-to-back timing while still ruling out
# anything separated by an actual gap in the conversation.
_MAX_REPEAT_GAP_SECONDS = 5.0

_TIMESTAMP = re.compile(r"^(?P<h>\d{2}):(?P<m>\d{2}):(?P<s>\d{2})\.(?P<ms>\d{3})$")

_PUNCTUATION = re.compile(r"[^\w\s]", re.UNICODE)


def _normalize_for_repeat(text: str) -> str:
    """Case/punctuation-insensitive key for "near-identical" repeat detection."""
    return _PUNCTUATION.sub("", text).strip().lower()


def timestamp_seconds(timestamp: str) -> float | None:
    """`HH:MM:SS.mmm` -> seconds, or `None` on any other format.

    `None` on parse failure is a deliberate fallback, not an error: whisper
    always emits this exact format, so a mismatch only ever means a synthetic
    timestamp — treat that as "gap unmeasurable", never crash the pass over it.
    """
    match = _TIMESTAMP.match(timestamp)
    if not match:
        return None
    h, m, s, ms = (int(match.group(name)) for name in ("h", "m", "s", "ms"))
    return h * 3600 + m * 60 + s + ms / 1000


def _gap_within_threshold(prev_end: str, next_start: str) -> bool:
    """Is the pause between two candidate repeats short enough to be the same
    decode-loop run, rather than a real repeated utterance minutes apart?

    Unmeasurable timestamps fall back to "yes" — the adjacency-only behaviour
    this gate is layered on top of, so a malformed or synthetic timestamp
    degrades to the prior behaviour rather than silently disabling collapse.
    """
    prev_seconds = timestamp_seconds(prev_end)
    next_seconds = timestamp_seconds(next_start)
    if prev_seconds is None or next_seconds is None:
        return True
    return (next_seconds - prev_seconds) <= _MAX_REPEAT_GAP_SECONDS


def collapse_repetitions(segments: list[Segment]) -> tuple[list[Segment], int]:
    """Collapse runs of `_REPEAT_COLLAPSE_THRESHOLD`+ identical segments to one.

    A run requires near-identical text AND a gap no larger than
    `_MAX_REPEAT_GAP_SECONDS` since the previous repeat. Collapsing across a
    real time gap would erase a genuine repeated line rather than the artifact.

    The speaker label deliberately does NOT have to match. `--diarize` decides
    the speaker by comparing the two channels, and during a decode loop neither
    channel is really saying the line, so the label flips at random — one
    measured 805-segment transcript was 700 back-to-back copies of a single
    sentence alternating between the two speakers, and a same-speaker rule
    collapsed none of it. Two people genuinely echoing each other ("Okay." /
    "Okay.") stays safe because that needs three copies inside five seconds,
    which real conversation does not produce.

    The kept segment is the first of the run; when the run mixes speakers its
    label is whichever one whisper emitted first, no more trustworthy than the
    rest of the loop.
    """
    collapsed: list[Segment] = []
    hits = 0
    run: list[Segment] = []

    def flush() -> None:
        nonlocal hits
        if len(run) >= _REPEAT_COLLAPSE_THRESHOLD:
            hits += len(run) - 1
            collapsed.append(run[0])
        else:
            collapsed.extend(run)

    for segment in segments:
        if (
            run
            and _normalize_for_repeat(segment.text) == _normalize_for_repeat(run[-1].text)
            and _gap_within_threshold(run[-1].end, segment.start)
        ):
            run.append(segment)
        else:
            flush()
            run = [segment]
    flush()
    return collapsed, hits
