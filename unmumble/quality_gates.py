"""Pure predicates that decide whether a transcript is worth keeping.

Every function here takes segments and returns a reason string or `None`.
Nothing here deletes, notifies or writes — that is the caller's call, on the
caller's policy.

Each detector came from a real incident where a transcript full of confident,
well-punctuated English was produced over audio that contained no speech at all.
Whisper does not fail loudly on silence; it invents.
"""

from __future__ import annotations

import logging
import re
from collections import Counter

from .settings import SETTINGS
from .types import MIC_SOURCE, Segment

_log = logging.getLogger(__name__)

REPETITION_COLLAPSE_KEY = "repetition_collapse"
_NON_LATIN_STRIP = re.compile(r"[\s.,!?。、！？]+")
# Trailing only — a line's identity survives the full stop whisper does or
# doesn't put on the end of it, but not its internal words.
_TRAILING_PUNCTUATION = re.compile(r"[\s.,!?…。、！？]+$")
# How much of the offending line a reason string quotes back.
_REASON_LINE_CHARS = 80


def is_repeated_non_latin_glyph(text: str) -> bool:
    """True when `text` is nothing but one non-Latin character, repeated.

    The signature of a misaligned merge: every segment of the garbage output was
    the single hiragana glyph `ん`. `> 0x2AF` clears Latin, Latin-1 Supplement,
    Latin Extended-A/B and IPA Extensions (accented real words), so it only
    fires on scripts like CJK/Hiragana/Katakana/Hangul/Cyrillic — cheap enough
    not to need a real language-detection dependency.
    """
    stripped = _NON_LATIN_STRIP.sub("", text)
    if not stripped:
        return False
    chars = set(stripped)
    if len(chars) != 1:
        return False
    return ord(next(iter(chars))) > 0x2AF


def _normalised_line(text: str) -> str:
    """Case/trailing-punctuation-insensitive key for "the same line again".

    All three of `"What can you do to answer your question?"`, the lowercase
    version, and the same line with no full stop appeared in one hallucinated
    transcript and are one line, not three. Internal words are left alone — a
    fuzzy matcher would start merging lines that are genuinely different, and
    the exact form alone already accounted for 77% of that transcript.
    """
    return _TRAILING_PUNCTUATION.sub("", text.strip()).casefold()


def dominant_line_reason(segments: list[Segment]) -> str | None:
    """ONE line is most of the transcript.

    Measured incident: a macOS audio-device bug recorded 38 of a 43-minute call
    as digital silence, and whisper hallucinated fluent English over it — 342 of
    446 segments (77%) were the byte-identical sentence "What can you do to
    answer your question?", on BOTH channels. The glyph detector scored 0.0 on
    it (Latin script, real words, real punctuation), so a transcript that was
    77% one line was filed as a genuine recording. This check is
    script-agnostic on purpose: what makes it garbage is the domination, not the
    alphabet.

    Run on the CORRECTED segments, never the raw ones: whisper's decode-loop bug
    legitimately repeats one line hundreds of times in a real conversation, and
    `repetition.collapse_repetitions` already folds those runs away. What
    survives collapse is repetition that is NOT one continuous run — the
    measured hallucination alternated between channels, so nothing collapsed and
    all 342 copies remained.
    """
    total = len(segments)
    if total < SETTINGS.garbage_dominant_line_min_segments:
        return None

    counter: Counter[str] = Counter()
    originals: dict[str, str] = {}
    for segment in segments:
        key = _normalised_line(segment.text)
        if not key:  # a blank/punctuation-only segment is not "a line"
            continue
        counter[key] += 1
        originals.setdefault(key, segment.text.strip())

    if not counter:
        return None
    key, hits = counter.most_common(1)[0]
    share = hits / total
    if share <= SETTINGS.garbage_dominant_line_share:
        return None

    line = originals[key]
    if len(line) > _REASON_LINE_CHARS:
        line = line[:_REASON_LINE_CHARS].rstrip() + "…"
    return (
        f"{hits}/{total} segments ({share:.0%}) are the same line {line!r} — "
        "looks like a whisper hallucination on silent audio"
    )


def misaligned_merge_reason(
    raw_segments: list[Segment],
    segments: list[Segment],
    counts: dict[str, int],
) -> str | None:
    """A high collapse ratio AND a dominant non-Latin-glyph share, together.

    Measured incident: a misaligned/corrupted merge fed to whisper produced
    `repetition_collapse=77` on ~401 segments with nearly every remaining
    segment the single hiragana glyph `ん`.

    Both conditions are required, not either alone: a real conversation can also
    collapse a large share of its (ASCII) segments — that is exactly what
    `repetition.collapse_repetitions` is for, and one measured fixture collapses
    89 of 109 segments of a genuine two-way conversation — so the ratio alone
    would misfire. The glyph is what was unique to the hallucination.
    """
    total = len(raw_segments)
    collapse_hits = counts.get(REPETITION_COLLAPSE_KEY, 0)
    high_collapse = bool(total) and collapse_hits / total > SETTINGS.garbage_collapse_ratio

    glyph_count = sum(1 for s in segments if is_repeated_non_latin_glyph(s.text))
    glyph_share = glyph_count / len(segments) if segments else 0.0
    high_glyph_share = bool(segments) and glyph_share > SETTINGS.garbage_glyph_share

    if high_collapse and high_glyph_share:
        return (
            f"repetition_collapse={collapse_hits} on {total} raw segments "
            f"({collapse_hits / total:.0%}), and {glyph_count}/{len(segments)} remaining "
            f"segments ({glyph_share:.0%}) are a single repeated non-Latin glyph — looks "
            "like a whisper hallucination on a misaligned/corrupted merge"
        )
    return None


def garbage_reason(
    raw_segments: list[Segment],
    segments: list[Segment],
    counts: dict[str, int],
) -> str | None:
    """A human-readable reason this transcript is a hallucination, or `None`.

    Two INDEPENDENT signatures, OR'd — each was a real incident, and neither
    would have caught the other. `raw_segments` is whisper's output before the
    correction pass; `segments` is after it; `counts` is the hit-count dict
    `corrections.apply` returned.
    """
    glyph = misaligned_merge_reason(raw_segments, segments, counts)
    return glyph if glyph is not None else dominant_line_reason(segments)


# Whisper wraps non-speech events rather than dropping them: `*sad music*`,
# `[Music]`, `(applause)`, `♪♪♪`. Stripping these is what tells "nobody spoke"
# apart from "somebody spoke quietly".
_NON_SPEECH_MARKER = re.compile(r"\*[^*]*\*|\[[^\]]*\]|\([^)]*\)|[♪♫]+")


def no_speech_reason(segments: list[Segment]) -> str | None:
    """Reason to bin a recording that contains no speech at all, else `None`.

    Measured incident: a 74-second recording that transcribed as three
    `*sad music*` segments became a meeting note. It cleared every other gate —
    long enough, mic share too mixed for solo narration, and three identical
    segments is below the dominant-line threshold.

    ONE real utterance is enough to keep the recording. A call that opens on
    hold music is still a call, and a caller acting on this reason usually
    deletes audio, so it errs hard toward keeping.
    """
    if not segments:
        return "no transcript segments"
    for seg in segments:
        if _NON_SPEECH_MARKER.sub("", seg.text).strip():
            return None
    sample = segments[0].text.strip()[:_REASON_LINE_CHARS]
    return f"no speech in {len(segments)} segment(s) — only non-speech markers, e.g. {sample!r}"


def solo_narration_reason(raw_segments: list[Segment]) -> str | None:
    """Reason this is one person narrating rather than a conversation.

    Measured against `raw_segments` — whisper's output BEFORE the correction
    pass — never the corrected ones. `SETTINGS.solo_narration_mic_share` was
    calibrated against raw whisper output (a real call measured exactly 95% mic
    share, uncorrected); repetition collapse shrinks segment counts
    non-uniformly per speaker and can walk a genuine conversation's ratio across
    that boundary in EITHER direction — a loop on your channel inflates your
    share, a loop on the remote channel deflates theirs — so this cannot be
    patched by nudging the threshold. A calibrated ratio has to be measured on
    the population it was calibrated against.
    """
    if not raw_segments:
        return "no speech found"
    mic_share = (
        sum(1 for s in raw_segments if s.source == MIC_SOURCE) / len(raw_segments)
        if raw_segments
        else 0.0
    )
    if mic_share < SETTINGS.solo_narration_mic_share:
        return None
    return f"solo narration, {len(raw_segments)} segments, {mic_share * 100:.0f}% microphone"
