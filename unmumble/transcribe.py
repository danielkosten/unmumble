"""Stereo WAV -> speaker-labelled transcript via local whisper.cpp.

`whisper-cli --diarize` assigns a speaker per segment by comparing the two
channels of a stereo file. Because `record.merge_to_stereo` always puts the
microphone on the LEFT and the system audio on the RIGHT, speaker 0 is you and
speaker 1 is everyone else — no diarization model, no cloud, no extra download.

Limitation worth knowing: remote participants are mixed into one channel by the
meeting app before this code ever sees them, so they cannot be told apart from
each other. "You vs the room" is the resolution this design can offer.

Two flags in the command line below are the reason this module exists rather
than a one-line `whisper-cli` call: `-mc 0` and `--vad`. Read their comments in
`transcribe()`.
"""

from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path

from . import corrections
from .settings import SETTINGS
from .tables import parse_bold_terms
from .types import (
    LOCAL_SPEAKER,
    MIC_SOURCE,
    REMOTE_SPEAKER,
    SYSTEM_SOURCE,
    Segment,
)

_log = logging.getLogger(__name__)

# "[00:00:04.280 --> 00:00:07.880]  (speaker 1) Some text here."
_SEGMENT = re.compile(
    r"^\[(?P<start>\d{2}:\d{2}:\d{2}\.\d{3})\s*-->\s*(?P<end>\d{2}:\d{2}:\d{2}\.\d{3})\]\s*"
    r"(?:\(speaker (?P<speaker>\d+)\)\s*)?(?P<text>.+?)\s*$"
)

# Whisper truncates any longer prompt at n_text_ctx/2 (~224 tokens on a large
# model). A 37-row glossary measured ~95 tokens, comfortably under; this cap is
# a defensive backstop against a glossary growing later.
_PROMPT_CHAR_CAP = 800


# Lines whisper invents when it thinks the video ended. Counted out before two
# transcripts' lengths are compared, or a cut answer padded with one of these
# passes for a whole one.
_SIGN_OFF = re.compile(
    r"(?:thanks?(?: you)?(?: so much)? for watching|please subscribe(?: to my channel)?"
    r"|subscribe(?: to (?:our|my) channel)?(?: for more videos)?"
    r"|see you next time|www\.\S+)[\s!.]*",
    re.IGNORECASE,
)


class TranscribeError(RuntimeError):
    """whisper-cli missing, model missing, or produced no usable output."""


def _speaker_name(raw: str | None) -> str:
    if raw is None:
        return ""
    return LOCAL_SPEAKER if raw == "0" else REMOTE_SPEAKER


def _source_name(raw: str | None, mono_source: str | None) -> str:
    """Per-segment `source`, mirroring the LEFT=mic / RIGHT=system convention.

    Stereo (`raw` present): speaker 0 = mic channel, speaker 1 = system channel
    — no guessing, just the channel label. Mono (`raw` is None, diarize off):
    every segment came from whichever single track actually had audio, given by
    the caller as `mono_source` — never guessed here.
    """
    if raw is None:
        return mono_source or MIC_SOURCE
    return MIC_SOURCE if raw == "0" else SYSTEM_SOURCE


def microphone_share(segments: list[Segment]) -> float:
    """Fraction of segments whose `source` is the microphone track.

    Used to tell solo narration (one person talking to themselves, mic-only)
    apart from an actual conversation. Returns 0.0 for an empty list — nothing
    to measure, the caller decides what that means.
    """
    if not segments:
        return 0.0
    mic = sum(1 for s in segments if s.source == MIC_SOURCE)
    return mic / len(segments)


def _glossary_terms() -> list[str]:
    """Parse `SETTINGS.glossary_path` table rows into a flat list of terms.

    Degrade-never-raise: a missing or unreadable file, or a file with zero
    parseable rows, returns `[]` — the caller then transcribes with no
    `--prompt` at all rather than failing the whole recording.
    """
    path = SETTINGS.glossary_path
    if path is None:
        return []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (FileNotFoundError, OSError, UnicodeDecodeError) as exc:
        _log.warning("glossary unreadable (%s) — transcribing without vocabulary prompt", exc)
        return []

    terms = parse_bold_terms(text)
    if not terms:
        _log.warning("glossary yielded zero terms — transcribing without vocabulary prompt")
    return terms


def _vocabulary_prompt() -> str | None:
    """Comma-joined glossary terms for whisper's `--prompt`, or None.

    Subtracts `corrections.canonical_terms()` first: the `--prompt` has a hard
    ~224-token cap and is a weak nudge, not a constraint — measured on a real
    transcript, two brand names were ALREADY in this prompt and still came out
    mangled four ways each. A term the deterministic post-pass fixes AFTER
    transcription does not need to also spend prompt budget before it, so one
    rule owns each term and no second list can drift out of sync with it.

    Truncated to `_PROMPT_CHAR_CAP` characters on a whole-term boundary — a term
    is either included in full or dropped, never cut in half.
    """
    terms = _glossary_terms()
    if not terms:
        return None

    owned = corrections.canonical_terms()
    terms = [term for term in terms if term not in owned]
    if not terms:
        return None

    joined = ", ".join(terms)
    if len(joined) <= _PROMPT_CHAR_CAP:
        return joined

    kept: list[str] = []
    length = 0
    for term in terms:
        addition = len(term) + (2 if kept else 0)  # ", " separator
        if length + addition > _PROMPT_CHAR_CAP:
            break
        kept.append(term)
        length += addition
    _log.warning(
        "glossary prompt truncated to %d/%d terms (%d chars, cap %d)",
        len(kept),
        len(terms),
        length,
        _PROMPT_CHAR_CAP,
    )
    return ", ".join(kept)


def transcribe(
    wav_path: Path,
    *,
    lang: str,
    diarize: bool,
    mono_source: str | None = None,
    glossary: list[str] | None = None,
) -> list[Segment]:
    """Run whisper-cli and return parsed segments (empty when nothing was said).

    `mono_source` ("microphone" | "system") is required context when `diarize`
    is False — whisper emits no `(speaker N)` marker on a mono file, so the
    caller must say which single track actually had audio. Ignored when
    `diarize` is True.

    `glossary` overrides the terms read from `SETTINGS.glossary_path`. Pass a
    list to supply vocabulary from anywhere; pass `[]` for no prompt at all.
    """
    if not SETTINGS.whisper_cli.exists():
        raise TranscribeError(f"whisper-cli not found: {SETTINGS.whisper_cli}")
    if not SETTINGS.whisper_model.exists():
        raise TranscribeError(f"whisper model not found: {SETTINGS.whisper_model}")

    cmd = [
        str(SETTINGS.whisper_cli),
        "-m",
        str(SETTINGS.whisper_model),
        "-f",
        str(wav_path),
        "-l",
        lang,
    ]
    if diarize:
        cmd.append("-di")

    # `-mc 0`: never carry the previous window's text into the next one.
    # whisper.cpp keeps that context by default, which is what turns one bad
    # guess into a decode loop that repeats the same sentence for minutes.
    # Measured on one real recording: the full-file run produced 805 segments,
    # 700 of them one repeated line; re-running the SAME audio with `-mc 0` gave
    # 137 segments and 3. The same 3-minute slice transcribed standalone (fresh
    # context) was always clean, which is what isolates carryover as the cause
    # rather than the audio or the model.
    cmd += ["-mc", "0"]

    # Voice-activity detection: whisper only ever sees the stretches Silero
    # marks as speech, so it has no silence left to invent lines over. Skipped
    # (with a warning, never an error) when the model file is absent — a
    # recording still transcribes, just with the silence hallucinations back.
    if SETTINGS.vad_model.exists():
        cmd += [
            "--vad",
            "-vm",
            str(SETTINGS.vad_model),
            "-vmsd",
            str(SETTINGS.vad_max_speech_seconds),
            "-vsd",
            str(SETTINGS.vad_min_silence_ms),
        ]
    else:
        _log.warning(
            "VAD model missing (%s) — transcribing without it; silence may hallucinate",
            SETTINGS.vad_model,
        )

    prompt = _prompt_from(glossary)
    # Deliberately NOT `--carry-initial-prompt`: measured over a 47 s file it
    # made no difference, and its effect over real meeting-length audio (does it
    # keep re-biasing every window, or just the first?) is unverified. Don't add
    # it speculatively without measuring that first.

    _log.info("transcribing %s (lang=%s, diarize=%s)", wav_path.name, lang, diarize)
    if not prompt:
        return _run(cmd, mono_source)
    segments = _run([*cmd, "--prompt", prompt], mono_source)
    if not SETTINGS.prompt_cut_check:
        return segments
    return _unless_cut_short(segments, cmd, mono_source)


def _run(cmd: list[str], mono_source: str | None) -> list[Segment]:
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise TranscribeError(f"whisper-cli failed: {result.stderr.strip()[-300:]}")
    return parse_output(result.stdout, mono_source=mono_source)


def _words(segments: list[Segment]) -> int:
    return sum(len(_SIGN_OFF.sub(" ", segment.text).split()) for segment in segments)


def _unless_cut_short(
    prompted: list[Segment], cmd: list[str], mono_source: str | None
) -> list[Segment]:
    """Keep the prompted transcript unless a prompt-free rerun shows it stopped early.

    A vocabulary prompt can make whisper stop part-way through the audio and
    close with an invented sign-off; the same audio without the prompt comes back
    whole. The prompted answer is the better one when it is complete (it spells
    the names), so it only loses when it has visibly fewer words than the plain
    one, by `SETTINGS.prompt_cut_ratio`. A failed plain run keeps the prompted one.
    """
    try:
        plain = _run(cmd, mono_source)
    except (TranscribeError, OSError) as exc:
        _log.warning("prompt-free rerun failed (%s) — keeping the prompted transcript", exc)
        return prompted
    kept, bare = _words(prompted), _words(plain)
    if kept < SETTINGS.prompt_cut_ratio * bare:
        _log.warning(
            "vocabulary prompt cut the transcript short (%d vs %d words) — using the plain run",
            kept,
            bare,
        )
        return plain
    return prompted


def _prompt_from(glossary: list[str] | None) -> str | None:
    if glossary is None:
        return _vocabulary_prompt()
    terms = [term for term in glossary if term not in corrections.canonical_terms()]
    if not terms:
        return None
    joined = ", ".join(terms)
    return (
        joined if len(joined) <= _PROMPT_CHAR_CAP else joined[:_PROMPT_CHAR_CAP].rsplit(", ", 1)[0]
    )


def parse_output(stdout: str, *, mono_source: str | None = None) -> list[Segment]:
    """whisper-cli's stdout -> segments. Pure, so it is trivial to test."""
    segments: list[Segment] = []
    for line in stdout.splitlines():
        match = _SEGMENT.match(line.strip())
        if not match:
            continue
        text = match.group("text").strip()
        # whisper emits bracketed markers for non-speech; they are noise in a
        # conversation transcript.
        if not text or (text.startswith("[") and text.endswith("]")):
            continue
        segments.append(
            Segment(
                start=match.group("start"),
                end=match.group("end"),
                speaker=_speaker_name(match.group("speaker")),
                text=text,
                source=_source_name(match.group("speaker"), mono_source),
            )
        )
    return segments


def render(segments: list[Segment]) -> str:
    """Segments -> readable markdown transcript with speaker labels."""
    lines: list[str] = []
    previous_speaker: str | None = None
    for segment in segments:
        # Blank line between speaker turns; consecutive lines from one speaker
        # read as a paragraph.
        if segment.speaker != previous_speaker and previous_speaker is not None:
            lines.append("")
        stamp = segment.start[:8]  # HH:MM:SS
        if segment.speaker:
            lines.append(f"**{segment.speaker}** [{stamp}] {segment.text}")
        else:
            lines.append(f"[{stamp}] {segment.text}")
        previous_speaker = segment.speaker
    return "\n".join(lines)
