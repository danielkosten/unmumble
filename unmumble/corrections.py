"""Deterministic post-transcription corrections: no model, no network, no tokens.

Whisper's `--prompt` is a weak nudge, not a constraint. Measured on a real
982-line transcript, two brand names that were ALREADY in the prompt still came
out mangled four ways each. A correction pass run AFTER transcription, where
the whole transcript is visible at once, is what actually fixes it.

Rules live in a hand-editable markdown file: `## ` section headings and
two-column `| Wrong | Canonical |` tables (see `examples/corrections.example.md`).
The path is a parameter — nothing here knows where your file lives.

Two ways in:

- **Segment-level** (`apply`) — corrects a list of `Segment`s and collapses
  whisper's decode-loop repeats, returning per-rule hit counts.
- **String-level** (`apply_text`) — text in, text out, for callers that don't
  need counts. Warns at most once per file per process, so a long-lived poller
  can call it on every message.

Degrade-never-raise throughout: an unreadable or malformed rules file logs one
warning and returns the input unchanged. A correction pass must never cost a
transcript.

The load-time gate is the part worth reading: `validate_rows` refuses five
classes of hand-edit slip outright, because `apply(apply(x)) == apply(x)` is a
contract here, not a hope.
"""

from __future__ import annotations

import logging
import re
from dataclasses import replace
from pathlib import Path

from . import repetition, tables
from .settings import SETTINGS
from .types import Segment

_log = logging.getLogger(__name__)

# A `Wrong` cell this short, matched case-insensitively, is a coin flip against
# a real word or code (a three-letter airport code inside a travel company's
# transcript, say). Flagged at load time so the next short row gets a human
# look before it ships, not deleted automatically — some short rows are a real
# acronym mishearing and entirely legitimate.
_HAZARD_MAX_SHORT_LEN = 3

# Common English words a `Wrong` cell's tokens are checked against. Deliberately
# a tiny hand-picked set, NOT a dictionary dependency — this only needs to catch
# the obvious repeat offenders cheaply. Checked per-TOKEN (split on whitespace),
# not against the whole `Wrong` string, since the collision risk lives in one
# ordinary word inside an otherwise-fine phrase ("buy or lease the car" being
# eaten by an `Or lease` row).
_COMMON_ENGLISH_WORDS = frozenset(
    {
        "orally",
        "verbally",
        "actually",
        "literally",
        "early",
        "story",
        "path",
        "fair",
        "air",
        "airfield",
        "bath",
        "math",
        "in",
        "or",
    }
)


def _embedded_in_own_canonical(wrong: str, canonical: str) -> tuple[str, str] | None:
    """`(prefix, suffix)` around `wrong` inside its own `canonical`, or `None`.

    A row whose `Wrong` text is literally inside its own `Canonical` (`Gullwing`
    inside `The Gullwing`) re-fires on text that already reads as the canonical
    form — every re-run, or whisper simply getting the name right, compounds it
    further, unbounded. `None` means `wrong` is not embedded: the common case,
    no guard needed.

    This ONLY guards a row against its OWN canonical. A row whose canonical
    contains a DIFFERENT row's wrong-string slips straight past this lookaround;
    that cross-row case is rejected at LOAD time instead (`validate_rows`).
    """
    idx = canonical.lower().find(wrong.lower())
    if idx == -1:
        return None
    prefix, suffix = canonical[:idx], canonical[idx + len(wrong) :]
    if not prefix and not suffix:
        return None  # wrong == canonical verbatim, not a real hazard
    return prefix, suffix


# Hazards already named this process, keyed `(kind, wrong, canonical)`. Noise
# that repeats is noise nobody reads, and it buries the row-REJECTED warnings
# (which are actionable) under rows that are merely worth a look. Deduped per
# process, not suppressed: a hand-edit that ADDS a hazard row produces a new key
# and still warns immediately.
_warned_hazards: set[tuple[str, str, str]] = set()


def _warn_once(kind: str, wrong: str, canonical: str, message: str) -> None:
    key = (kind, wrong, canonical)
    if key in _warned_hazards:
        return
    _warned_hazards.add(key)
    _log.warning(message, wrong, canonical)


def _warn_hazards(rows: list[tuple[str, str]]) -> None:
    """Load-time guard: log every row worth a human double-check, once each.

    Never drops a row — a wrong canonical is worse than a missing one, but a
    hazard nobody knows about is worse still. This only names it.
    """
    for wrong, canonical in rows:
        if _embedded_in_own_canonical(wrong, canonical) is not None:
            _warn_once(
                "self_substring",
                wrong,
                canonical,
                "corrections hazard: %r -> %r — wrong is a substring of its own "
                "canonical; guarding against non-idempotent re-firing",
            )
        if len(wrong) <= _HAZARD_MAX_SHORT_LEN:
            _warn_once(
                "short_wrong",
                wrong,
                canonical,
                "corrections hazard: %r -> %r — short wrong-string matched "
                "case-insensitively, verify it can't collide with a real word/code",
            )
        if any(token.lower() in _COMMON_ENGLISH_WORDS for token in wrong.split()):
            _warn_once(
                "common_word",
                wrong,
                canonical,
                "corrections hazard: %r -> %r — wrong-string contains a common "
                "English word, verify it can't collide with ordinary speech",
            )


def _alternative(wrong: str, canonical: str) -> str:
    """One `|`-branch of the combined pattern.

    Plain `re.escape(wrong)` for the common case. When `wrong` is embedded in
    its own `canonical`, wrap it in negative lookaround for the surrounding text
    so a match that already reads as the canonical form is never re-fired on.
    That is what makes `apply(apply(x)) == apply(x)` hold — a fixed-point retry
    loop would NOT work, since re-scanning the freshly-inserted text would just
    re-fire the same rule again, unbounded.
    """
    embedding = _embedded_in_own_canonical(wrong, canonical)
    escaped = re.escape(wrong)
    if embedding is None:
        return escaped
    prefix, suffix = embedding
    lookbehind = f"(?<!{re.escape(prefix)})" if prefix else ""
    lookahead = f"(?!{re.escape(suffix)})" if suffix else ""
    return f"{lookbehind}{escaped}{lookahead}"


class RuleSet:
    """All `wrong -> canonical` rows compiled into ONE alternation pattern.

    Deliberately not one `re.sub` call per row: chaining separate `sub` calls
    lets a later rule re-match text a previous rule just inserted. A single
    combined pattern scans the original text once, left to right, so an inserted
    replacement is never re-scanned. Longest-wrong-first ordering makes a longer
    phrase win over a shorter one starting at the same position. Per-branch
    negative lookaround (`_alternative`) additionally stops a rule re-firing on
    INPUT that already contains its own canonical text.
    """

    def __init__(self, rows: list[tuple[str, str]]) -> None:
        _warn_hazards(rows)
        ordered = sorted(rows, key=lambda row: len(row[0]), reverse=True)
        alternation = "|".join(_alternative(wrong, canonical) for wrong, canonical in ordered)
        self.pattern = re.compile(rf"\b(?:{alternation})\b", re.IGNORECASE)
        self.lookup = {wrong.lower(): canonical for wrong, canonical in rows}

    def canonicals(self) -> frozenset[str]:
        return frozenset(self.lookup.values())

    def apply_to(self, text: str, counts: dict[str, int]) -> str:
        def _replace(match: re.Match[str]) -> str:
            canonical = self.lookup[match.group(0).lower()]
            counts[canonical] = counts.get(canonical, 0) + 1
            return canonical

        return self.pattern.sub(_replace, text)


def parse_rows(text: str) -> list[tuple[str, str]]:
    """Table rows -> `(wrong, canonical)` pairs, skipping headers/separators."""
    return tables.parse_rows(text, header_labels=("wrong", "canonical"))


# A `Wrong` cell that opens or closes on a non-word character (`(Gulwing)`,
# `-ish`, `C++`). `RuleSet` wraps the whole alternation in `\b(?:...)\b`, and a
# boundary needs a word character on one side — so such a branch can never match
# ANY text. Rejecting it costs no real correction (the rule is already dead), it
# only makes the deadness audible instead of silent.
_UNANCHORABLE_WRONG = re.compile(r"^\W|\W$")


def validate_rows(rows: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Load-time gate: drop hand-edit slips before they compile into a rule.

    Never raises — a table where every row is invalid degrades to zero rules,
    same as a missing file. Five defects, checked in order (a wrong canonical is
    worse than a missing one: reject, don't guess):

    1. Empty/whitespace `Wrong` (`|   | Gullwing |`) is the worst row in the
       table: it compiles to a ZERO-WIDTH alternation branch, so `\\b(?:...|)\\b`
       matches at every word boundary and sprays the canonical through the whole
       transcript.
    2. Empty/whitespace `Canonical` (`| Gulwing |  |`) would load a rule that
       DELETES the wrong text and logs the hit under an empty rule name.
    3. A `Wrong` starting/ending with a non-word character can never satisfy the
       outer `\\b` anchors, so it loads a rule that silently never fires. A
       no-op rule the file's owner believes is working is a lie.
    4. Duplicate `Wrong` mapping to two different canonicals — loading both
       would let whichever row happens to sort last silently win. Resolved
       first-wins, with the collision warned.
    5. Cross-row idempotency hazard: row A's `Canonical` contains row B's
       `Wrong` as a substring, so a second `apply()` pass re-fires B inside the
       text A just wrote and `apply(apply(x)) != apply(x)`. Rejected at LOAD
       time rather than patched with more regex. A cycle (`Fox -> Wolf` +
       `Wolf -> Fox`) rejects BOTH rows — neither side is safe to keep.
    """
    valid: list[tuple[str, str]] = []
    seen: dict[str, str] = {}
    for wrong, canonical in rows:
        if not wrong.strip():
            _log.warning(
                "corrections row rejected: canonical=%r has an empty/whitespace "
                "wrong — an empty alternation branch matches at every word "
                "boundary and would inject the canonical throughout the text",
                canonical,
            )
            continue
        if _UNANCHORABLE_WRONG.search(wrong):
            _log.warning(
                "corrections row rejected: wrong=%r -> canonical=%r starts or "
                "ends with a non-word character, so the \\b anchors around the "
                "pattern can never match — this rule could only ever be a "
                "silent no-op; drop the leading/trailing punctuation to fix it",
                wrong,
                canonical,
            )
            continue
        if not canonical.strip():
            _log.warning(
                "corrections row rejected: wrong=%r has an empty/whitespace "
                "canonical — refusing to load a rule that deletes text",
                wrong,
            )
            continue
        key = wrong.lower()
        if key in seen:
            _log.warning(
                "corrections row rejected: duplicate wrong=%r maps to both "
                "canonical=%r (kept, first occurrence) and canonical=%r "
                "(dropped) — first-wins",
                wrong,
                seen[key],
                canonical,
            )
            continue
        seen[key] = canonical
        valid.append((wrong, canonical))

    hazardous_wrongs: set[str] = set()
    for wrong, canonical in valid:
        for other_wrong, other_canonical in valid:
            if other_wrong.lower() == wrong.lower():
                continue  # self — handled by `_embedded_in_own_canonical`
            if other_canonical.lower() == canonical.lower():
                # Multiple rows sharing ONE canonical are NOT a hazard even when
                # one wrong-string is embedded in that shared canonical:
                # `other_wrong`'s own self-guard already protects exactly this
                # text, since its own canonical IS this text.
                continue
            if other_wrong.lower() in canonical.lower():
                hazardous_wrongs.add(wrong.lower())
                _log.warning(
                    "corrections row rejected: wrong=%r -> canonical=%r "
                    "contains another row's wrong-string %r (which maps to "
                    "canonical=%r) — a second apply() pass would chain/cycle "
                    "through these rows, rejecting to keep apply() idempotent",
                    wrong,
                    canonical,
                    other_wrong,
                    other_canonical,
                )
    return [
        (wrong, canonical) for wrong, canonical in valid if wrong.lower() not in hazardous_wrongs
    ]


# Rules files a `warn_once=True` caller has already warned about this process.
_warned_load_failures: set[str] = set()


def _warn_load_failure_once(path: Path, reason: str) -> None:
    key = str(path)
    if key in _warned_load_failures:
        return
    _warned_load_failures.add(key)
    _log.warning(
        "corrections file %r failed to load (%s) — skipping correction pass "
        "(further failures for this file this process will not be logged again)",
        key,
        reason,
    )


def _resolve(path: Path | str | None) -> Path | None:
    if path is not None:
        return Path(path)
    return SETTINGS.corrections_path


def read_rules_file(path: Path | str | None = None, *, warn_once: bool = False) -> str | None:
    """Read the rules file, or `None` on any read failure.

    `None` is also the answer when no rules file is configured at all, and that
    case is silent — nothing failed, there is simply nothing to apply.
    """
    resolved = _resolve(path)
    if resolved is None:
        return None
    try:
        return resolved.read_text(encoding="utf-8")
    except (FileNotFoundError, OSError, UnicodeDecodeError) as exc:
        # `UnicodeDecodeError` is a `ValueError`, NOT an `OSError` — a stray
        # non-UTF-8 byte in a hand-edited file would otherwise escape this catch
        # entirely and propagate out of `apply()`, after whisper already ran.
        if warn_once:
            _warn_load_failure_once(resolved, str(exc))
        else:
            _log.warning("corrections file unreadable (%s) — skipping correction pass", exc)
        return None


def load_rules(path: Path | str | None = None, *, warn_once: bool = False) -> RuleSet | None:
    """Read + parse + validate into a compiled `RuleSet`, or `None` when the
    file is missing/malformed/empty (the degrade signal)."""
    text = read_rules_file(path, warn_once=warn_once)
    if text is None:
        return None
    rows = validate_rows(parse_rows(text))
    if not rows:
        if warn_once:
            _warn_load_failure_once(_resolve(path) or Path(), "zero valid rows after validation")
        else:
            _log.warning("corrections file yielded zero rules — skipping correction pass")
        return None
    return RuleSet(rows)


def canonical_terms(path: Path | str | None = None) -> frozenset[str]:
    """Every canonical term in the rules file.

    `transcribe` subtracts these from whisper's `--prompt`: a term this module
    already fixes after the fact does not need to spend prompt budget too.
    Degrades to an empty frozenset on any unreadable/malformed file.
    """
    rules = load_rules(path)
    if rules is None:
        return frozenset()
    return rules.canonicals()


def apply(
    segments: list[Segment], path: Path | str | None = None
) -> tuple[list[Segment], dict[str, int]]:
    """Term corrections + repetition collapse, in that order.

    Returns the fixed segments plus per-rule hit counts
    (`{canonical_term: hits}`, plus `"repetition_collapse"` when a run
    collapsed), so a caller can log what actually fired instead of silently
    no-opping. An unreadable or malformed rules file returns `segments`
    completely unchanged and an empty counts dict.
    """
    rules = load_rules(path)
    if rules is None:
        return list(segments), {}

    counts: dict[str, int] = {}
    fixed: list[Segment] = []
    for segment in segments:
        text = rules.apply_to(segment.text, counts)
        fixed.append(segment if text == segment.text else replace(segment, text=text))

    collapsed, repeat_hits = repetition.collapse_repetitions(fixed)
    if repeat_hits:
        counts[repetition.RULE_NAME] = repeat_hits
    return collapsed, counts


def apply_text(text: str, path: Path | str | None = None) -> str:
    """String-in/string-out correction pass for callers that don't need counts.

    Returns `text` unchanged on any load failure, warned at most once per file
    per process.
    """
    rules = load_rules(path, warn_once=True)
    if rules is None:
        return text
    return rules.apply_to(text, {})
