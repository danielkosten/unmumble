"""The deterministic post-transcription correction pass.

Every fixture table here is invented. The behaviour it pins is not: each named
defect below was found in a real hand-edited table, usually after it had already
corrupted a transcript.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from unmumble import corrections, transcribe
from unmumble.settings import SETTINGS
from unmumble.types import Segment

_NOTE_BODY = """---
type: transcript-corrections
---

# Transcript corrections

## People

| Wrong | Canonical |
|---|---|
| Nadya | Nadja Bergström |
| Nadia B | Nadja Bergström |
| Nod ya | Nadja Bergström |
| Early mist | Nadja Bergström |
| Harbor | Blue Harbor |
| harbour | Blue Harbor |

## Products and tools

| Wrong | Canonical |
|---|---|
| Gulwing | Gullwing |
| Gullwind | Gullwing |
| quarry deck | QuarryDeck |
| airfield | Air |
| air field | Air |
| AMSTR | Amsterdam |

## Internal

| Wrong | Canonical |
|---|---|
| Postgress | Postgres |

> Disambiguation: not a table row, must be ignored.
"""


def _segment(text: str, *, speaker: str = "Them", start: str = "00:00:00.000") -> Segment:
    return Segment(start=start, end=start, speaker=speaker, text=text, source="system")


def _write_note(tmp_path: Path, body: str = _NOTE_BODY) -> Path:
    path = tmp_path / "corrections.md"
    path.write_text(body, encoding="utf-8")
    SETTINGS.corrections_path = path
    return path


# --- 1. term corrections -----------------------------------------------------


def test_known_misspellings_are_corrected(tmp_path: Path) -> None:
    _write_note(tmp_path)
    segments = [
        _segment("We ship Gulwing next week."),
        _segment("Use quarry deck for the numbers."),
        _segment("Nadya sent the deck."),
        _segment("Nadia B confirmed."),
        _segment("Nod ya replied."),
        _segment("Early mist is on it."),
    ]

    fixed, counts = corrections.apply(segments)

    assert fixed[0].text == "We ship Gullwing next week."
    assert fixed[1].text == "Use QuarryDeck for the numbers."
    assert all("Nadja Bergström" in fixed[i].text for i in (2, 3, 4, 5))
    assert counts["Gullwing"] == 1
    assert counts["QuarryDeck"] == 1
    assert counts["Nadja Bergström"] == 4


# --- 2. distinct names never merge -------------------------------------------


def test_a_bare_handle_is_never_corrupted_into_a_different_name(tmp_path: Path) -> None:
    _write_note(tmp_path)
    segments = [
        _segment("blueharbor posted a reel."),
        _segment("harbour is her old handle."),
    ]

    fixed, counts = corrections.apply(segments)

    # The bare handle has no wrong-term row, so it is left alone — and MUST NOT
    # be corrupted by an over-eager substring match.
    assert fixed[0].text == "blueharbor posted a reel."
    assert fixed[1].text == "Blue Harbor is her old handle."
    assert "Nadja Bergström" not in counts
    assert counts["Blue Harbor"] == 1


# --- 3. repetition collapse ---------------------------------------------------


def test_long_repetition_run_collapses_to_one(tmp_path: Path) -> None:
    _write_note(tmp_path)
    segments = [_segment("So basically what happened was this.") for _ in range(11)]

    fixed, counts = corrections.apply(segments)

    assert len(fixed) == 1
    assert fixed[0].text == "So basically what happened was this."
    assert counts["repetition_collapse"] == 10


def test_short_filler_repeat_does_not_collapse(tmp_path: Path) -> None:
    _write_note(tmp_path)
    segments = [_segment("Yeah."), _segment("Yeah.")]

    fixed, counts = corrections.apply(segments)

    assert len(fixed) == 2
    assert "repetition_collapse" not in counts


# --- 4. word-boundary matching -------------------------------------------------


def test_short_rules_do_not_corrupt_similar_words(tmp_path: Path) -> None:
    _write_note(tmp_path)
    segments = [
        _segment("We booked it through Airbnb."),
        _segment("The airport transfer was late."),
        _segment("That seems fair to me."),
        _segment("Upload it to airfield please."),
    ]

    fixed, counts = corrections.apply(segments)

    assert fixed[0].text == "We booked it through Airbnb."
    assert fixed[1].text == "The airport transfer was late."
    assert fixed[2].text == "That seems fair to me."
    assert fixed[3].text == "Upload it to Air please."
    assert counts["Air"] == 1


# --- 5. degrade-never-raise ---------------------------------------------------


def test_missing_file_returns_segments_unchanged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    SETTINGS.corrections_path = tmp_path / "nothing-here.md"
    segments = [_segment("Gulwing next week.")]

    with caplog.at_level("WARNING"):
        fixed, counts = corrections.apply(segments)

    assert fixed == segments
    assert counts == {}
    assert len(caplog.records) == 1


def test_no_configured_file_is_silent(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Nothing failed — there is simply nothing to apply."""
    SETTINGS.corrections_path = None
    segments = [_segment("Gulwing next week.")]

    with caplog.at_level("WARNING"):
        fixed, counts = corrections.apply(segments)

    assert fixed == segments
    assert counts == {}
    assert caplog.records == []


def test_malformed_file_returns_segments_unchanged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_note(tmp_path, body="# Transcript corrections\n\nNo tables here.\n")
    segments = [_segment("Gulwing next week.")]

    with caplog.at_level("WARNING"):
        fixed, counts = corrections.apply(segments)

    assert fixed == segments
    assert counts == {}
    assert len(caplog.records) == 1


def test_malformed_file_never_raises(tmp_path: Path) -> None:
    _write_note(tmp_path, body="not markdown at all {{{")
    corrections.apply([_segment("hello")])  # must not raise


# --- 6. hit counts match actual substitutions --------------------------------


def test_hit_counts_match_actual_substitutions(tmp_path: Path) -> None:
    _write_note(tmp_path)
    segments = [
        _segment("Gulwing then Gulwing again."),
        _segment("Gullwind also came up."),
    ]

    _, counts = corrections.apply(segments)

    assert counts["Gullwing"] == 3  # 2x Gulwing + 1x Gullwind, same canonical


# --- 7. canonical_terms() ----------------------------------------------------


def test_canonical_terms_returns_every_canonical(tmp_path: Path) -> None:
    _write_note(tmp_path)

    terms = corrections.canonical_terms()

    assert terms == frozenset(
        {
            "Nadja Bergström",
            "Blue Harbor",
            "Gullwing",
            "QuarryDeck",
            "Air",
            "Amsterdam",
            "Postgres",
        }
    )


def test_canonical_terms_empty_on_missing_file(tmp_path: Path) -> None:
    SETTINGS.corrections_path = tmp_path / "nothing-here.md"

    assert corrections.canonical_terms() == frozenset()


# --- idempotency --------------------------------------------------------------
#
# `Harbor -> Blue Harbor`: the wrong string is a substring of its own canonical,
# so a naive single-pass alternation re-fires on text that already reads as the
# canonical form. Must never compound, on ANY input, applied ANY number of times.

_IDEMPOTENCY_CORPUS = [
    "We reviewed Blue Harbor",
    "blueharbor posted a reel",
    "harbour is great",
    "harbor",
    "Harbor",
    "We ship Gullwing next week",  # already-canonical text for every other row
    "Use QuarryDeck for the numbers",
    "Nadja Bergström sent the deck",
    "Postgres handled it",
    "",  # empty string
]


def test_apply_is_idempotent_for_a_corpus_including_already_canonical_text(
    tmp_path: Path,
) -> None:
    """`apply(apply(x)) == apply(x)` for every string in the corpus. Segment
    identity (not just text) must also settle: a second pass must find nothing
    left to fix."""
    _write_note(tmp_path)
    segments = [_segment(text) for text in _IDEMPOTENCY_CORPUS]

    once, _ = corrections.apply(segments)
    twice, second_counts = corrections.apply(once)

    assert [s.text for s in twice] == [s.text for s in once]
    assert "Blue Harbor" not in second_counts  # nothing left for the Harbor rule to fix


def test_repeated_apply_never_compounds_a_self_substring_rule(tmp_path: Path) -> None:
    """Three re-applications must not grow `Blue Blue Blue Harbor`."""
    _write_note(tmp_path)
    segments = [_segment("We reviewed Blue Harbor")]

    for _ in range(3):
        segments, _ = corrections.apply(segments)

    assert segments[0].text == "We reviewed Blue Harbor"


def test_bare_and_variant_forms_correct_but_the_embedded_form_is_untouched(
    tmp_path: Path,
) -> None:
    _write_note(tmp_path)
    segments = [
        _segment("We reviewed Blue Harbor"),
        _segment("harbour is great"),
        _segment("harbor"),
    ]

    fixed, counts = corrections.apply(segments)

    assert fixed[0].text == "We reviewed Blue Harbor"  # already-canonical, untouched
    assert fixed[1].text == "Blue Harbor is great"
    assert fixed[2].text == "Blue Harbor"
    assert counts["Blue Harbor"] == 2  # only the 2 real corrections, not 3


# --- idempotency over a full-size table ---------------------------------------
#
# The fixture above is deliberately small. This one mirrors the shape of a real
# 31-row table — every hazard class included — so the idempotency contract is
# pinned against something the size of what people actually maintain.

_FULL_TABLE = """---
type: transcript-corrections
---

## People

| Wrong | Canonical |
|---|---|
| Nadya | Nadja Bergström |
| Nadia B | Nadja Bergström |
| Nod ya | Nadja Bergström |
| Nadja Bergstrom | Nadja Bergström |
| Early mist | Nadja Bergström |
| Or lease | Nadja Bergström |
| harbour | Blue Harbor |
| in Harbour | Blue Harbor |
| Harbor | Blue Harbor |
| Blueharbur | Blue Harbor |
| Sanne de Fries | Sanne de Vries |
| Sanna the Frees | Sanne de Vries |
| Kowalksi | Piotr Kowalski |
| Peter Kowalski | Piotr Kowalski |
| Toby Lindquist | Tobias Lindqvist |
| your path forward | Your Passport |
| your Passcode | Your Passport |

## Products and tools

| Wrong | Canonical |
|---|---|
| Gulwing | Gullwing |
| Gullwind | Gullwing |
| quarry deck | QuarryDeck |
| Quarry Dec | QuarryDeck |
| Post Grey | PostgreSQL |
| Hallyard | Halyard |

## Internal

| Wrong | Canonical |
|---|---|
| Postgress | Postgres |
"""

# Already-correct text: `apply()` must leave every one of these BYTE-IDENTICAL.
# Callers re-run correction passes; any of these growing or mutating on a second
# application is a live corruption, not a theoretical one.
_MUST_NOT_CHANGE = [
    "We reviewed Blue Harbor yesterday",
    "Nadja Bergström sent the deck",
    "Your Passport arrived today",
    "Sanne de Vries posted a reel",
    "Piotr Kowalski confirmed",
    "Tobias Lindqvist replied",
    "Postgres handled it",
    "We ship Gullwing next week",
    "Use QuarryDeck for the numbers",
    "Halyard is on it",
    "PostgreSQL agreed",
    "blueharbor posted a reel",
    "",
]

# Text that DOES get corrected — the fixed form must then be a fixed point.
_MUST_CHANGE_THEN_SETTLE = [
    "Early mist is on it",
    "buy Or lease the rights",
    "harbor posted",
    "harbour is her old handle",
    "in Harbour communities",
    "your path forward is ready",
    "Kowalksi confirmed",
    "Gullwind replied",
]


def test_full_table_is_idempotent_and_leaves_correct_text_alone(tmp_path: Path) -> None:
    """`apply(apply(x)) == apply(x)` over the full table, and already-canonical
    text survives the FIRST pass unchanged."""
    _write_note(tmp_path, body=_FULL_TABLE)
    corpus = _MUST_NOT_CHANGE + _MUST_CHANGE_THEN_SETTLE
    segments = [_segment(text) for text in corpus]

    once, _ = corrections.apply(segments)
    twice, second_counts = corrections.apply(once)

    assert [s.text for s in twice] == [s.text for s in once], "apply() is not idempotent"
    assert second_counts == {}, f"second pass still fired rules: {second_counts}"

    for original, fixed in zip(_MUST_NOT_CHANGE, once[: len(_MUST_NOT_CHANGE)], strict=True):
        assert fixed.text == original, f"already-correct text was rewritten: {original!r}"


def test_full_table_never_compounds_over_many_passes(tmp_path: Path) -> None:
    """Five passes is deliberate headroom over the two a typical pipeline runs.
    The self-substring rows must never grow their canonical."""
    _write_note(tmp_path, body=_FULL_TABLE)
    segments = [_segment(text) for text in _MUST_CHANGE_THEN_SETTLE]

    once, _ = corrections.apply(segments)
    settled = once
    for _ in range(5):
        settled, counts = corrections.apply(settled)
        assert counts == {}, f"a re-application fired rules: {counts}"

    assert [s.text for s in settled] == [s.text for s in once]
    assert "Blue Blue" not in " ".join(s.text for s in settled)


# --- a common English word must never become a rule ---------------------------


def test_a_common_word_not_in_the_table_is_never_corrected(tmp_path: Path) -> None:
    """Rows whose wrong-string is an ordinary English word get removed from real
    tables once they eat a sentence. This fixture has no such row, so ordinary
    speech has to come through untouched."""
    _write_note(tmp_path)
    segments = [
        _segment("He told me orally, not in writing"),
        _segment("Verbally and orally agreed"),
    ]

    fixed, counts = corrections.apply(segments)

    assert fixed[0].text == "He told me orally, not in writing"
    assert fixed[1].text == "Verbally and orally agreed"
    assert "Nadja Bergström" not in counts


def test_a_short_real_code_is_never_corrected_but_its_mishearing_still_is(
    tmp_path: Path,
) -> None:
    """A bare three-letter code is a coin flip against real speech and stays out
    of the table; the unambiguous mishearing of it stays in and still fires."""
    _write_note(tmp_path)
    segments = [
        _segment("AMS is the airport code"),
        _segment("We fly AMSTR next week"),
    ]

    fixed, counts = corrections.apply(segments)

    assert fixed[0].text == "AMS is the airport code"
    assert fixed[1].text == "We fly Amsterdam next week"
    assert counts["Amsterdam"] == 1


# --- load-time hazard warnings -------------------------------------------------

_HAZARD_NOTE = """---
type: transcript-corrections
---

## Hazards

| Wrong | Canonical |
|---|---|
| Orally | Nadja Bergström |
| Or lease | Nadja Bergström |
| in Harbour | Blue Harbor |
| Harbor | Blue Harbor |
| ARR | Amsterdam |
"""


def test_load_time_validation_names_every_known_hazard_row(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Each of the five hazard classes must produce a warning naming the row:
    a common English word (three ways), a wrong-string embedded in its own
    canonical, and a wrong-string short enough to collide with a real code."""
    _write_note(tmp_path, body=_HAZARD_NOTE)

    with caplog.at_level("WARNING"):
        corrections.canonical_terms()

    warnings = "\n".join(r.message for r in caplog.records)
    for wrong in ("Orally", "Or lease", "in Harbour", "Harbor", "ARR"):
        assert repr(wrong) in warnings, f"no hazard warning named {wrong!r}"


def test_hazard_warnings_are_logged_once_per_process_not_once_per_apply(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Rules are re-read on every `apply()`. Unguarded, that republished the
    same hazard warnings on every single run, forever, for a table that had not
    changed since it was audited. Second and later loads must add nothing."""
    _write_note(tmp_path, body=_HAZARD_NOTE)
    segments = [_segment("Or lease and in Harbour came up")]

    with caplog.at_level("WARNING"):
        corrections.apply(segments)
        first = len(caplog.records)
        corrections.apply(segments)
        corrections.canonical_terms()

    assert first > 0, "hazards must still be named at least once"
    assert len(caplog.records) == first, "hazard warnings repeated on re-load"


# --- defect 1: empty/whitespace canonical is rejected, never loaded -----------

_EMPTY_CANONICAL_NOTE = """---
type: transcript-corrections
---

## Test

| Wrong | Canonical |
|---|---|
| Gulwing |  |
"""


def test_empty_canonical_row_is_rejected_and_text_left_unchanged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """`| Gulwing |  |` is the most realistic hand-edit slip: add a row, forget
    the canonical. Loading it would map `Gulwing` to `""`, deleting the word
    from the transcript and logging the hit under an empty rule name."""
    _write_note(tmp_path, body=_EMPTY_CANONICAL_NOTE)
    segments = [_segment("we connected Gulwing to the pipeline")]

    with caplog.at_level("WARNING"):
        fixed, counts = corrections.apply(segments)

    assert fixed[0].text == "we connected Gulwing to the pipeline"
    assert "" not in counts
    assert "'Gulwing'" in "\n".join(r.message for r in caplog.records)


# --- defect 2: empty wrong would match at every word boundary ----------------

_EMPTY_WRONG_NOTE = """---
type: transcript-corrections
---

## Test

| Wrong | Canonical |
|---|---|
|   | Gullwing |
"""


def test_empty_wrong_row_is_rejected_before_it_can_spray_the_canonical(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The worst row in any table: an empty alternation branch matches at every
    word boundary, so the canonical is injected between every pair of words."""
    _write_note(tmp_path, body=_EMPTY_WRONG_NOTE)
    segments = [_segment("a perfectly ordinary sentence")]

    with caplog.at_level("WARNING"):
        fixed, counts = corrections.apply(segments)

    assert fixed[0].text == "a perfectly ordinary sentence"
    assert counts == {}
    assert "'Gullwing'" in "\n".join(r.message for r in caplog.records)


# --- defect 3: a wrong-string the \\b anchors can never match ------------------

_UNANCHORABLE_NOTE = """---
type: transcript-corrections
---

## Test

| Wrong | Canonical |
|---|---|
| (Gulwing) | Gullwing |
"""


def test_unanchorable_wrong_is_rejected_rather_than_loaded_as_a_silent_noop(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The rule could only ever be a no-op, and a no-op rule the table's owner
    believes is working is a lie. Rejecting it over-rejects nothing."""
    _write_note(tmp_path, body=_UNANCHORABLE_NOTE)

    with caplog.at_level("WARNING"):
        assert corrections.canonical_terms() == frozenset()

    assert "'(Gulwing)'" in "\n".join(r.message for r in caplog.records)


# --- defect 4: duplicate `Wrong`, different `Canonical` -> first-wins ---------

_DUPLICATE_WRONG_NOTE = """---
type: transcript-corrections
---

## Test

| Wrong | Canonical |
|---|---|
| Gulwing | Gullwing |
| Gulwing | Halyard |
"""


def test_duplicate_wrong_string_resolves_first_wins_and_warns_both_canonicals(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_note(tmp_path, body=_DUPLICATE_WRONG_NOTE)
    segments = [_segment("we use Gulwing daily")]

    with caplog.at_level("WARNING"):
        fixed, counts = corrections.apply(segments)

    assert fixed[0].text == "we use Gullwing daily"  # first row in the file wins
    assert counts == {"Gullwing": 1}
    warnings = "\n".join(r.message for r in caplog.records)
    assert "'Gullwing'" in warnings
    assert "'Halyard'" in warnings


# --- defect 5: cross-row idempotency hazards, chain + cycle -------------------

_CHAIN_NOTE = """---
type: transcript-corrections
---

## Test

| Wrong | Canonical |
|---|---|
| A1 | B1 |
| B1 | C1 |
"""


def test_cross_row_chain_is_rejected_and_warned_at_load(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """`A1 -> B1` + `B1 -> C1`: row 1's canonical IS row 2's wrong-string, so a
    second `apply()` pass would chain `A1 -> B1 -> C1`. Row 1 is rejected at
    load; row 2 has no such collision and stays."""
    _write_note(tmp_path, body=_CHAIN_NOTE)
    segments = [_segment("value A1 here"), _segment("value B1 here")]

    with caplog.at_level("WARNING"):
        fixed, _counts = corrections.apply(segments)

    assert fixed[0].text == "value A1 here"  # A1 -> B1 rejected, left alone
    assert fixed[1].text == "value C1 here"  # B1 -> C1 still fires
    warnings = "\n".join(r.message for r in caplog.records)
    assert "'A1'" in warnings
    assert "'B1'" in warnings


_CYCLE_NOTE = """---
type: transcript-corrections
---

## Test

| Wrong | Canonical |
|---|---|
| Fox | Wolf |
| Wolf | Fox |
"""


def test_cross_row_cycle_is_rejected_both_sides_and_never_hangs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A genuine cycle. Neither side is safe to keep, so both are rejected —
    validation completes (no infinite loop) and text with both words is left
    untouched."""
    _write_note(tmp_path, body=_CYCLE_NOTE)
    segments = [_segment("a Fox and a Wolf")]

    with caplog.at_level("WARNING"):
        fixed, counts = corrections.apply(segments)

    assert fixed[0].text == "a Fox and a Wolf"
    assert counts == {}


_MARKER_REPORT_NOTE = """---
type: transcript-corrections
---

## Test

| Wrong | Canonical |
|---|---|
| Marker | Blue Harbor Report |
| Report | Annual Report |
"""


def test_cross_row_hazard_stays_idempotent(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The construction an adversarial review used to prove the self-only guard
    misses cross-row cases: before this fix a SECOND `apply()` pass re-fired the
    `Report` rule inside the text the `Marker` rule had just written, so
    `apply(apply(x)) != apply(x)`. Rejecting `Marker` at load removes the hazard
    entirely rather than layering on more regex."""
    _write_note(tmp_path, body=_MARKER_REPORT_NOTE)
    segments = [_segment("marker posted a reel")]

    with caplog.at_level("WARNING"):
        once, _ = corrections.apply(segments)
    twice, second_counts = corrections.apply(once)

    assert once[0].text == "marker posted a reel"  # Marker rule rejected
    assert twice[0].text == once[0].text
    assert "Annual Report" not in second_counts
    assert "'Marker'" in "\n".join(r.message for r in caplog.records)


def test_shared_canonical_across_multiple_wrongs_is_not_a_false_cross_row_hazard(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """`harbour` and `Harbor` both map to `Blue Harbor`; `Harbor` is embedded in
    that SHARED canonical, but this is NOT a cross-row hazard — `Harbor`'s own
    self-guard already protects exactly this text, whichever row produced it.
    An earlier version of this validation incorrectly rejected `harbour`."""
    _write_note(tmp_path)

    with caplog.at_level("WARNING"):
        terms = corrections.canonical_terms()

    assert "Blue Harbor" in terms
    assert "row rejected" not in "\n".join(r.message for r in caplog.records)


# --- every row invalid degrades to zero rules, never raises -------------------

_ALL_INVALID_NOTE = """---
type: transcript-corrections
---

## Test

| Wrong | Canonical |
|---|---|
| Gulwing |  |
| Postgress |   |
"""


def test_every_row_invalid_degrades_to_zero_rules(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_note(tmp_path, body=_ALL_INVALID_NOTE)
    segments = [_segment("Gulwing and Postgress both mentioned")]

    with caplog.at_level("WARNING"):
        fixed, counts = corrections.apply(segments)

    assert fixed == segments
    assert counts == {}


# --- a non-UTF-8 byte degrades, never raises ----------------------------------


def test_non_utf8_bytes_degrade_gracefully(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A stray non-UTF-8 byte raises `UnicodeDecodeError` — a `ValueError`, NOT
    an `OSError` — from `read_text`. That used to escape the read guard entirely
    and blow up `apply()`, which runs AFTER whisper already did the expensive
    part. Real bytes, not a str, is the point of this test."""
    path = tmp_path / "corrections.md"
    path.write_bytes(b"| Wrong | Canonical |\n|---|---|\n| bad | \xff\xfe byte |\n")
    SETTINGS.corrections_path = path
    segments = [_segment("bad text")]

    with caplog.at_level("WARNING"):
        fixed, counts = corrections.apply(segments)  # must not raise

    assert fixed == segments
    assert counts == {}
    assert len(caplog.records) == 1


# --- repetition collapse respects a maximum gap -------------------------------


def _timed_segment(text: str, start: str, end: str, *, speaker: str = "Them") -> Segment:
    return Segment(start=start, end=end, speaker=speaker, text=text, source="system")


def test_repetition_separated_by_a_long_gap_does_not_collapse(tmp_path: Path) -> None:
    """Identical segments 600 s apart are a genuine repeated utterance minutes
    later, not a decode loop — neither may collapse."""
    _write_note(tmp_path)
    segments = [
        _timed_segment("So basically what happened was this.", "00:00:00.000", "00:00:01.000"),
        _timed_segment("So basically what happened was this.", "00:10:01.000", "00:10:02.000"),
    ]

    fixed, counts = corrections.apply(segments)

    assert len(fixed) == 2
    assert "repetition_collapse" not in counts


def test_repetition_within_the_gap_threshold_still_collapses(tmp_path: Path) -> None:
    """The shape of the real measured run: back-to-back, well inside the gap
    threshold — must still collapse."""
    _write_note(tmp_path)
    segments = [
        _timed_segment("So basically what happened was this.", "00:17:24.720", "00:17:25.680"),
        _timed_segment("So basically what happened was this.", "00:17:25.680", "00:17:26.640"),
        _timed_segment("So basically what happened was this.", "00:17:26.640", "00:17:27.360"),
    ]

    fixed, counts = corrections.apply(segments)

    assert len(fixed) == 1
    assert counts["repetition_collapse"] == 2


# --- why the solo-narration gate must be measured BEFORE this pass ------------


def test_repetition_collapse_can_flip_mic_share_across_the_solo_boundary(
    tmp_path: Path,
) -> None:
    """Collapse shrinks segment counts non-uniformly per speaker, so it can move
    a real recording's microphone-share ratio across the solo-narration cutoff.

    Here: 19 distinct lines from the microphone plus a 90-segment decode-loop
    repeat from the other side — a genuine two-way conversation at 17% mic share
    BEFORE collapse becomes exactly 95% (the boundary) AFTER it, purely because
    collapse deletes 89 of the other speaker's segments.

    `corrections.apply()` is correct to produce that shift; collapsing IS its
    job. The consequence is that a caller must run the solo-narration gate on
    the PRE-correction segments, which is what `quality_gates.solo_narration_reason`
    documents. This test is the evidence for that ordering rule.
    """
    _write_note(tmp_path)
    mic_segments = [
        Segment(start=str(i), end=str(i), speaker="Me", text=f"line {i}", source="microphone")
        for i in range(19)
    ]
    system_repeat = [
        Segment(start=str(i), end=str(i), speaker="Them", text="uh huh", source="system")
        for i in range(90)
    ]
    segments = mic_segments + system_repeat

    share_before = transcribe.microphone_share(segments)
    fixed, counts = corrections.apply(segments)
    share_after = transcribe.microphone_share(fixed)

    assert share_before < SETTINGS.solo_narration_mic_share
    assert share_after >= SETTINGS.solo_narration_mic_share
    assert counts["repetition_collapse"] == 89


# --- the string-level entry point ---------------------------------------------


def test_apply_text_corrects_and_warns_only_once_per_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A long-lived caller invokes this per message, so a per-call warning would
    spam the log for the life of the process."""
    _write_note(tmp_path)
    assert corrections.apply_text("we ship Gulwing") == "we ship Gullwing"

    SETTINGS.corrections_path = tmp_path / "gone.md"
    caplog.clear()
    with caplog.at_level("WARNING"):
        for _ in range(5):
            assert corrections.apply_text("we ship Gulwing") == "we ship Gulwing"

    assert len(caplog.records) == 1
