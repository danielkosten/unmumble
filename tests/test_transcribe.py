"""The whisper-cli command line, and the vocabulary prompt that feeds it.

Nothing here runs whisper: the subprocess boundary is faked and the argv is
inspected, because the argv is the interesting part.
"""

from __future__ import annotations

import pytest

from unmumble import corrections, transcribe
from unmumble.settings import SETTINGS


def test_vocabulary_prompt_excludes_every_corrections_owned_term(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        transcribe, "_glossary_terms", lambda: ["Gullwing", "Halyard", "PNR", "QuarryDeck"]
    )
    monkeypatch.setattr(corrections, "canonical_terms", lambda: frozenset({"Gullwing", "Halyard"}))

    prompt = transcribe._vocabulary_prompt()

    assert prompt is not None
    kept = prompt.split(", ")
    assert "Gullwing" not in kept
    assert "Halyard" not in kept


def test_vocabulary_prompt_keeps_terms_corrections_does_not_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        transcribe, "_glossary_terms", lambda: ["Gullwing", "Halyard", "PNR", "QuarryDeck"]
    )
    monkeypatch.setattr(corrections, "canonical_terms", lambda: frozenset({"Gullwing", "Halyard"}))

    prompt = transcribe._vocabulary_prompt()

    assert prompt is not None
    kept = prompt.split(", ")
    assert "PNR" in kept
    assert "QuarryDeck" in kept


def test_vocabulary_prompt_none_when_corrections_owns_every_glossary_term(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing left to nudge whisper on -> no `--prompt` flag at all."""
    monkeypatch.setattr(transcribe, "_glossary_terms", lambda: ["Gullwing", "Halyard"])
    monkeypatch.setattr(corrections, "canonical_terms", lambda: frozenset({"Gullwing", "Halyard"}))

    assert transcribe._vocabulary_prompt() is None


def test_vocabulary_prompt_ignores_corrections_failure_transparently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`canonical_terms()` degrades to an empty frozenset on any rules-file
    failure — the prompt must simply keep every glossary term in that case, not
    fail and not drop anything extra."""
    monkeypatch.setattr(transcribe, "_glossary_terms", lambda: ["PNR", "QuarryDeck"])
    monkeypatch.setattr(corrections, "canonical_terms", lambda: frozenset())

    prompt = transcribe._vocabulary_prompt()

    assert prompt is not None
    assert prompt.split(", ") == ["PNR", "QuarryDeck"]


def test_truncation_backstop_still_fires_after_subtraction(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An over-long glossary must still hit the character cap, even once the
    corrections-owned terms have been subtracted out first."""
    long_terms = [f"TermNumber{i:03d}" for i in range(100)]  # far over the cap
    monkeypatch.setattr(transcribe, "_glossary_terms", lambda: long_terms)
    monkeypatch.setattr(corrections, "canonical_terms", lambda: frozenset({"TermNumber050"}))

    with caplog.at_level("WARNING"):
        prompt = transcribe._vocabulary_prompt()

    assert prompt is not None
    assert len(prompt) <= transcribe._PROMPT_CHAR_CAP
    kept = prompt.split(", ")
    assert "TermNumber050" not in kept  # subtracted before truncation ever runs
    assert any("truncated" in r.message for r in caplog.records)


def test_glossary_file_is_parsed_into_prompt_terms(tmp_path, monkeypatch) -> None:
    glossary = tmp_path / "glossary.md"
    glossary.write_text(
        "# Glossary\n\n| Term | Meaning |\n|---|---|\n"
        "| **Gullwing** | the scheduler |\n| **PNR** | booking reference |\n",
        encoding="utf-8",
    )
    SETTINGS.glossary_path = glossary
    monkeypatch.setattr(corrections, "canonical_terms", lambda: frozenset())

    assert transcribe._vocabulary_prompt() == "Gullwing, PNR"


def test_missing_glossary_file_degrades_to_no_prompt(
    tmp_path, caplog: pytest.LogCaptureFixture
) -> None:
    SETTINGS.glossary_path = tmp_path / "not-there.md"

    with caplog.at_level("WARNING"):
        assert transcribe._vocabulary_prompt() is None

    assert any("glossary unreadable" in r.message for r in caplog.records)


class _FakeRun:
    """Captures the whisper-cli argv instead of running it."""

    def __init__(self) -> None:
        self.cmd: list[str] = []

    def __call__(self, cmd, capture_output, text):  # noqa: ANN001 - subprocess.run shape
        self.cmd = cmd

        class _Result:
            returncode = 0
            stdout = "[00:00:00.000 --> 00:00:01.000]  (speaker 0) Hello.\n"
            stderr = ""

        return _Result()


def _run_transcribe(monkeypatch, tmp_path, *, vad_model_exists: bool) -> list[str]:
    fake = _FakeRun()
    monkeypatch.setattr(transcribe.subprocess, "run", fake)
    monkeypatch.setattr(transcribe, "_vocabulary_prompt", lambda: None)
    cli = tmp_path / "whisper-cli"
    model = tmp_path / "model.bin"
    vad = tmp_path / "vad.bin"
    for path in (cli, model):
        path.write_text("x")
    if vad_model_exists:
        vad.write_text("x")
    SETTINGS.whisper_cli = cli
    SETTINGS.whisper_model = model
    SETTINGS.vad_model = vad
    transcribe.transcribe(tmp_path / "a.wav", lang="auto", diarize=True)
    return fake.cmd


def test_context_carryover_is_disabled(monkeypatch, tmp_path) -> None:
    """`-mc 0`: the decode loop that ate a whole recording was context carryover.

    Re-running the same 3-minute slice standalone produced clean text, while it
    came out as 700 copies of one sentence inside the full-file run — the only
    difference is the previous-text context whisper carries between windows.
    Whole-file re-run with `-mc 0`: 805 segments -> 137.
    """
    cmd = _run_transcribe(monkeypatch, tmp_path, vad_model_exists=False)
    assert "-mc" in cmd
    assert cmd[cmd.index("-mc") + 1] == "0"


def test_vad_flags_used_when_the_model_is_present(monkeypatch, tmp_path) -> None:
    cmd = _run_transcribe(monkeypatch, tmp_path, vad_model_exists=True)
    assert "--vad" in cmd
    assert cmd[cmd.index("-vm") + 1].endswith("vad.bin")
    assert cmd[cmd.index("-vmsd") + 1] == str(SETTINGS.vad_max_speech_seconds)
    assert cmd[cmd.index("-vsd") + 1] == str(SETTINGS.vad_min_silence_ms)


def test_missing_vad_model_degrades_instead_of_failing(monkeypatch, tmp_path) -> None:
    cmd = _run_transcribe(monkeypatch, tmp_path, vad_model_exists=False)
    assert "--vad" not in cmd


# -- parsing whisper's output -------------------------------------------------


def test_stereo_output_labels_speakers_by_channel() -> None:
    stdout = (
        "[00:00:00.000 --> 00:00:01.000]  (speaker 0) Shall we start?\n"
        "[00:00:01.000 --> 00:00:03.000]  (speaker 1) Go ahead.\n"
    )
    segments = transcribe.parse_output(stdout)

    assert [s.speaker for s in segments] == ["Me", "Them"]
    assert [s.source for s in segments] == ["microphone", "system"]


def test_mono_output_takes_its_source_from_the_caller() -> None:
    """Whisper emits no speaker marker on a mono file, so the caller must say
    which single track actually had audio. It is never guessed."""
    stdout = "[00:00:00.000 --> 00:00:01.000]  Just me talking.\n"
    segments = transcribe.parse_output(stdout, mono_source="system")

    assert segments[0].speaker == ""
    assert segments[0].source == "system"


def test_bracketed_non_speech_markers_are_dropped() -> None:
    stdout = (
        "[00:00:00.000 --> 00:00:01.000]  (speaker 0) [BLANK_AUDIO]\n"
        "[00:00:01.000 --> 00:00:02.000]  (speaker 0) Real words.\n"
    )
    assert [s.text for s in transcribe.parse_output(stdout)] == ["Real words."]


def test_render_separates_speaker_turns() -> None:
    stdout = (
        "[00:00:00.000 --> 00:00:01.000]  (speaker 0) Shall we start?\n"
        "[00:00:01.000 --> 00:00:03.000]  (speaker 1) Go ahead.\n"
    )
    rendered = transcribe.render(transcribe.parse_output(stdout))

    assert rendered == "**Me** [00:00:00] Shall we start?\n\n**Them** [00:00:01] Go ahead."


def test_microphone_share_is_zero_for_an_empty_transcript() -> None:
    assert transcribe.microphone_share([]) == 0.0
