"""Shared guards: no test may leak settings or caches into the next one.

`SETTINGS` is a mutable module-level object, and the corrections module dedupes
its warnings per process. Both are convenient in production and both make test
order matter, so they are reset around every test.
"""

from __future__ import annotations

import dataclasses

import pytest

from unmumble import corrections, settings


@pytest.fixture(autouse=True)
def pristine_settings() -> None:
    """Restore every `SETTINGS` field after each test."""
    saved = dataclasses.asdict(settings.SETTINGS)
    yield
    for key, value in saved.items():
        setattr(settings.SETTINGS, key, value)


@pytest.fixture(autouse=True)
def reset_warning_dedup() -> None:
    """Hazard and load-failure warnings are deduped per PROCESS so a long-lived
    caller doesn't republish the same lines forever. Under pytest one process
    runs every test, so the dedup sets have to be cleared between tests or
    whichever test happens to run second sees zero warnings."""
    corrections._warned_hazards.clear()
    corrections._warned_load_failures.clear()
