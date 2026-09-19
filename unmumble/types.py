"""The one data type every other module in this package passes around.

`Segment` lives here, not in `transcribe.py`, so that `corrections.py`,
`repetition.py` and `quality_gates.py` can all import it without importing the
module that produces it. In the code this was extracted from, `Segment` lived
in `transcribe.py` and `corrections.py` imported it from there, which made the
reverse import (transcribe needs the corrections vocabulary) circular and was
worked around with a function-local import. One shared types module removes the
cycle instead of dodging it.
"""

from __future__ import annotations

from dataclasses import dataclass

# Which track a segment came from. The recorder writes the microphone on the
# LEFT channel and the system audio on the RIGHT, so a stereo decode labels
# every segment for free.
MIC_SOURCE = "microphone"
SYSTEM_SOURCE = "system"

# Display names for the two channels.
LOCAL_SPEAKER = "Me"
REMOTE_SPEAKER = "Them"


@dataclass(frozen=True)
class Segment:
    """One timestamped line of transcript."""

    start: str
    end: str
    speaker: str
    text: str
    # "microphone" | "system" — which channel this segment came from.
    source: str
