"""Row-level parsing of hand-maintained markdown reference tables.

Two kinds of table feed this package: a corrections table
(`| Wrong | Canonical |`) and a glossary (`| **TERM** | meaning |`). Both are
meant to be edited by hand in any markdown editor.

Strictly grammar, no policy: no header names, no hazard rules, no validation,
no file I/O. Callers own what a row *means*.
"""

from __future__ import annotations

import re

# A two-cell table row: `| left | right |`. Anchored on a leading `|` so prose,
# frontmatter and callouts (which never open with `|`) can't match, and on a
# trailing `|` so a three-column row is skipped rather than silently truncated.
_TWO_CELL_ROW = re.compile(r"^\|\s*(?P<left>[^|]+?)\s*\|\s*(?P<right>[^|]+?)\s*\|\s*$")

# Markdown alignment/separator row cell, e.g. `---`, `:---:`.
_SEPARATOR = re.compile(r"^:?-+:?$")

# A glossary row whose first cell is a bold term: `| **PNR** | meaning |`.
_BOLD_TERM_ROW = re.compile(r"^\|\s*\*\*(?P<term>[^*|]+?)\*\*\s*\|")

# A bullet whose text opens on a bold term, e.g. `- **PNR** = ...`. Bold text
# anywhere else on the line (mid-sentence) does not match — the `**` must
# immediately follow the bullet marker.
_BOLD_BULLET_ROW = re.compile(r"^[-*]\s+\*\*(?P<term>[^*]+?)\*\*")

# Several spellings of one term packed into a single cell, e.g.
# `**PNR / booking reference**`.
_ALTERNATIVE_SEPARATOR = re.compile(r"\s*[|/]\s*")


def parse_rows(text: str, *, header_labels: tuple[str, ...] = ()) -> list[tuple[str, str]]:
    """Two-column table rows -> `(left, right)` pairs.

    Skips prose, separator rows and — when `header_labels` is given — any row
    whose either cell matches one of those labels case-insensitively (a long
    table usually repeats its header per section). Never raises: unparseable
    input yields `[]`.
    """
    labels = {label.lower() for label in header_labels}
    rows: list[tuple[str, str]] = []
    for raw_line in text.splitlines():
        match = _TWO_CELL_ROW.match(raw_line.strip())
        if not match:
            continue
        left = match.group("left").strip()
        right = match.group("right").strip()
        if left.lower() in labels or right.lower() in labels:
            continue
        if _SEPARATOR.match(left) or _SEPARATOR.match(right):
            continue
        rows.append((left, right))
    return rows


def parse_bold_terms(text: str) -> list[str]:
    """First-cell bold terms of a `| **TERM** | meaning |` table, in file order.

    Returns the cell verbatim (`PNR / booking reference` stays one string) —
    splitting packed alternatives is the caller's choice, see
    `split_alternatives`.
    """
    return [
        match.group("term").strip()
        for line in text.splitlines()
        if (match := _BOLD_TERM_ROW.match(line.strip()))
    ]


def parse_bold_bullet_terms(text: str) -> list[str]:
    """Bold terms opening a bullet line, e.g. `- **PNR** = ...`, in file order.

    Separate from `parse_bold_terms` on purpose: that function's table-row
    grammar has a caller whose behaviour must not shift just because a new
    section of a glossary changed shape. Only a bullet's very first run of text
    counts — `- See **also** ...` is prose with an incidental bold word, not a
    term declaration.
    """
    return [
        match.group("term").strip()
        for line in text.splitlines()
        if (match := _BOLD_BULLET_ROW.match(line.strip()))
    ]


def split_alternatives(cell: str) -> list[str]:
    """A cell packing several spellings of one term -> those spellings.

    Splits on `/` and `|`, drops empties. A cell with no separator comes back
    as a one-item list, so callers can apply it unconditionally.
    """
    return [part for part in _ALTERNATIVE_SEPARATOR.split(cell.strip()) if part]
