---
type: transcript-corrections
---

# Transcript corrections

Every `| Wrong | Canonical |` row in this file becomes one rule. Section
headings are for you, not the parser — it only reads two-column table rows, so
prose, callouts and frontmatter are ignored.

Point `SETTINGS.corrections_path` at a copy of this file and edit it by hand.

## People

| Wrong | Canonical |
|---|---|
| Kowalksi | Kowalski |
| Nadja Bergstrom | Nadja Bergström |
| Sanne de Fries | Sanne de Vries |

## Products and tools

| Wrong | Canonical |
|---|---|
| Gulwing | Gullwing |
| Gullwind | Gullwing |
| Quarry Deck | QuarryDeck |
| Post Grey SQL | PostgreSQL |

## Internal shorthand

| Wrong | Canonical |
|---|---|
| Postgress | Postgres |
| ARR rate | ARR |

## Rows the loader will refuse, and why

Five classes of row are rejected at load time, each with a warning naming the
row. This is deliberate: a rule that silently does the wrong thing is worse
than no rule.

| Row | Why it is refused |
|---|---|
| `\|   \| Gullwing \|` | An empty `Wrong` compiles to a zero-width branch that matches at every word boundary and sprays `Gullwing` through the whole transcript. |
| `\| Gulwing \|   \|` | An empty `Canonical` would load a rule that deletes the word. |
| `\| (Gulwing) \| Gullwing \|` | Leading/trailing punctuation can never satisfy the `\b` anchors, so the rule could only ever be a silent no-op. |
| `\| Gulwing \| Gullwing \|` twice, with different canonicals | Whichever row sorted last would silently win. First occurrence is kept. |
| `\| A \| B \|` plus `\| B \| C \|` | A second pass would chain `A -> B -> C`. Both sides of a true cycle are dropped. |

A row whose `Wrong` is three characters or fewer, or contains a common English
word, is *warned about* but still loaded — some short rows are a legitimate
acronym mishearing, and only you can tell.
