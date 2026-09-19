---
type: glossary
---

# Glossary

The first bold cell of each row is fed to `whisper-cli --prompt` as vocabulary,
so the model has seen your domain words before it has to guess at them. Point
`SETTINGS.glossary_path` at a copy of this file.

Keep it short. Whisper truncates the prompt at roughly 224 tokens, and it is a
nudge, not a constraint — a word that keeps coming out wrong belongs in the
corrections file, which runs after transcription and actually fixes it.

## Products

| Term | Meaning |
|---|---|
| **Gullwing** | The scheduling service. |
| **QuarryDeck** | Internal analytics dashboard. |
| **Halyard** | The billing integration. |

## Jargon

| Term | Meaning |
|---|---|
| **PNR** | Booking reference. |
| **ARR** | Annual recurring revenue. |
| **backfill** | Re-running a job over historical data. |

## People shorthand

Bullets are parsed by a separate grammar (`tables.parse_bold_bullet_terms`) and
are not part of the whisper prompt by default.

- **NB** = Nadja Bergström
- **SdV** = Sanne de Vries
