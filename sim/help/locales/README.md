# Localizing Program Help

The floating **Program Help** window (Help menu → Program Help) renders the
payload served by `GET /program-help?lang=<code>`. Every human-readable string
lives in one JSON file per language in this directory:

| File | Language |
|---|---|
| `en.json` | English (reference; always complete) |
| `uk.json` | Ukrainian (complete real translation) |

**To add a language, add one file. No Python or registry edits.** The loader
(`sim/help/__init__.py`) discovers every `*.json` here at runtime, and each
file's `meta` block *is* its configuration.

## Add a language in three steps

1. **Copy the reference file.**
   ```bash
   cp sim/help/locales/en.json sim/help/locales/de.json
   ```
   Name it `<code>.json` (2–3 letters, optionally a region: `de`, `pt-BR`).

2. **Edit `meta`** so it describes the language:
   ```json
   "meta": { "code": "de", "name": "German", "native_name": "Deutsch" }
   ```
   `meta.code` must equal the filename stem.

3. **Translate the string values only.** Section `id`s and item `type`s
   (`step`, `bullet`, `text`) are structural — keep them as-is. Component ids
   under `components` are structural too — keep them identical to `en.json`.
   Translate `ui.*`, `menu.*`, `components_ui.*`, section `title`s, item `text`s,
   and each component's `name`/`summary`/`how`.

No restart is needed in development: the loader re-reads a file when its
modification time changes.

## Two help surfaces, one file

The same file feeds both:

- **Program Help** (`/program-help`) — `ui`, `menu`, `sections`.
- **Component help** (`/component-help`) — `components_ui`, `components`.
  This is the description shown in the datapath detail panel after a component
  is clicked.

For component help, every entry is keyed by a **component family** id, such as
`alu`, `regfile`, or `dmem`. Lane copies in the superscalar model (`alu_0`,
`alu_1`) resolve to the same family, so translate each id once.

`components.<id>` has three strings:

| Key | Shown as |
|---|---|
| `name` | Heading of the description |
| `summary` | One-sentence "what it does" |
| `how` | "How it works" paragraph |

**Do not add input/output signal names to the file.** The UI reads them from
`/topology`, so they stay accurate for every model and never need translation.


## Allowed markup in item text

Translations may use these tags (everything else is escaped by the UI):

- `<strong>…</strong>` — bold
- `<em>…</em>` — italic
- `<code>…</code>` — code / identifiers
- `<kbd>…</kbd>` — keyboard keys

Use literal Unicode characters (`→`, `←`, `·`), not HTML entities — the
renderer escapes `&` first, so `&rarr;` would display literally.

## Fallback rules

- Section ids and order come from `en.json`. A translated section with the
  same `id` overrides its `title`/`items`; a missing section stays English.
- `items` are translated as a whole list. If a section omits `items`, the
  complete English list is used (a partial list never silently drops steps).
- Missing `ui.*` and `menu.*` keys fall back to English field by field.
- Component ids and the component inventory come from `en.json`. A component
  the translation omits stays English; a translation cannot add components.
  Each `name`/`summary`/`how` field falls back to English independently.

## Validate

```bash
python -m pytest tests/test_program_help_locales.py tests/test_component_help_locales.py -q
```

The suite fails on: a bad `meta.code`, an unknown section id, a component
family missing from `en.json`, empty strings, or a copy-pasted (non-Cyrillic)
Ukrainian file. To check the API:

```bash
curl -s 'http://127.0.0.1:5051/program-help?lang=uk' | head -c 400
curl -s 'http://127.0.0.1:5051/component-help?lang=uk' | head -c 400
```
