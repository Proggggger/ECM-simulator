# Localizing the Instruction Reference

The simulator's "Instruction Reference" slide-out renders the per-ISA help
served by `GET /cheatsheet/<isa>?lang=<code>`. Mnemonics, syntax and examples
are fixed in [`../cheatsheet.py`](../cheatsheet.py); every piece of
human-readable prose lives in one JSON file per language in this directory:

| File | Language |
|---|---|
| `en.json` | English (reference; always complete) |
| `uk.json` | Ukrainian (complete real translation) |

**To add a language, you add one file. There is no registry to edit and no
Python to change** — `cheatsheet.py` discovers every `*.json` here at runtime,
and each file's `meta` block *is* its configuration.

## Add a language in three steps

1. **Copy the reference file.**
   ```bash
   cp sim/assembler/locales/en.json sim/assembler/locales/de.json
   ```
   Name the file `<code>.json`, where `<code>` is a short language tag:
   2–3 letters, optionally with a `-`/`_` region (`de`, `pt-BR`, `zh_Hans`).

2. **Edit the `meta` config block** so it describes this language. This is the
   only "config" a locale needs:
   ```json
   "meta": {
     "code": "de",              // MUST equal the filename stem (case-insensitive)
     "name": "German",          // English name, shown in the picker
     "native_name": "Deutsch"   // the language's own name
   }
   ```

3. **Translate the string values** — and nothing else. Keys, `meta.code`,
   mnemonics, syntax strings, and examples are matched against the simulator;
   translate only `ui.*`, `categories.*`, and each instruction's
   `description` / `details`. Leave untranslated keys out and they fall back to
   English (see below).

No restart is needed in development: the loader re-reads a file when its
modification time changes.

## Minimal copy-paste template

Start from this and grow it; anything omitted inherits the English text.

```json
{
  "meta": {
    "code": "de",
    "name": "German",
    "native_name": "Deutsch"
  },
  "ui": {
    "title": "Befehlsreferenz",
    "subtitle": "{isa}-Befehlssatz · {count} Befehle",
    "language_label": "Sprache",
    "details_label": "Details",
    "example_label": "Beispiel"
  },
  "categories": {
    "arithmetic": "Arithmetik"
  },
  "instructions": {
    "riscv.add": {
      "description": "rd = rs1 + rs2 (Addition)",
      "details": "Addiert rs1 und rs2 und schreibt die unteren 32 Bit nach rd."
    }
  }
}
```

`{isa}` and `{count}` inside `ui.subtitle` are substituted by the UI — keep
any other braces out of translated strings.

## Field reference

| Path | Required? | Notes |
|---|---|---|
| `meta.code` | yes | Lowercase tag; **must match the filename**. Drives `?lang=`. |
| `meta.name` | yes | English language name for the picker. |
| `meta.native_name` | yes | The language's own name for the picker. |
| `ui.title` | recommended | Panel heading. |
| `ui.subtitle` | recommended | Supports `{isa}` and `{count}`. |
| `ui.language_label` | recommended | Label next to the language `<select>`. |
| `ui.details_label` | recommended | Label for the details line. |
| `ui.example_label` | recommended | Label for the example block. |
| `categories.<slug>` | recommended | Category display name. |
| `instructions.<id>.description` | for full coverage | One short line shown by the syntax. |
| `instructions.<id>.details` | for full coverage | The longer explanatory paragraph. |

Everything except `meta` is optional per key: a missing `ui` string, category
label, `description`, or `details` falls back to the English value **field by
field**. That makes a partial translation safe to ship. `en.json` and `uk.json`
are both complete, so the test suite requires full coverage for those two.

## Instruction ids and categories

Ids are `<isa>.<mnemonic>`, plus a form suffix when one mnemonic has several
encodings:

- RISC-V — `riscv.add`, `riscv.addi`, … and (M profiles only) `riscv.mul`,
  `riscv.div`, `riscv.rem`, …
- ARM — `arm.add.reg`, `arm.add.imm`, `arm.b.eq`, `arm.movz`, …
- x86 — `x86.mov.imm32`, `x86.mov.reg`, `x86.mov.load`, `x86.add.reg`, …

The authoritative id list is the `_*_entries()` tables in
[`../cheatsheet.py`](../cheatsheet.py); the locale files must use exactly those
ids. Category slugs are shared by every ISA: `arithmetic`, `logical`, `shift`,
`immediate`, `upper_imm`, `memory`, `branch`, `jump`, `multiply_divide`,
`move`, `control`, `stack`, `misc`.

## Validate your translation

Run the locale suite (fast, no Flask needed):

```bash
python3 -m pytest tests/test_cheatsheet_locales.py -q
```

It fails on: an unknown or misspelled instruction id, an empty
`description`/`details`, a `meta.code` that disagrees with the filename, or an
unsafe language code. It also enforces full coverage of the shipped `en` and
`uk` locales. To re-check that the API serves your language:

```bash
python3 appctl.py test -k cheatsheet            # module + API tests
curl -s 'http://127.0.0.1:5051/cheatsheet/riscv?lang=de' | head -c 400
```

## Runtime behaviour

- `?lang=` is case-insensitive (`EN` → `en`) and defaults to English.
- A malformed or not-installed code returns HTTP 400 with a JSON `{error}`;
  an unknown ISA returns 404.
- Language codes are validated by a strict pattern and never joined to a
  filesystem path, so `lang` cannot read files outside this directory.
- Languages are listed English-first, then alphabetically; the UI remembers the
  last choice in `localStorage` (`cpu_sim_lang`).