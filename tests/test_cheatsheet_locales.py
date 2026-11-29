"""
Tests for the translatable instruction reference (sim/assembler/cheatsheet.py).

The prose lives in sim/assembler/locales/<code>.json. These tests pin:

  * every shipped locale (en, uk) translates EVERY instruction: description AND
    details, every category slug, and the UI chrome,
  * Ukrainian is genuinely translated (Cyrillic), not copied from English,
  * locale files are valid JSON with a safe code and no unknown ids,
  * language lookup is case-insensitive and rejects unknown/malformed codes
    (including path-traversal attempts) before any file access,
  * a partial translation falls back to English per field,
  * the legacy five-field get_cheatsheet() contract is unchanged.

Run from repo root:  python3 -m pytest tests/test_cheatsheet_locales.py -q
"""
import json
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sim.assembler import cheatsheet as cs

ISAS = ("riscv", "rv32e", "rv32im", "rv32em", "arm", "x86")
SHIPPED_LOCALES = ("en", "uk")
LOCALE_FILES = sorted(
    os.path.join(cs.LOCALES_DIR, n)
    for n in os.listdir(cs.LOCALES_DIR) if n.endswith(".json"))
LANG_RE = re.compile(r"^[a-z]{2,3}(?:[-_][a-z0-9]{2,8})?$", re.IGNORECASE)
CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")


def _all_entry_ids():
    return {e["id"] for isa in ISAS for e in cs._entries(isa)}


def _load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _locale(code):
    return _load(os.path.join(cs.LOCALES_DIR, code + ".json"))


class TestShippedLocalesAreComplete:
    """Every language that ships must cover every command, category and label."""

    @pytest.mark.parametrize("code", SHIPPED_LOCALES)
    def test_every_instruction_has_description_and_details(self, code):
        instructions = _locale(code)["instructions"]
        for entry_id in sorted(_all_entry_ids()):
            row = instructions.get(entry_id)
            assert row is not None, f"{code}.json missing {entry_id}"
            assert row.get("description", "").strip(), f"{code} {entry_id}"
            assert row.get("details", "").strip(), f"{code} {entry_id}"

    @pytest.mark.parametrize("code", SHIPPED_LOCALES)
    def test_no_orphan_locale_keys(self, code):
        assert set(_locale(code)["instructions"]) == _all_entry_ids()

    @pytest.mark.parametrize("code", SHIPPED_LOCALES)
    def test_every_category_slug_is_translated(self, code):
        categories = _locale(code)["categories"]
        used = {e["category"] for isa in ISAS for e in cs._entries(isa)}
        assert used <= set(categories)
        assert all(isinstance(v, str) and v.strip()
                   for v in categories.values())

    @pytest.mark.parametrize("code", SHIPPED_LOCALES)
    def test_ui_strings_are_present(self, code):
        ui = _locale(code)["ui"]
        assert set(ui) == set(cs._UI_FALLBACK)
        assert all(isinstance(v, str) and v.strip() for v in ui.values())

    @pytest.mark.parametrize("code", SHIPPED_LOCALES)
    @pytest.mark.parametrize("isa", ISAS)
    def test_get_help_is_complete_for_every_isa(self, isa, code):
        data = cs.get_help(isa, code)
        assert data["language"] == code
        assert data["languages"][0]["code"] == "en"
        for item in data["instructions"]:
            for key in ("description", "details"):
                assert item[key].strip(), f"{isa}/{code} {item['id']} {key}"
            assert item["mnemonic"] and item["syntax"] and item["example"]

    def test_m_profile_entries_only_where_expected(self):
        base = {i["id"] for i in cs.get_help("riscv")["instructions"]}
        im = {i["id"] for i in cs.get_help("rv32im")["instructions"]}
        assert not any(i.startswith("riscv.mul") or i.startswith("riscv.div")
                       or i.startswith("riscv.rem") for i in base)
        assert {"riscv.mul", "riscv.div", "riscv.rem"} <= im


class TestUkrainianIsTranslated:
    """Guard against a locale that is merely an English copy-paste."""

    def test_meta_is_cyrillic_and_named(self):
        meta = _locale("uk")["meta"]
        assert meta["code"] == "uk"
        assert meta["name"] == "Ukrainian"
        assert CYRILLIC_RE.search(meta["native_name"]), meta["native_name"]

    def test_ui_chrome_is_cyrillic(self):
        for key, value in _locale("uk")["ui"].items():
            # subtitle is a template with placeholders but still has prose.
            assert CYRILLIC_RE.search(value), f"ui.{key} not translated"

    def test_categories_are_cyrillic(self):
        for slug, label in _locale("uk")["categories"].items():
            assert CYRILLIC_RE.search(label), f"category {slug} not translated"

    def test_every_instruction_text_is_cyrillic(self):
        for entry_id, row in _locale("uk")["instructions"].items():
            assert CYRILLIC_RE.search(row["description"]), \
                f"{entry_id}.description not translated"
            assert CYRILLIC_RE.search(row["details"]), \
                f"{entry_id}.details not translated"

    def test_get_help_differs_from_english(self):
        uk = {i["id"]: i for i in cs.get_help("riscv", "uk")["instructions"]}
        en = {i["id"]: i for i in cs.get_help("riscv", "en")["instructions"]}
        assert set(uk) == set(en)
        differing = sum(uk[i]["description"] != en[i]["description"]
                        for i in uk)
        assert differing == len(uk), "uk help should not mirror English"

    def test_available_languages_includes_ukrainian(self):
        codes = [l["code"] for l in cs.available_languages()]
        assert codes[0] == "en"
        assert "uk" in codes

    def test_lookup_is_case_insensitive(self):
        assert cs.get_help("x86", "UK")["language"] == "uk"


@pytest.mark.parametrize("path", LOCALE_FILES, ids=[os.path.basename(p)
                                                    for p in LOCALE_FILES])
def test_locale_file_is_well_formed(path):
    data = _load(path)
    assert isinstance(data, dict)
    meta = data["meta"]
    assert LANG_RE.match(meta["code"]), meta["code"]
    # The filename is what a translator copies; meta.code is what ?lang=
    # matches. They must agree or the file is unreachable by its own name.
    stem = os.path.splitext(os.path.basename(path))[0]
    assert meta["code"].lower() == stem.lower(), (meta["code"], stem)
    assert meta.get("name", "").strip()
    assert meta.get("native_name", "").strip()

    known = _all_entry_ids()
    unknown = set(data.get("instructions", {})) - known
    assert not unknown, f"{path} has unknown ids: {sorted(unknown)}"

    for entry_id, row in data.get("instructions", {}).items():
        assert isinstance(row, dict), entry_id
        for field in ("description", "details"):
            if field in row:
                assert isinstance(row[field], str), f"{entry_id}.{field}"
                assert row[field].strip(), f"{entry_id}.{field} is empty"


class TestLanguageResolution:

    @pytest.mark.parametrize("lang", [None, "", "  "])
    def test_default_is_english(self, lang):
        assert cs.resolve_language(lang) == "en"

    @pytest.mark.parametrize("lang", ["en", "EN", "En", " eN "])
    def test_case_insensitive(self, lang):
        assert cs.resolve_language(lang) == "en"

    @pytest.mark.parametrize("lang", ["zz", "xx-YY", "klingon", "e"])
    def test_unknown_language_raises(self, lang):
        with pytest.raises(cs.UnknownLanguageError):
            cs.resolve_language(lang)

    @pytest.mark.parametrize("lang", ["../en", "en/../en", "en.json",
                                      "..\\en", "en\x00", "a" * 40])
    def test_malformed_language_raises_before_file_access(self, lang):
        with pytest.raises(cs.UnknownLanguageError):
            cs.resolve_language(lang)

    def test_unknown_language_error_is_a_value_error(self):
        """The API relies on this subclass relationship for its 400 vs 404."""
        assert issubclass(cs.UnknownLanguageError, ValueError)

    def test_available_languages_lists_english_first(self):
        langs = cs.available_languages()
        assert langs[0]["code"] == "en"
        assert {"code", "name", "native_name"} <= set(langs[0])


class TestPartialLocaleFallback:

    @pytest.fixture()
    def locales(self, tmp_path):
        """A French locale that translates one entry and nothing else."""
        (tmp_path / "fr.json").write_text(json.dumps({
            "meta": {"code": "fr", "name": "French",
                     "native_name": "Fran\u00e7ais"},
            "ui": {"title": "R\u00e9f\u00e9rence des instructions"},
            "categories": {"arithmetic": "Arithm\u00e9tique"},
            "instructions": {
                "riscv.add": {
                    "description": "rd = rs1 + rs2 (fr)",
                    "details": "Additionne rs1 et rs2.",
                },
            },
        }, ensure_ascii=False), encoding="utf-8")
        return str(tmp_path)

    def test_partial_translation_and_english_fallback(self, locales):
        data = cs.get_help("riscv", "fr", locales_dir=locales)
        assert data["language"] == "fr"
        assert data["ui"]["title"] == "R\u00e9f\u00e9rence des instructions"
        # A UI key the translation omits falls back to English.
        assert data["ui"]["language_label"] == "Language"

        by_id = {i["id"]: i for i in data["instructions"]}
        assert by_id["riscv.add"]["description"] == "rd = rs1 + rs2 (fr)"
        assert by_id["riscv.add"]["category"] == "Arithm\u00e9tique"
        # Untranslated entry: English description/details.
        english = {i["id"]: i for i in cs.get_help("riscv")["instructions"]}
        assert by_id["riscv.sub"]["description"] == \
            english["riscv.sub"]["description"]
        assert by_id["riscv.sub"]["details"] == english["riscv.sub"]["details"]
        # The translated category label applies to every entry in it ...
        assert by_id["riscv.sub"]["category"] == "Arithm\u00e9tique"
        # ... while an untranslated category falls back to English.
        assert by_id["riscv.and"]["category"] == english["riscv.and"]["category"]

    def test_partial_locale_missing_details_falls_back(self, tmp_path):
        (tmp_path / "de.json").write_text(json.dumps({
            "meta": {"code": "de", "name": "German", "native_name": "Deutsch"},
            "instructions": {"riscv.add": {"description": "de add"}},
        }), encoding="utf-8")
        entry = next(i for i in cs.get_help("riscv", "de",
                                            locales_dir=str(tmp_path))
                     ["instructions"] if i["id"] == "riscv.add")
        assert entry["description"] == "de add"
        english = next(i for i in cs.get_help("riscv")["instructions"]
                       if i["id"] == "riscv.add")
        assert entry["details"] == english["details"]

    def test_language_list_includes_fallback_english(self, locales):
        langs = {l["code"] for l in cs.get_help("riscv", locales_dir=locales)
                 ["languages"]}
        assert {"en", "fr"} <= langs

    def test_resolution_is_case_insensitive_for_custom_dir(self, locales):
        assert cs.get_help("riscv", "FR", locales_dir=locales)["language"] == "fr"

    def test_broken_locale_is_skipped_not_fatal(self, tmp_path):
        (tmp_path / "broken.json").write_text("{ not json", encoding="utf-8")
        (tmp_path / "fr.json").write_text(json.dumps({
            "meta": {"code": "fr", "name": "French", "native_name": "Fran\u00e7ais"},
        }), encoding="utf-8")
        codes = {l["code"] for l in cs.available_languages(str(tmp_path))}
        assert "fr" in codes and "en" in codes
        # Everything else falls back to English; no exception.
        assert cs.get_help("riscv", "fr", locales_dir=str(tmp_path))["language"] == "fr"


class TestLegacyCheatsheet:

    @pytest.mark.parametrize("isa", ISAS)
    def test_five_field_contract(self, isa):
        for entry in cs.get_cheatsheet(isa):
            assert set(entry) == {"category", "mnemonic", "syntax",
                                  "description", "example"}
            assert all(isinstance(v, str) and v.strip() for v in entry.values())

    @pytest.mark.parametrize("isa", ISAS)
    def test_ids_are_unique_within_each_table(self, isa):
        # The four RISC-V profiles share their table on purpose; uniqueness is
        # per-ISA, and the id prefix always names the family.
        ids = [e["id"] for e in cs._entries(isa)]
        assert len(ids) == len(set(ids))
        family = "riscv" if isa.startswith("rv32") else isa
        assert all(i.startswith(family + ".") for i in ids)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))