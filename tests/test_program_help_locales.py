"""
Tests for the translatable Program Help (sim/help).

The prose lives in sim/help/locales/<code>.json. These tests pin:

  * every shipped locale (en, uk) translates every section, item, UI string
    and Help-menu label,
  * Ukrainian is genuinely translated (Cyrillic), not copied from English,
  * locale files are valid JSON with a safe, filename-matching code,
  * unknown/malformed language codes are rejected before any file access,
  * a partial translation falls back to English per section, per list and per
    UI/menu field.

Run from repo root:  python -m pytest tests/test_program_help_locales.py -q
"""
import json
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import sim.help as ph
from sim.assembler.cheatsheet import UnknownLanguageError

SHIPPED_LOCALES = ("en", "uk")
LOCALE_FILES = sorted(
    os.path.join(ph.LOCALES_DIR, n)
    for n in os.listdir(ph.LOCALES_DIR) if n.endswith(".json"))
LANG_RE = re.compile(r"^[a-z]{2,3}(?:[-_][a-z0-9]{2,8})?$", re.IGNORECASE)
CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")

SECTION_IDS = ["quick_start", "input_modes", "running_time",
               "inspecting_state", "console_io", "devices",
               "editing_examples", "more_help"]


def _load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _locale(code):
    return _load(os.path.join(ph.LOCALES_DIR, code + ".json"))


class TestShippedLocalesAreComplete:

    def test_english_defines_the_section_contract(self):
        data = ph.get_program_help("en")
        assert [s["id"] for s in data["sections"]] == SECTION_IDS
        assert set(data["ui"]) == set(ph._UI_FALLBACK)
        assert set(data["menu"]) == set(ph._MENU_FALLBACK)
        types = {i["type"] for s in data["sections"] for i in s["items"]}
        assert types <= {"step", "bullet", "text"}

    @pytest.mark.parametrize("code", SHIPPED_LOCALES)
    def test_every_section_and_item_is_translated(self, code):
        data = ph.get_program_help(code)
        assert data["language"] == code
        assert [s["id"] for s in data["sections"]] == SECTION_IDS
        for section in data["sections"]:
            assert section["title"].strip(), section["id"]
            assert section["items"], section["id"]
            for item in section["items"]:
                assert item["text"].strip(), section["id"]
                assert item["type"] in ("step", "bullet", "text")

    @pytest.mark.parametrize("code", SHIPPED_LOCALES)
    def test_ui_and_menu_strings_are_present(self, code):
        data = ph.get_program_help(code)
        for block in ("ui", "menu"):
            for key, value in data[block].items():
                assert isinstance(value, str) and value.strip(), f"{block}.{key}"

    @pytest.mark.parametrize("path", LOCALE_FILES, ids=[os.path.basename(p)
                                                        for p in LOCALE_FILES])
    def test_locale_file_is_well_formed(self, path):
        data = _load(path)
        assert isinstance(data, dict)
        meta = data["meta"]
        assert LANG_RE.match(meta["code"]), meta["code"]
        stem = os.path.splitext(os.path.basename(path))[0]
        assert meta["code"].lower() == stem.lower(), (meta["code"], stem)
        assert meta.get("name", "").strip()
        assert meta.get("native_name", "").strip()
        ids = [s.get("id") for s in data.get("sections", [])]
        assert len(ids) == len(set(ids))
        assert set(ids) <= set(SECTION_IDS), set(ids) - set(SECTION_IDS)


class TestUkrainianIsTranslated:

    def test_meta_is_cyrillic_and_named(self):
        meta = _locale("uk")["meta"]
        assert meta["code"] == "uk"
        assert meta["name"] == "Ukrainian"
        assert CYRILLIC_RE.search(meta["native_name"]), meta["native_name"]

    def test_all_visible_strings_are_cyrillic(self):
        data = ph.get_program_help("uk")
        for value in data["ui"].values():
            assert CYRILLIC_RE.search(value), f"ui: {value}"
        for key, value in data["menu"].items():
            assert CYRILLIC_RE.search(value), f"menu.{key}"
        for section in data["sections"]:
            assert CYRILLIC_RE.search(section["title"]), section["id"]
            for item in section["items"]:
                assert CYRILLIC_RE.search(item["text"]), section["id"]

    def test_differs_from_english(self):
        uk = ph.get_program_help("uk")
        en = ph.get_program_help("en")
        assert [s["id"] for s in uk["sections"]] == [s["id"] for s in en["sections"]]
        differing = sum(u["title"] != e["title"]
                        for u, e in zip(uk["sections"], en["sections"]))
        assert differing == len(en["sections"])

    def test_lookup_is_case_insensitive(self):
        assert ph.get_program_help("UK")["language"] == "uk"
        assert ph.get_program_help("uk")["languages"][0]["code"] == "en"


class TestLanguageResolution:

    @pytest.mark.parametrize("lang", [None, "", "  "])
    def test_default_is_english(self, lang):
        assert ph.get_program_help(lang)["language"] == "en"

    @pytest.mark.parametrize("lang", ["zz", "xx-YY", "klingon", "e",
                                      "../en", "en.json", "..\\en"])
    def test_unknown_or_malformed_language_raises(self, lang):
        with pytest.raises(UnknownLanguageError):
            ph.get_program_help(lang)


class TestPartialLocaleFallback:

    @pytest.fixture()
    def locales(self, tmp_path):
        (tmp_path / "fr.json").write_text(json.dumps({
            "meta": {"code": "fr", "name": "French",
                     "native_name": "Français"},
            "ui": {"title": "Aide du programme"},
            "menu": {"program_help": "Aide du programme"},
            "sections": [
                {"id": "quick_start", "title": "Démarrage rapide",
                 "items": [{"type": "step", "text": "Choisissez une ISA."}]},
            ],
        }, ensure_ascii=False), encoding="utf-8")
        return str(tmp_path)

    def test_partial_translation_and_english_fallback(self, locales):
        data = ph.get_program_help("fr", locales_dir=locales)
        assert data["language"] == "fr"
        assert data["ui"]["title"] == "Aide du programme"
        assert data["ui"]["language_label"] == "Language"      # fallback
        assert data["menu"]["program_help"] == "Aide du programme"
        assert data["menu"]["tour"] == "Tour"                   # fallback

        by_id = {s["id"]: s for s in data["sections"]}
        assert by_id["quick_start"]["title"] == "Démarrage rapide"
        assert by_id["quick_start"]["items"][0]["text"] == "Choisissez une ISA."
        # Untranslated sections keep the full English title and item list.
        english = {s["id"]: s for s in ph.get_program_help("en")["sections"]}
        assert by_id["devices"]["title"] == english["devices"]["title"]
        assert by_id["devices"]["items"] == english["devices"]["items"]

    def test_empty_item_list_falls_back_whole(self, tmp_path):
        (tmp_path / "de.json").write_text(json.dumps({
            "meta": {"code": "de", "name": "German", "native_name": "Deutsch"},
            "sections": [{"id": "quick_start", "title": "Schnellstart",
                          "items": []}],
        }, ensure_ascii=False), encoding="utf-8")
        section = next(s for s in ph.get_program_help(
            "de", locales_dir=str(tmp_path))["sections"]
            if s["id"] == "quick_start")
        assert section["title"] == "Schnellstart"
        english = next(s for s in ph.get_program_help("en")["sections"]
                       if s["id"] == "quick_start")
        assert section["items"] == english["items"]

    def test_invalid_item_type_normalizes_to_text(self, tmp_path):
        (tmp_path / "it.json").write_text(json.dumps({
            "meta": {"code": "it", "name": "Italian", "native_name": "Italiano"},
            "sections": [{"id": "devices",
                          "items": [{"type": "script", "text": "Testo"}]}],
        }, ensure_ascii=False), encoding="utf-8")
        section = next(s for s in ph.get_program_help(
            "it", locales_dir=str(tmp_path))["sections"]
            if s["id"] == "devices")
        assert section["items"] == [{"type": "text", "text": "Testo"}]

    def test_broken_locale_is_skipped_not_fatal(self, tmp_path):
        (tmp_path / "broken.json").write_text("{ not json", encoding="utf-8")
        (tmp_path / "fr.json").write_text(json.dumps({
            "meta": {"code": "fr", "name": "French", "native_name": "Français"},
        }), encoding="utf-8")
        codes = {l["code"] for l in ph.get_program_help(
            "fr", locales_dir=str(tmp_path))["languages"]}
        assert {"en", "fr"} <= codes
        assert ph.get_program_help(
            "fr", locales_dir=str(tmp_path))["language"] == "fr"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
