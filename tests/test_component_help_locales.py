"""
Tests for the translated component descriptions (sim/help + /component-help).

The datapath detail panel shows a description of the clicked component after its
live state. The prose lives in the same sim/help/locales/<code>.json files as
Program Help. These tests pin:

  * the English locale defines a description for every component family that
    exists in any preset (lane suffixes such as ``_0`` collapse to a family),
  * every shipped locale (en, uk) fills name/summary/how for every component,
  * Ukrainian is genuinely translated (Cyrillic), not copied from English,
  * unknown/malformed language codes are rejected,
  * a partial translation falls back to English per component and per field, and
    cannot invent components.

Signal names (inputs/outputs) are intentionally NOT in the locale files -- the UI
reads them from /topology -- so they are not covered here.

Run from repo root:  python -m pytest tests/test_component_help_locales.py -q
"""
import functools
import json
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import sim.help as ph
from sim.assembler.cheatsheet import UnknownLanguageError

SHIPPED_LOCALES = ("en", "uk")
CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
FAMILY_SUFFIX_RE = re.compile(r"_\d+$")
COMPONENT_FIELDS = ("name", "summary", "how")


@functools.lru_cache(maxsize=1)
def _family_inventory():
    """Every component family id that appears in any of the 36 presets."""
    from sim.harness import PRESETS, ISA_CONFIGS, build_cpu
    from sim.component.topology import generate_topology

    families = set()
    for preset, info in PRESETS.items():
        cpu = build_cpu(preset, ISA_CONFIGS[info["isa"]].demo_program())
        for node in generate_topology(cpu)["nodes"]:
            families.add(FAMILY_SUFFIX_RE.sub("", node["id"]))
    return families


def _load(code):
    path = os.path.join(ph.LOCALES_DIR, code + ".json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


class TestEnglishContract:

    def test_covers_every_component_family(self):
        english = ph.get_component_help("en")
        assert set(english["components"]) == _family_inventory()

    def test_ui_keys_match_fallback(self):
        data = ph.get_component_help("en")
        assert set(data["ui"]) == set(ph._COMPONENT_UI_FALLBACK)

    def test_every_entry_has_name_summary_and_how(self):
        for comp_id, entry in ph.get_component_help("en")["components"].items():
            assert set(entry) == set(COMPONENT_FIELDS), comp_id
            for field in COMPONENT_FIELDS:
                assert entry[field].strip(), f"{comp_id}.{field}"


class TestShippedLocalesAreComplete:

    @pytest.mark.parametrize("code", SHIPPED_LOCALES)
    def test_every_component_field_is_non_empty(self, code):
        data = ph.get_component_help(code)
        assert data["language"] == code
        assert set(data["components"]) == _family_inventory()
        for block in ("ui",):
            for key, value in data[block].items():
                assert isinstance(value, str) and value.strip(), f"{block}.{key}"
        for comp_id, entry in data["components"].items():
            for field in COMPONENT_FIELDS:
                assert entry[field].strip(), f"{comp_id}.{field}"

    def test_ukrainian_is_cyrillic_and_differs(self):
        uk = ph.get_component_help("uk")
        en = ph.get_component_help("en")
        for key, value in uk["ui"].items():
            assert CYRILLIC_RE.search(value), f"ui.{key}"
        for comp_id, entry in uk["components"].items():
            for field in COMPONENT_FIELDS:
                assert CYRILLIC_RE.search(entry[field]), f"{comp_id}.{field}"
                assert entry[field] != en["components"][comp_id][field], \
                    f"{comp_id}.{field} copied from English"

    def test_lookup_is_case_insensitive(self):
        assert ph.get_component_help("UK")["language"] == "uk"
        assert ph.get_component_help("uk")["languages"][0]["code"] == "en"


class TestLanguageResolution:

    @pytest.mark.parametrize("lang", [None, "", "  "])
    def test_default_is_english(self, lang):
        assert ph.get_component_help(lang)["language"] == "en"

    @pytest.mark.parametrize("lang", ["zz", "xx-YY", "klingon", "e",
                                      "../en", "en.json", "..\\en"])
    def test_unknown_or_malformed_language_raises(self, lang):
        with pytest.raises(UnknownLanguageError):
            ph.get_component_help(lang)


class TestPartialLocaleFallback:

    @pytest.fixture()
    def locales(self, tmp_path):
        (tmp_path / "fr.json").write_text(json.dumps({
            "meta": {"code": "fr", "name": "French",
                     "native_name": "Français"},
            "components_ui": {"title": "Rôle du composant"},
            "components": {
                # Partial: only one field of one component is translated.
                "alu": {"summary": "Calcule l'arithmétique entière."},
                # Unknown component ids must be ignored, not served.
                "not_a_real_component": {"name": "X", "summary": "Y",
                                         "how": "Z"},
            },
        }, ensure_ascii=False), encoding="utf-8")
        return str(tmp_path)

    def test_partial_fields_and_components_fall_back(self, locales):
        data = ph.get_component_help("fr", locales_dir=locales)
        assert data["language"] == "fr"
        assert data["ui"]["title"] == "Rôle du composant"
        assert data["ui"]["language_label"] == "Language"      # fallback
        assert "not_a_real_component" not in data["components"]

        english = ph.get_component_help("en")["components"]
        alu = data["components"]["alu"]
        assert alu["summary"] == "Calcule l'arithmétique entière."
        assert alu["name"] == english["alu"]["name"]            # fallback
        assert alu["how"] == english["alu"]["how"]              # fallback
        # A component the translation omits keeps the English entry.
        assert data["components"]["dmem"] == english["dmem"]

    def test_broken_locale_is_skipped_not_fatal(self, tmp_path):
        (tmp_path / "broken.json").write_text("{ not json", encoding="utf-8")
        (tmp_path / "fr.json").write_text(json.dumps({
            "meta": {"code": "fr", "name": "French", "native_name": "Français"},
        }), encoding="utf-8")
        data = ph.get_component_help("fr", locales_dir=str(tmp_path))
        assert data["language"] == "fr"
        assert data["components"]  # English reference still served


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
