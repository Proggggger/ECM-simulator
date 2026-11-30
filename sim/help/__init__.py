"""Translatable generic help for the simulator UI.

Two surfaces render prose from the same ``locales/<code>.json`` files: the
floating Program Help window and the per-component description shown in the
datapath detail panel. The structure (section ids/order, item types, component
ids) is defined by the English reference file, and every human-readable string
is looked up per field with an English fallback. Adding a language is therefore
one drop-in JSON file with a ``meta`` block -- no Python to change.

Public helpers:
``get_program_help(lang=None)``  -> payload for ``/program-help``.
``get_component_help(lang=None)`` -> payload for ``/component-help``.

Component input/output signal names are *not* stored in the locale files: the UI
reads them from the live ``/topology`` payload, so they stay accurate for every
model and need no translation.
"""

import json
import os

from sim.assembler.cheatsheet import (
    available_languages,
    resolve_language,
)

LOCALES_DIR = os.path.join(os.path.dirname(__file__), "locales")
DEFAULT_LANGUAGE = "en"

_UI_FALLBACK = {
    "title": "Program Help",
    "language_label": "Language",
    "loading": "Loading help…",
}

_MENU_FALLBACK = {
    "instruction_help": "Instruction Help",
    "instruction_help_hint": "Mnemonics & syntax",
    "program_help": "Program Help",
    "program_help_hint": "Using the simulator",
    "tour": "Tour",
    "tour_soon": "Coming soon",
}

_COMPONENT_UI_FALLBACK = {
    "title": "What this component does",
    "language_label": "Language",
    "inputs": "Inputs",
    "outputs": "Outputs",
    "how_it_works": "How it works",
    "missing": "No description is available for this component yet.",
    "ports_unavailable": "Port details are not available for this diagram.",
}

_COMPONENT_FIELDS = ("name", "summary", "how")

_ITEM_TYPES = ("step", "bullet", "text")

_CACHE = {}


def _locale_paths(locales_dir=None) -> list[str]:
    directory = locales_dir or LOCALES_DIR
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return []
    return [os.path.join(directory, n) for n in names if n.endswith(".json")]


def _load_locale_file(path: str):
    """Cached JSON read; a broken file yields ``None`` instead of raising."""
    real = os.path.realpath(path)
    try:
        mtime = os.stat(real).st_mtime_ns
    except OSError:
        return None
    cached = _CACHE.get(real)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        with open(real, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        data = {}
    _CACHE[real] = (mtime, data)
    return data


def _locale_code(data: dict, path: str) -> str:
    meta = data.get("meta")
    if not isinstance(meta, dict):
        meta = {}
    return str(meta.get("code")
               or os.path.splitext(os.path.basename(path))[0])


def _english_locale(locales_dir=None) -> dict:
    for path in _locale_paths(locales_dir):
        data = _load_locale_file(path)
        if data is not None and _locale_code(data, path).lower() == DEFAULT_LANGUAGE:
            return data
    fallback = os.path.join(LOCALES_DIR, "en.json")
    data = _load_locale_file(fallback) if os.path.isfile(fallback) else None
    return data or {}


def _load_locale_for(code: str, locales_dir=None) -> dict:
    for path in _locale_paths(locales_dir):
        data = _load_locale_file(path)
        if data is not None and _locale_code(data, path).lower() == code.lower():
            return data
    if code.lower() == DEFAULT_LANGUAGE:
        return _english_locale(locales_dir)
    return {}


def _text(value) -> str:
    return value if isinstance(value, str) else ""


def _pick_text(*candidates) -> str:
    for value in candidates:
        text = _text(value)
        if text.strip():
            return text
    return ""


def _clean_items(value) -> list[dict]:
    if not isinstance(value, list):
        return []
    items = []
    for item in value:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        kind = item.get("type")
        items.append({
            "type": kind if kind in _ITEM_TYPES else "text",
            "text": text,
        })
    return items


def _sections(english: dict, locale: dict) -> list[dict]:
    base_sections = english.get("sections")
    if not isinstance(base_sections, list):
        return []
    loc_sections = locale.get("sections")
    loc_by_id = {}
    if isinstance(loc_sections, list):
        for section in loc_sections:
            if isinstance(section, dict) and section.get("id"):
                loc_by_id[section["id"]] = section

    result = []
    for base in base_sections:
        if not isinstance(base, dict) or not base.get("id"):
            continue
        loc = loc_by_id.get(base["id"], {})
        # Items are translated as a whole list: a partial list would silently
        # drop steps, so fall back to the complete English list instead.
        items = _clean_items(loc.get("items")) or _clean_items(base.get("items"))
        result.append({
            "id": base["id"],
            "title": _pick_text(loc.get("title"), base.get("title"), base["id"]),
            "items": items,
        })
    return result


def _sub_map(locale: dict, english: dict, key: str, fallback: dict) -> dict:
    loc = locale.get(key) if isinstance(locale.get(key), dict) else {}
    eng = english.get(key) if isinstance(english.get(key), dict) else {}
    return {name: _pick_text(loc.get(name), eng.get(name), default)
            for name, default in fallback.items()}


def _components(english: dict, locale: dict) -> dict:
    """Per-component prose, keyed by family id and overridden field by field.

    The English reference defines the inventory; a translation may omit any
    component or field and fall back to English. Entries not present in English
    are ignored so an incomplete translation cannot invent components.
    """
    base = english.get("components")
    if not isinstance(base, dict):
        return {}
    loc = locale.get("components")
    if not isinstance(loc, dict):
        loc = {}
    result = {}
    for comp_id, entry in base.items():
        if not isinstance(entry, dict):
            continue
        loc_entry = loc.get(comp_id)
        if not isinstance(loc_entry, dict):
            loc_entry = {}
        result[comp_id] = {
            field: _pick_text(loc_entry.get(field), entry.get(field))
            for field in _COMPONENT_FIELDS
        }
    return result


def get_component_help(lang=None, locales_dir=None) -> dict:
    """Localized component descriptions for the datapath detail panel.

    Returns ``{language, languages, ui, components}`` where ``components`` maps a
    component family id (lane suffixes such as ``_0`` are stripped by the UI) to
    ``{name, summary, how}``. Inputs/outputs are resolved from ``/topology`` by
    the UI, not from this payload.
    """
    directory = locales_dir or LOCALES_DIR
    code = resolve_language(lang, directory)
    locale = _load_locale_for(code, directory)
    english = _english_locale(directory)
    return {
        "language": code,
        "languages": available_languages(directory),
        "ui": _sub_map(locale, english, "components_ui", _COMPONENT_UI_FALLBACK),
        "components": _components(english, locale),
    }


def get_program_help(lang=None, locales_dir=None) -> dict:
    """Localized Program Help payload.

    Returns ``{language, languages, ui, menu, sections}``. Section ids and order
    come from the English reference; every string falls back to English when a
    translation omits it.
    """
    directory = locales_dir or LOCALES_DIR
    code = resolve_language(lang, directory)
    locale = _load_locale_for(code, directory)
    english = _english_locale(directory)
    return {
        "language": code,
        "languages": available_languages(directory),
        "ui": _sub_map(locale, english, "ui", _UI_FALLBACK),
        "menu": _sub_map(locale, english, "menu", _MENU_FALLBACK),
        "sections": _sections(english, locale),
    }
