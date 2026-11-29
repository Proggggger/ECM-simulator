"""
Per-ISA assembly instruction reference, with translatable prose.

The instruction *tables* below are language-neutral: they carry a stable
entry ``id``, a category slug, the mnemonic, the syntax and a runnable example.
Everything a human reads (category labels, one-line descriptions and the
longer "details" prose) lives in ``locales/<code>.json`` so adding a language
is just dropping in one file. Missing keys fall back to English.

Public helpers:

* ``get_help(isa, lang=None)`` -- full, localized payload for the UI.
* ``get_cheatsheet(isa)``      -- legacy five-field English list (kept because
  the assembler round-trip tests and older clients consume it directly).
* ``available_languages()``    -- installed locales, English first.
* ``resolve_language(lang)``   -- validate/canonicalize a language code.
"""

import json
import os
import re

LOCALES_DIR = os.path.join(os.path.dirname(__file__), "locales")
DEFAULT_LANGUAGE = "en"

# BCP-47-ish: "en", "pt-BR", "zh_Hans". Deliberately strict so a language
# parameter can never escape the locales directory.
_LANG_RE = re.compile(r"^[a-z]{2,3}(?:[-_][a-z0-9]{2,8})?$", re.IGNORECASE)

_UI_FALLBACK = {
    "title": "Instruction Reference",
    "subtitle": "{isa} instruction set",
    "language_label": "Language",
    "details_label": "Details",
    "example_label": "Example",
}

_LOCALE_CACHE = {}


class UnknownLanguageError(ValueError):
    """Raised for a language code that is malformed or not installed."""


# ────────────────────────────────────────────────────────────────────
# Language-neutral instruction tables
#
# Category slugs are stable keys into the locale's "categories" map.
# ----------------------------------------------------------------


def _riscv_entries(has_m: bool) -> list[dict]:
    ops = [
        # Arithmetic
        {"id": "riscv.add", "category": "arithmetic", "mnemonic": "ADD",
         "syntax": "ADD rd, rs1, rs2", "example": "ADD x3, x1, x2"},
        {"id": "riscv.sub", "category": "arithmetic", "mnemonic": "SUB",
         "syntax": "SUB rd, rs1, rs2", "example": "SUB x4, x1, x2"},
        {"id": "riscv.slt", "category": "arithmetic", "mnemonic": "SLT",
         "syntax": "SLT rd, rs1, rs2", "example": "SLT x3, x1, x2"},
        {"id": "riscv.sltu", "category": "arithmetic", "mnemonic": "SLTU",
         "syntax": "SLTU rd, rs1, rs2", "example": "SLTU x3, x1, x2"},
        # Logical
        {"id": "riscv.and", "category": "logical", "mnemonic": "AND",
         "syntax": "AND rd, rs1, rs2", "example": "AND x3, x1, x2"},
        {"id": "riscv.or", "category": "logical", "mnemonic": "OR",
         "syntax": "OR rd, rs1, rs2", "example": "OR x3, x1, x2"},
        {"id": "riscv.xor", "category": "logical", "mnemonic": "XOR",
         "syntax": "XOR rd, rs1, rs2", "example": "XOR x3, x1, x2"},
        # Shift
        {"id": "riscv.sll", "category": "shift", "mnemonic": "SLL",
         "syntax": "SLL rd, rs1, rs2", "example": "SLL x3, x1, x2"},
        {"id": "riscv.srl", "category": "shift", "mnemonic": "SRL",
         "syntax": "SRL rd, rs1, rs2", "example": "SRL x3, x1, x2"},
        {"id": "riscv.sra", "category": "shift", "mnemonic": "SRA",
         "syntax": "SRA rd, rs1, rs2", "example": "SRA x3, x1, x2"},
        # Immediate
        {"id": "riscv.addi", "category": "immediate", "mnemonic": "ADDI",
         "syntax": "ADDI rd, rs1, imm", "example": "ADDI x1, x0, 5"},
        {"id": "riscv.andi", "category": "immediate", "mnemonic": "ANDI",
         "syntax": "ANDI rd, rs1, imm", "example": "ANDI x3, x1, 0xFF"},
        {"id": "riscv.ori", "category": "immediate", "mnemonic": "ORI",
         "syntax": "ORI rd, rs1, imm", "example": "ORI x3, x1, 0x0F"},
        {"id": "riscv.xori", "category": "immediate", "mnemonic": "XORI",
         "syntax": "XORI rd, rs1, imm", "example": "XORI x3, x1, -1"},
        {"id": "riscv.slti", "category": "immediate", "mnemonic": "SLTI",
         "syntax": "SLTI rd, rs1, imm", "example": "SLTI x3, x1, 10"},
        {"id": "riscv.sltiu", "category": "immediate", "mnemonic": "SLTIU",
         "syntax": "SLTIU rd, rs1, imm", "example": "SLTIU x3, x1, 10"},
        {"id": "riscv.slli", "category": "immediate", "mnemonic": "SLLI",
         "syntax": "SLLI rd, rs1, shamt", "example": "SLLI x3, x1, 2"},
        {"id": "riscv.srli", "category": "immediate", "mnemonic": "SRLI",
         "syntax": "SRLI rd, rs1, shamt", "example": "SRLI x3, x1, 2"},
        {"id": "riscv.srai", "category": "immediate", "mnemonic": "SRAI",
         "syntax": "SRAI rd, rs1, shamt", "example": "SRAI x3, x1, 2"},
        # Upper immediate
        {"id": "riscv.lui", "category": "upper_imm", "mnemonic": "LUI",
         "syntax": "LUI rd, imm20", "example": "LUI x1, 0x12345"},
        {"id": "riscv.auipc", "category": "upper_imm", "mnemonic": "AUIPC",
         "syntax": "AUIPC rd, imm20", "example": "AUIPC x1, 0x1000"},
        # Memory
        {"id": "riscv.lw", "category": "memory", "mnemonic": "LW",
         "syntax": "LW rd, offset(rs1)", "example": "LW x5, 0(x0)"},
        {"id": "riscv.sw", "category": "memory", "mnemonic": "SW",
         "syntax": "SW rs2, offset(rs1)", "example": "SW x3, 0(x0)"},
        # Branch
        {"id": "riscv.beq", "category": "branch", "mnemonic": "BEQ",
         "syntax": "BEQ rs1, rs2, label", "example": "BEQ x1, x2, loop"},
        {"id": "riscv.bne", "category": "branch", "mnemonic": "BNE",
         "syntax": "BNE rs1, rs2, label", "example": "BNE x1, x2, loop"},
        {"id": "riscv.blt", "category": "branch", "mnemonic": "BLT",
         "syntax": "BLT rs1, rs2, label", "example": "BLT x1, x2, loop"},
        {"id": "riscv.bge", "category": "branch", "mnemonic": "BGE",
         "syntax": "BGE rs1, rs2, label", "example": "BGE x1, x2, loop"},
        {"id": "riscv.bltu", "category": "branch", "mnemonic": "BLTU",
         "syntax": "BLTU rs1, rs2, label", "example": "BLTU x1, x2, loop"},
        {"id": "riscv.bgeu", "category": "branch", "mnemonic": "BGEU",
         "syntax": "BGEU rs1, rs2, label", "example": "BGEU x1, x2, loop"},
        # Jump
        {"id": "riscv.jal", "category": "jump", "mnemonic": "JAL",
         "syntax": "JAL rd, label", "example": "JAL x1, func"},
        {"id": "riscv.jalr", "category": "jump", "mnemonic": "JALR",
         "syntax": "JALR rd, rs1, imm", "example": "JALR x0, x1, 0"},
    ]
    if has_m:
        ops += [
            {"id": "riscv.mul", "category": "multiply_divide", "mnemonic": "MUL",
             "syntax": "MUL rd, rs1, rs2", "example": "MUL x3, x1, x2"},
            {"id": "riscv.mulh", "category": "multiply_divide", "mnemonic": "MULH",
             "syntax": "MULH rd, rs1, rs2", "example": "MULH x3, x1, x2"},
            {"id": "riscv.mulhsu", "category": "multiply_divide", "mnemonic": "MULHSU",
             "syntax": "MULHSU rd, rs1, rs2", "example": "MULHSU x3, x1, x2"},
            {"id": "riscv.mulhu", "category": "multiply_divide", "mnemonic": "MULHU",
             "syntax": "MULHU rd, rs1, rs2", "example": "MULHU x3, x1, x2"},
            {"id": "riscv.div", "category": "multiply_divide", "mnemonic": "DIV",
             "syntax": "DIV rd, rs1, rs2", "example": "DIV x3, x1, x2"},
            {"id": "riscv.divu", "category": "multiply_divide", "mnemonic": "DIVU",
             "syntax": "DIVU rd, rs1, rs2", "example": "DIVU x3, x1, x2"},
            {"id": "riscv.rem", "category": "multiply_divide", "mnemonic": "REM",
             "syntax": "REM rd, rs1, rs2", "example": "REM x3, x1, x2"},
            {"id": "riscv.remu", "category": "multiply_divide", "mnemonic": "REMU",
             "syntax": "REMU rd, rs1, rs2", "example": "REMU x3, x1, x2"},
        ]
    return ops


def _arm_entries() -> list[dict]:
    return [
        # Arithmetic (register)
        {"id": "arm.add.reg", "category": "arithmetic", "mnemonic": "ADD",
         "syntax": "ADD Xd, Xn, Xm", "example": "ADD X3, X1, X2"},
        {"id": "arm.sub.reg", "category": "arithmetic", "mnemonic": "SUB",
         "syntax": "SUB Xd, Xn, Xm", "example": "SUB X4, X1, X2"},
        {"id": "arm.subs.reg", "category": "arithmetic", "mnemonic": "SUBS",
         "syntax": "SUBS Xd, Xn, Xm", "example": "SUBS X4, X1, X2"},
        {"id": "arm.cmp.reg", "category": "arithmetic", "mnemonic": "CMP",
         "syntax": "CMP Xn, Xm", "example": "CMP X1, X2"},
        # Logical
        {"id": "arm.and", "category": "logical", "mnemonic": "AND",
         "syntax": "AND Xd, Xn, Xm", "example": "AND X3, X1, X2"},
        {"id": "arm.orr", "category": "logical", "mnemonic": "ORR",
         "syntax": "ORR Xd, Xn, Xm", "example": "ORR X4, X1, X2"},
        {"id": "arm.eor", "category": "logical", "mnemonic": "EOR",
         "syntax": "EOR Xd, Xn, Xm", "example": "EOR X5, X1, X2"},
        # Immediate
        {"id": "arm.add.imm", "category": "immediate", "mnemonic": "ADD",
         "syntax": "ADD Xd, Xn, #imm12", "example": "ADD X2, X1, #5"},
        {"id": "arm.sub.imm", "category": "immediate", "mnemonic": "SUB",
         "syntax": "SUB Xd, Xn, #imm12", "example": "SUB X2, X1, #3"},
        # Move
        {"id": "arm.movz", "category": "move", "mnemonic": "MOVZ",
         "syntax": "MOVZ Xd, #imm16", "example": "MOVZ X1, #10"},
        {"id": "arm.mov", "category": "move", "mnemonic": "MOV",
         "syntax": "MOV Xd, #imm16", "example": "MOV X1, #42"},
        # Memory
        {"id": "arm.ldr", "category": "memory", "mnemonic": "LDR",
         "syntax": "LDR Xt, [Xn, #off]", "example": "LDR X5, [X0, #0]"},
        {"id": "arm.str", "category": "memory", "mnemonic": "STR",
         "syntax": "STR Xt, [Xn, #off]", "example": "STR X3, [X0, #0]"},
        # Branch
        {"id": "arm.b", "category": "branch", "mnemonic": "B",
         "syntax": "B label", "example": "B loop"},
        {"id": "arm.bl", "category": "branch", "mnemonic": "BL",
         "syntax": "BL label", "example": "BL func"},
        {"id": "arm.b.eq", "category": "branch", "mnemonic": "B.EQ",
         "syntax": "B.EQ label", "example": "B.EQ done"},
        {"id": "arm.b.ne", "category": "branch", "mnemonic": "B.NE",
         "syntax": "B.NE label", "example": "B.NE loop"},
        {"id": "arm.b.lt", "category": "branch", "mnemonic": "B.LT",
         "syntax": "B.LT label", "example": "B.LT neg"},
        {"id": "arm.b.ge", "category": "branch", "mnemonic": "B.GE",
         "syntax": "B.GE label", "example": "B.GE pos"},
        {"id": "arm.b.gt", "category": "branch", "mnemonic": "B.GT",
         "syntax": "B.GT label", "example": "B.GT big"},
        {"id": "arm.b.le", "category": "branch", "mnemonic": "B.LE",
         "syntax": "B.LE label", "example": "B.LE small"},
        {"id": "arm.cbz", "category": "branch", "mnemonic": "CBZ",
         "syntax": "CBZ Xt, label", "example": "CBZ X1, done"},
        {"id": "arm.cbnz", "category": "branch", "mnemonic": "CBNZ",
         "syntax": "CBNZ Xt, label", "example": "CBNZ X1, loop"},
        # Misc
        {"id": "arm.ret", "category": "misc", "mnemonic": "RET",
         "syntax": "RET {Xn}", "example": "RET"},
        {"id": "arm.nop", "category": "misc", "mnemonic": "NOP",
         "syntax": "NOP", "example": "NOP"},
    ]


def _x86_entries() -> list[dict]:
    return [
        # Move
        {"id": "x86.mov.imm32", "category": "move", "mnemonic": "MOV",
         "syntax": "MOV r32, imm32", "example": "MOV EAX, 42"},
        {"id": "x86.mov.reg", "category": "move", "mnemonic": "MOV",
         "syntax": "MOV r32, r32", "example": "MOV EDX, EAX"},
        {"id": "x86.mov.load", "category": "move", "mnemonic": "MOV",
         "syntax": "MOV r32, [r32]", "example": "MOV EAX, [EBX]"},
        {"id": "x86.mov.store", "category": "move", "mnemonic": "MOV",
         "syntax": "MOV [r32], r32", "example": "MOV [EBX], EAX"},
        {"id": "x86.mov.load_disp8", "category": "move", "mnemonic": "MOV",
         "syntax": "MOV r32, [r32+disp8]", "example": "MOV EAX, [EBX+4]"},
        # Arithmetic
        {"id": "x86.add.reg", "category": "arithmetic", "mnemonic": "ADD",
         "syntax": "ADD r32, r32", "example": "ADD EAX, ECX"},
        {"id": "x86.add.imm", "category": "arithmetic", "mnemonic": "ADD",
         "syntax": "ADD r32, imm8", "example": "ADD EAX, 5"},
        {"id": "x86.sub.reg", "category": "arithmetic", "mnemonic": "SUB",
         "syntax": "SUB r32, r32", "example": "SUB EAX, ECX"},
        {"id": "x86.sub.imm", "category": "arithmetic", "mnemonic": "SUB",
         "syntax": "SUB r32, imm8", "example": "SUB EAX, 3"},
        {"id": "x86.cmp.reg", "category": "arithmetic", "mnemonic": "CMP",
         "syntax": "CMP r32, r32", "example": "CMP EAX, ECX"},
        {"id": "x86.cmp.imm", "category": "arithmetic", "mnemonic": "CMP",
         "syntax": "CMP r32, imm8", "example": "CMP EAX, 5"},
        # Logical
        {"id": "x86.and.reg", "category": "logical", "mnemonic": "AND",
         "syntax": "AND r32, r32", "example": "AND EAX, ECX"},
        {"id": "x86.and.imm", "category": "logical", "mnemonic": "AND",
         "syntax": "AND r32, imm8", "example": "AND EAX, 0x0F"},
        {"id": "x86.or.reg", "category": "logical", "mnemonic": "OR",
         "syntax": "OR r32, r32", "example": "OR EAX, ECX"},
        {"id": "x86.or.imm", "category": "logical", "mnemonic": "OR",
         "syntax": "OR r32, imm8", "example": "OR EAX, 0x0F"},
        {"id": "x86.xor.reg", "category": "logical", "mnemonic": "XOR",
         "syntax": "XOR r32, r32", "example": "XOR EAX, ECX"},
        {"id": "x86.xor.imm", "category": "logical", "mnemonic": "XOR",
         "syntax": "XOR r32, imm8", "example": "XOR EAX, 0x0F"},
        # Control
        {"id": "x86.jmp", "category": "control", "mnemonic": "JMP",
         "syntax": "JMP label", "example": "JMP loop"},
        {"id": "x86.je", "category": "control", "mnemonic": "JE",
         "syntax": "JE label", "example": "JE done"},
        {"id": "x86.jne", "category": "control", "mnemonic": "JNE",
         "syntax": "JNE label", "example": "JNE loop"},
        {"id": "x86.jl", "category": "control", "mnemonic": "JL",
         "syntax": "JL label", "example": "JL neg"},
        {"id": "x86.jge", "category": "control", "mnemonic": "JGE",
         "syntax": "JGE label", "example": "JGE pos"},
        {"id": "x86.jle", "category": "control", "mnemonic": "JLE",
         "syntax": "JLE label", "example": "JLE small"},
        {"id": "x86.jg", "category": "control", "mnemonic": "JG",
         "syntax": "JG label", "example": "JG big"},
        {"id": "x86.call", "category": "control", "mnemonic": "CALL",
         "syntax": "CALL label", "example": "CALL func"},
        {"id": "x86.ret", "category": "control", "mnemonic": "RET",
         "syntax": "RET", "example": "RET"},
        # Stack
        {"id": "x86.push", "category": "stack", "mnemonic": "PUSH",
         "syntax": "PUSH r32", "example": "PUSH EAX"},
        {"id": "x86.pop", "category": "stack", "mnemonic": "POP",
         "syntax": "POP r32", "example": "POP EAX"},
        # Misc
        {"id": "x86.nop", "category": "misc", "mnemonic": "NOP",
         "syntax": "NOP", "example": "NOP"},
    ]


_ISA_KEYS = ("riscv", "rv32e", "rv32im", "rv32em", "arm", "x86")
_RISCV_KEYS = ("riscv", "rv32e", "rv32im", "rv32em")
_M_PROFILES = ("rv32im", "rv32em")


def _normalize_isa(isa_name) -> str:
    key = (isa_name or "").strip().lower()
    if key not in _ISA_KEYS:
        raise ValueError(
            f"Unknown ISA '{isa_name}'. Supported: riscv, rv32e, rv32im, "
            f"rv32em, arm, x86")
    return key


def _entries(isa_key: str) -> list[dict]:
    if isa_key in _RISCV_KEYS:
        return _riscv_entries(has_m=isa_key in _M_PROFILES)
    if isa_key == "arm":
        return _arm_entries()
    return _x86_entries()


# ────────────────────────────────────────────────────────────────────
# Locale loading
# ────────────────────────────────────────────────────────────────────


def _locale_paths(locales_dir=None) -> list[str]:
    directory = locales_dir or LOCALES_DIR
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return []
    return [os.path.join(directory, n) for n in names if n.endswith(".json")]


def _load_locale_file(path: str) -> dict:
    real = os.path.realpath(path)
    try:
        mtime = os.stat(real).st_mtime_ns
    except OSError:
        mtime = None
    cached = _LOCALE_CACHE.get(real)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    with open(real, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        data = {}
    _LOCALE_CACHE[real] = (mtime, data)
    return data


def _safe_locale(path: str):
    try:
        return _load_locale_file(path)
    except (OSError, ValueError):
        # A translator's half-finished file must not break the app; it simply
        # does not appear in the language list.
        return None


def _locale_meta(data: dict, path: str) -> dict:
    meta = data.get("meta")
    if not isinstance(meta, dict):
        meta = {}
    code = meta.get("code") or os.path.splitext(os.path.basename(path))[0]
    return {
        "code": str(code),
        "name": str(meta.get("name") or code),
        "native_name": str(meta.get("native_name") or meta.get("name") or code),
    }


def _english_locale(locales_dir=None) -> dict:
    """English is the fallback for every translated field."""
    for path in _locale_paths(locales_dir):
        data = _safe_locale(path)
        if data is not None and _locale_meta(data, path)["code"].lower() == DEFAULT_LANGUAGE:
            return data
    fallback = os.path.join(LOCALES_DIR, "en.json")
    if os.path.isfile(fallback):
        return _load_locale_file(fallback)
    return {}


def available_languages(locales_dir=None) -> list[dict]:
    """Installed locales as ``[{code, name, native_name}]``, English first."""
    found = {}
    for path in _locale_paths(locales_dir):
        data = _safe_locale(path)
        if data is None:
            continue
        meta = _locale_meta(data, path)
        if not _LANG_RE.match(meta["code"]):
            continue
        found.setdefault(meta["code"].lower(), meta)

    if DEFAULT_LANGUAGE not in found:
        found[DEFAULT_LANGUAGE] = _locale_meta(_english_locale(None), "en.json")

    langs = list(found.values())
    langs.sort(key=lambda m: (m["code"].lower() != DEFAULT_LANGUAGE,
                              m["name"].lower(), m["code"].lower()))
    return langs


def resolve_language(lang, locales_dir=None) -> str:
    """Canonicalize ``lang`` to an installed locale code (English by default)."""
    if lang is None:
        return DEFAULT_LANGUAGE
    lang = str(lang).strip()
    if not lang:
        return DEFAULT_LANGUAGE
    if not _LANG_RE.match(lang):
        raise UnknownLanguageError(
            f"Invalid language code '{lang}'. Expected an ISO code like 'en' "
            f"or 'pt-BR'.")
    languages = available_languages(locales_dir)
    for meta in languages:
        if meta["code"].lower() == lang.lower():
            return meta["code"]
    codes = ", ".join(m["code"] for m in languages)
    raise UnknownLanguageError(
        f"Unknown language '{lang}'. Available: {codes}")


def _load_locale_for(code: str, locales_dir=None) -> dict:
    for path in _locale_paths(locales_dir):
        data = _safe_locale(path)
        if data is not None and _locale_meta(data, path)["code"].lower() == code.lower():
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


# ────────────────────────────────────────────────────────────────────
# Public payloads
# ────────────────────────────────────────────────────────────────────


def get_help(isa_name: str, lang=None, locales_dir=None) -> dict:
    """Localized instruction help for one ISA.

    Returns ``{isa, language, languages, ui, instructions}`` where each
    instruction carries ``category`` (localized label), ``mnemonic``,
    ``syntax``, ``description``, ``details`` and ``example``.
    """
    isa_key = _normalize_isa(isa_name)
    code = resolve_language(lang, locales_dir)
    locale = _load_locale_for(code, locales_dir)
    english = _english_locale(locales_dir)

    loc_ui = locale.get("ui") if isinstance(locale.get("ui"), dict) else {}
    en_ui = english.get("ui") if isinstance(english.get("ui"), dict) else {}
    ui = {key: _pick_text(loc_ui.get(key), en_ui.get(key), default)
          for key, default in _UI_FALLBACK.items()}

    loc_cats = locale.get("categories")
    loc_cats = loc_cats if isinstance(loc_cats, dict) else {}
    en_cats = english.get("categories")
    en_cats = en_cats if isinstance(en_cats, dict) else {}
    loc_instrs = locale.get("instructions")
    loc_instrs = loc_instrs if isinstance(loc_instrs, dict) else {}
    en_instrs = english.get("instructions")
    en_instrs = en_instrs if isinstance(en_instrs, dict) else {}

    instructions = []
    for base in _entries(isa_key):
        loc = loc_instrs.get(base["id"])
        loc = loc if isinstance(loc, dict) else {}
        en = en_instrs.get(base["id"])
        en = en if isinstance(en, dict) else {}
        instructions.append({
            "id": base["id"],
            "category": _pick_text(loc_cats.get(base["category"]),
                                   en_cats.get(base["category"]),
                                   base["category"].replace("_", " ").title()),
            "mnemonic": base["mnemonic"],
            "syntax": base["syntax"],
            "description": _pick_text(loc.get("description"),
                                      en.get("description")),
            "details": _pick_text(loc.get("details"), en.get("details")),
            "example": base["example"],
        })

    return {
        "isa": isa_key,
        "language": code,
        "languages": available_languages(locales_dir),
        "ui": ui,
        "instructions": instructions,
    }


def get_cheatsheet(isa_name: str) -> list[dict]:
    """Legacy five-field English list (kept for existing callers/tests)."""
    payload = get_help(isa_name, DEFAULT_LANGUAGE)
    return [
        {
            "category": item["category"],
            "mnemonic": item["mnemonic"],
            "syntax": item["syntax"],
            "description": item["description"],
            "example": item["example"],
        }
        for item in payload["instructions"]
    ]