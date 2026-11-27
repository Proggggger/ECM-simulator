"""
RV32E / RV32IM / RV32EM variant coverage.

The base RV32I preset must keep working while the variants add:

  * RV32E   — 16 registers (x0-x15). Register aliasing modulo num_regs means
              the decoder, not the datapath, must reject x16+.
  * RV32IM  — the M extension (MUL/MULH/MULHSU/MULHU/DIV/DIVU/REM/REMU),
              functional in the single-cycle oracle and every other model.
  * RV32EM  — both of the above.

Pinned here:
  1. Per-profile encoding/decoding gates (M ops rejected on I-only profiles,
     x16 rejected on E profiles) — assembler, decoder and compiler.
  2. M-extension ALU semantics, including the RISC-V edge cases (division by
     zero, INT_MIN / -1, truncated signed division, signed high multiply).
  3. Oracle parity: every model commits the same architectural state as
     single_cycle for the M program, for each M-capable variant.
"""
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sim.assembler import assemble
from sim.assembler.base import AssemblerError
from sim.assembler.cheatsheet import get_cheatsheet
from sim.assembler.riscv import RV32EAssembler, RV32IMAssembler
from sim.compiler import compile_c
from sim.components.alu.standard import StandardALU
from sim.core.signals import AluOp
from sim.harness import PRESETS, compile_and_simulate
from sim.isa.riscv.config import RISCV, RV32E, RV32EM, RV32IM
from sim.isa.riscv.constants import Funct3, Opcode
from sim.isa.riscv.decoder_component import (
    RISCVDecoder, RV32EDecoder, RV32EMDecoder, RV32IMDecoder,
)
from sim.runner_v2 import run_simulation

MASK32 = 0xFFFF_FFFF
INT_MIN = -0x8000_0000

CYCLES = {"single_cycle": 60, "multicycle": 250, "configurable": 60,
          "pipeline": 150, "ooo": 250, "superscalar": 150}


# ── helpers ─────────────────────────────────────────────────────────────────

def _alu(op, a, b):
    alu = StandardALU()
    alu["a"] = a & MASK32
    alu["b"] = b & MASK32
    alu["op"] = op
    alu.evaluate()
    return alu["result"]


def _decode(decoder_cls, word):
    d = decoder_cls()
    d["instr_in"] = word
    d.evaluate()
    return d


def _word_r(rd, rs1, rs2, funct3=0, funct7=0):
    return ((funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12)
            | (rd << 7) | Opcode.R_TYPE)


# ── profile identity / registry ────────────────────────────────────────────

def test_variant_configs_are_distinct_and_registered():
    assert RV32E.num_regs == 16 and RV32EM.num_regs == 16
    assert RV32IM.num_regs == 32
    assert RV32E.extensions == ("i",)
    assert RV32IM.extensions == ("i", "m")
    assert RV32EM.extensions == ("i", "m")
    assert RISCV.extensions == ("i",)          # base stays I-only
    for cls in (RV32E, RV32IM, RV32EM):
        assert cls.decoder_cls in (RV32EDecoder, RV32IMDecoder, RV32EMDecoder)


def test_rv32e_register_names_stop_at_a5():
    names = RV32E().register_names()
    assert len(names) == 16
    assert names[15] == "a5"
    assert "a6" not in names


@pytest.mark.parametrize("isa", ["rv32e", "rv32im", "rv32em"])
def test_every_variant_has_all_six_presets(isa):
    for model in CYCLES:
        assert f"{isa}/{model}" in PRESETS


def test_variant_presets_use_their_own_config():
    from sim.harness import ISA_CONFIGS
    assert ISA_CONFIGS["rv32e"].decoder_cls is RV32EDecoder
    assert ISA_CONFIGS["rv32im"].decoder_cls is RV32IMDecoder
    assert ISA_CONFIGS["rv32em"].decoder_cls is RV32EMDecoder
    assert ISA_CONFIGS["rv32e"].num_regs == 16
    assert ISA_CONFIGS["rv32em"].num_regs == 16
    assert ISA_CONFIGS["rv32im"].num_regs == 32


# ── decoder gates ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("decoder_cls", [RV32EDecoder, RV32EMDecoder])
def test_rv32e_decoders_reject_x16_in_every_format(decoder_cls):
    words = {
        "R-type rd":  _word_r(16, 1, 2),
        "R-type rs1": _word_r(1, 16, 2),
        "R-type rs2": _word_r(1, 2, 16),
        # ADDI rd, rs1, imm
        "I-type rd":  (5 << 20) | (1 << 15) | (0 << 12) | (16 << 7) | Opcode.I_ALU,
        "I-type rs1": (5 << 20) | (16 << 15) | (0 << 12) | (1 << 7) | Opcode.I_ALU,
        # LOAD rd, imm(rs1)
        "LOAD rd":    (1 << 15) | (2 << 12) | (16 << 7) | Opcode.LOAD,
        "LOAD rs1":   (16 << 15) | (2 << 12) | (1 << 7) | Opcode.LOAD,
        # STORE rs2, imm(rs1)
        "STORE rs1": (5 << 20) | (16 << 15) | (2 << 12) | Opcode.STORE,
        "STORE rs2": (16 << 20) | (1 << 15) | (2 << 12) | Opcode.STORE,
        # BRANCH rs1, rs2, label
        "BRANCH rs1": (1 << 20) | (16 << 15) | Opcode.BRANCH,
        "BRANCH rs2": (16 << 20) | (1 << 15) | Opcode.BRANCH,
        # JAL rd, label
        "JAL rd": (16 << 7) | Opcode.JAL,
        # LUI rd, imm
        "LUI rd": (16 << 7) | Opcode.LUI,
    }
    for label, word in words.items():
        with pytest.raises(ValueError, match="not available"):
            _decode(decoder_cls, word)


def test_rv32e_decoder_accepts_x15():
    out = _decode(RV32EDecoder, _word_r(15, 14, 13))
    assert (out["rd"], out["rs1"], out["rs2"]) == (15, 14, 13)


def test_base_decoder_keeps_32_registers():
    out = _decode(RISCVDecoder, _word_r(31, 30, 29))
    assert (out["rd"], out["rs1"], out["rs2"]) == (31, 30, 29)


def test_m_extension_rejected_by_i_only_profile():
    mul = _word_r(1, 2, 3, funct3=Funct3.MUL, funct7=0b0000001)
    with pytest.raises(ValueError, match="M-extension"):
        _decode(RISCVDecoder, mul)
    with pytest.raises(ValueError, match="M-extension"):
        _decode(RV32EDecoder, mul)


@pytest.mark.parametrize("decoder_cls", [RV32IMDecoder, RV32EMDecoder])
@pytest.mark.parametrize("funct3,op", [
    (Funct3.MUL, AluOp.MUL), (Funct3.MULH, AluOp.MULH),
    (Funct3.MULHSU, AluOp.MULHSU), (Funct3.MULHU, AluOp.MULHU),
    (Funct3.DIV, AluOp.DIV), (Funct3.DIVU, AluOp.DIVU),
    (Funct3.REM, AluOp.REM), (Funct3.REMU, AluOp.REMU),
])
def test_m_decoders_map_all_eight_ops(decoder_cls, funct3, op):
    out = _decode(decoder_cls, _word_r(1, 2, 3, funct3=funct3, funct7=0b0000001))
    assert out["alu_op"] == op
    assert out["reg_write"] == 1


# ── assembler gates ────────────────────────────────────────────────────────

def test_rv32e_assembler_rejects_registers_above_x15():
    with pytest.raises(AssemblerError, match="out of range"):
        assemble("rv32e", "ADD x16, x1, x2")
    with pytest.raises(AssemblerError, match="Unknown register"):
        assemble("rv32e", "ADDI a6, x0, 1")
    assert assemble("rv32e", "ADD a5, x1, x2") == [0x2087B3]


def test_m_ops_need_the_m_extension():
    mul = "MUL x1, x2, x3"
    with pytest.raises(AssemblerError, match="requires the M extension"):
        assemble("riscv", mul)
    with pytest.raises(AssemblerError, match="requires the M extension"):
        assemble("rv32e", mul)
    for isa in ("rv32im", "rv32em"):
        words = assemble(isa, mul)
        assert _decode(RV32IMDecoder, words[0])["alu_op"] == AluOp.MUL


def test_rv32em_assembler_rejects_x16():
    with pytest.raises(AssemblerError, match="out of range"):
        assemble("rv32em", "MUL x1, x2, x16")


def test_cheatsheet_advertises_m_only_for_m_profiles():
    base = {row["mnemonic"] for row in get_cheatsheet("riscv")}
    im = {row["mnemonic"] for row in get_cheatsheet("rv32im")}
    assert "MUL" not in base
    assert {"MUL", "DIV", "REM", "MULHU"} <= im
    # Every advertised M example must assemble on the M profiles.
    for row in get_cheatsheet("rv32em"):
        if row["mnemonic"] in {"MUL", "DIV", "REM", "MULHU"}:
            assemble("rv32em", row["example"])


# ── ALU semantics ──────────────────────────────────────────────────────────

def test_mul_low_and_high_variants():
    assert _alu(AluOp.MUL, 7, 6) == 42
    assert _alu(AluOp.MUL, -3, 5) == (-15) & MASK32
    assert _alu(AluOp.MUL, 0x1_0000, 0x1_0000) == 0

    hi_signed = ((-3 * 5) >> 32) & MASK32
    assert _alu(AluOp.MULH, -3, 5) == hi_signed
    assert _alu(AluOp.MULH, 7, 6) == 0

    prod = (7 * (0xFFFF_FFFD)) >> 32      # signed 7 * unsigned -3
    assert _alu(AluOp.MULHSU, 7, -3) == prod & MASK32
    assert _alu(AluOp.MULHSU, -3, 7) == (((-3) * 7) >> 32) & MASK32

    prod_u = (0xFFFF_FFFF * 0xFFFF_FFFF) >> 32
    assert _alu(AluOp.MULHU, 0xFFFF_FFFF, 0xFFFF_FFFF) == prod_u


def test_div_truncates_toward_zero():
    assert _alu(AluOp.DIV, 20, 4) == 5
    assert _alu(AluOp.DIV, -20, 4) == (-5) & MASK32
    assert _alu(AluOp.DIV, 20, -4) == (-5) & MASK32
    assert _alu(AluOp.DIV, -20, -4) == 5
    assert _alu(AluOp.DIV, 7, 2) == 3
    assert _alu(AluOp.DIV, -7, 2) == (-3) & MASK32


def test_rem_takes_the_dividend_sign():
    assert _alu(AluOp.REM, 20, 4) == 0
    assert _alu(AluOp.REM, -20, 3) == (-2) & MASK32
    assert _alu(AluOp.REM, 20, -3) == 2
    assert _alu(AluOp.REM, -20, -3) == (-2) & MASK32


def test_division_edge_cases():
    # x / 0 == -1, x % 0 == x (RISC-V spec).
    assert _alu(AluOp.DIV, 1234, 0) == MASK32
    assert _alu(AluOp.REM, 1234, 0) == 1234
    # INT_MIN / -1 overflows to INT_MIN, INT_MIN % -1 == 0.
    assert _alu(AluOp.DIV, INT_MIN, -1) == INT_MIN & MASK32
    assert _alu(AluOp.REM, INT_MIN, -1) == 0
    # Unsigned forms.
    assert _alu(AluOp.DIVU, 1234, 0) == MASK32
    assert _alu(AluOp.REMU, 1234, 0) == 1234
    assert _alu(AluOp.DIVU, -1, 2) == 0x7FFF_FFFF
    assert _alu(AluOp.REMU, -1, 2) == 1


# ── compiler ───────────────────────────────────────────────────────────────

COMPILE_SRC = "int main(){int a=7; int b=6; return a*b + 20/4 + 17%5;}"
COMPILE_EXPECTED = 49


@pytest.mark.parametrize("isa", ["rv32e", "rv32im", "rv32em", "riscv"])
def test_compiler_output_assembles_for_its_own_profile(isa):
    asm = compile_c(COMPILE_SRC, isa).asm
    assert assemble(isa, asm)


@pytest.mark.parametrize("isa", ["rv32e", "riscv"])
def test_software_routines_avoid_registers_above_x15(isa):
    asm = compile_c(COMPILE_SRC, isa).asm
    import re
    assert not re.search(r"\bx(1[6-9]|[2-3]\d)\b", asm), asm
    assert "__divmod:" in asm and "__mul:" in asm


@pytest.mark.parametrize("isa", ["rv32im", "rv32em"])
def test_m_profiles_use_hardware_mul_div(isa):
    asm = compile_c(COMPILE_SRC, isa).asm
    lines = [l.strip().upper() for l in asm.splitlines()]
    assert any(l.startswith("MUL ") for l in lines)
    assert any(l.startswith("DIV ") or l.startswith("REM ") for l in lines)
    assert "__divmod:" not in asm


# ── oracle parity ──────────────────────────────────────────────────────────

M_ASM = """
ADDI x1, x0, 7
ADDI x2, x0, -3
MUL  x3, x1, x2
DIV  x4, x1, x2
REM  x5, x1, x2
MULHU x6, x1, x2
NOP
"""
M_EXPECTED = {
    3: (-21) & MASK32,
    4: (-2) & MASK32,
    5: 1,
    6: (0xFFFF_FFFD * 7) >> 32,
}


def _build_and_run(preset, asm, cycles):
    p = PRESETS[preset]
    program = assemble(p["isa"], asm)
    cpu = p["build"](program)
    return run_simulation(cpu, num_cycles=cycles)


@pytest.mark.parametrize("isa", ["rv32im", "rv32em"])
def test_m_extension_oracle_parity_across_all_models(isa):
    ref = _build_and_run(f"{isa}/single_cycle", M_ASM, CYCLES["single_cycle"])
    ref_regs = ref[-1]["regfile"]["registers"]
    for idx, value in M_EXPECTED.items():
        assert ref_regs[idx] == value, f"{isa} single_cycle x{idx}"

    for model in ("multicycle", "configurable", "pipeline", "ooo",
                  "superscalar"):
        states = _build_and_run(f"{isa}/{model}", M_ASM, CYCLES[model])
        regs = states[-1]["regfile"]["registers"]
        assert regs == ref_regs, f"{isa}/{model} diverged from single_cycle"


@pytest.mark.parametrize("isa", ["rv32e", "rv32im", "rv32em"])
def test_compiled_c_single_cycle_result(isa):
    from sim.harness import simulate

    r = simulate(preset=f"{isa}/single_cycle",
                 asm=compile_c(COMPILE_SRC, isa).asm, cycles=2000)
    assert r.registers[10] == COMPILE_EXPECTED


# These compute samples all target the base riscv profile; the variant
# profiles reuse that backend with different scratch registers (and hardware
# multiply/divide on the M profiles). Run them all so codegen changes are
# caught per profile, not just by the synthetic COMPILE_SRC above.
C_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "c")
C_SAMPLES = (
    "sum_to_n.c", "fib_iter.c", "factorial_iter.c", "gcd.c",
    "factorial_recursive.c", "fib_recursive.c", "collatz.c",
    "array_sum.c", "array_fill.c", "nested_loops.c", "logic_ops.c",
    "bubble_sort.c", "features_showcase.c",
)


@pytest.mark.parametrize("isa", ["rv32e", "rv32im", "rv32em"])
@pytest.mark.parametrize("name", C_SAMPLES)
def test_shipped_c_samples_run_on_variant_profiles(isa, name):
    with open(os.path.join(C_DIR, name)) as f:
        src = f.read()
    m = re.search(r"Expected return value:\s*(-?\d+)", src)
    assert m, f"{name}: missing Expected return value header"
    r = compile_and_simulate(isa, "single_cycle", src, cycles=12000,
                             until_stable=True)
    assert r.registers[10] == int(m.group(1)), f"{name} on {isa}"
