"""RISC-V RV32E ooo preset."""
from sim.isa.riscv.config import RV32E
from sim.isa.riscv.presets.ooo import build as _build


def build(program, *args, **kwargs):
    kwargs["isa_cfg"] = RV32E
    return _build(program, *args, **kwargs)
