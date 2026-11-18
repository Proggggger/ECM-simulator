"""RISC-V RV32EM superscalar preset."""
from sim.isa.riscv.config import RV32EM
from sim.isa.riscv.presets.superscalar import build as _build


def build(program, *args, **kwargs):
    kwargs["isa_cfg"] = RV32EM
    return _build(program, *args, **kwargs)
