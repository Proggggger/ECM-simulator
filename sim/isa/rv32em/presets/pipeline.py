"""RISC-V RV32EM pipeline preset."""
from sim.isa.riscv.config import RV32EM
from sim.isa.riscv.presets.pipeline import build as _build


def build(program, *args, **kwargs):
    kwargs["isa_cfg"] = RV32EM
    return _build(program, *args, **kwargs)
