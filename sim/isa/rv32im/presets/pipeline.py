"""RISC-V RV32IM pipeline preset."""
from sim.isa.riscv.config import RV32IM
from sim.isa.riscv.presets.pipeline import build as _build


def build(program, *args, **kwargs):
    kwargs["isa_cfg"] = RV32IM
    return _build(program, *args, **kwargs)
