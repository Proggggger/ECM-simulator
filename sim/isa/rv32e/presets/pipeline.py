"""RISC-V RV32E pipeline preset."""
from sim.isa.riscv.config import RV32E
from sim.isa.riscv.presets.pipeline import build as _build


def build(program, *args, **kwargs):
    kwargs["isa_cfg"] = RV32E
    return _build(program, *args, **kwargs)
