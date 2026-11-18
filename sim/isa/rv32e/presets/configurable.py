"""RISC-V RV32E configurable preset."""
from sim.isa.riscv.config import RV32E
from sim.isa.riscv.presets.configurable import build as _build


def build(program, *args, **kwargs):
    kwargs["isa_cfg"] = RV32E
    return _build(program, *args, **kwargs)
