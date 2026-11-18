"""RISC-V RV32E single_cycle preset."""
from sim.isa.riscv.config import RV32E
from sim.isa.riscv.presets.single_cycle import build as _build


def build(program, *args, **kwargs):
    kwargs["isa_cfg"] = RV32E
    return _build(program, *args, **kwargs)
