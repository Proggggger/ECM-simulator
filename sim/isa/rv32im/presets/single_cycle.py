"""RISC-V RV32IM single_cycle preset."""
from sim.isa.riscv.config import RV32IM
from sim.isa.riscv.presets.single_cycle import build as _build


def build(program, *args, **kwargs):
    kwargs["isa_cfg"] = RV32IM
    return _build(program, *args, **kwargs)
