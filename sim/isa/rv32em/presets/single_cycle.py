"""RISC-V RV32EM single_cycle preset."""
from sim.isa.riscv.config import RV32EM
from sim.isa.riscv.presets.single_cycle import build as _build


def build(program, *args, **kwargs):
    kwargs["isa_cfg"] = RV32EM
    return _build(program, *args, **kwargs)
