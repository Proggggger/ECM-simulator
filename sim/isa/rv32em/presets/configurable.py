"""RISC-V RV32EM configurable preset."""
from sim.isa.riscv.config import RV32EM
from sim.isa.riscv.presets.configurable import build as _build


def build(program, *args, **kwargs):
    kwargs["isa_cfg"] = RV32EM
    return _build(program, *args, **kwargs)
