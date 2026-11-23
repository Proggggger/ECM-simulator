"""Interrupt controller (8 sources, fixed priority = lowest source index).

Register map at ``0x0010_0000``::

    0x00  PENDING   RO    bit per source
    0x04  ENABLE    RW    per-source mask, bit31 = global enable
    0x08  STATUS    RO    {bit0 in_service, bit1 any_pending, bits8.. source}
    0x0C  --              reserved
    0x10  SAVED_PC  RO    PC a handler will return to (mirrors the fetch unit)
    0x14  RET       W     any write performs the interrupt return
    0x20..0x3C VECTOR[0..7]  handler address per source

The vector table lives in the controller, not RAM, because the fetch unit has
no data-memory read path: hardware must produce the handler address without a
load. Return is a *store* so it works on every ISA, including x86 whose model
has no CALL/RET.
"""
from __future__ import annotations

from .base import Device, _mix

GLOBAL_ENABLE = 1 << 31
SOURCES = 8
SRC_NAMES = ("timer0", "timer1", "keyboard", "buttons", "vblank", "sound", "spare6", "spare7")


class IrqController(Device):
    name = "irq"

    def __init__(self):
        super().__init__()
        self.enable = 0
        self.vectors = [0] * SOURCES
        self.pending = 0
        self.in_service = False
        self.current = -1
        self.saved_pc = 0
        self.takes = 0
        self.returns = 0
        self.last_take = None          # (source, cycle, saved_pc)

    # ── register bank ────────────────────────────────────────────────
    def read_word(self, off: int) -> int:
        off &= 0xFFF
        if off == 0x00:
            return self.pending
        if off == 0x04:
            return self.enable
        if off == 0x08:
            return (1 if self.in_service else 0) \
                | (2 if self.pending else 0) \
                | ((self.current & 0xFF) << 8 if self.current >= 0 else 0)
        if off == 0x10:
            return self.saved_pc
        if 0x20 <= off < 0x40:
            return self.vectors[(off - 0x20) >> 2]
        return 0

    def write_word(self, off: int, value: int) -> None:
        off &= 0xFFF
        if off == 0x04:
            self.enable = value & 0xFFFF_FFFF
        elif off == 0x14:
            self.return_from_irq()
        elif 0x20 <= off < 0x40:
            self.vectors[(off - 0x20) >> 2] = value & 0xFFFF_FFFC

    # ── control ──────────────────────────────────────────────────────
    def update_pending(self, levels: int) -> None:
        self.pending = levels & 0xFF

    @property
    def global_enabled(self) -> bool:
        return bool(self.enable & GLOBAL_ENABLE)

    def selected(self) -> int:
        """Lowest-numbered pending+enabled source, or -1."""
        if not self.global_enabled:
            return -1
        active = self.pending & self.enable & 0xFF
        if not active:
            return -1
        return (active & -active).bit_length() - 1

    def request(self) -> bool:
        return (not self.in_service) and self.selected() >= 0

    def request_vector(self) -> int:
        src = self.selected()
        return self.vectors[src] if src >= 0 else 0

    def take(self, pc: int, cycle: int = 0) -> int:
        """Enter the handler for the selected source; returns its index."""
        src = self.selected()
        if src < 0 or self.in_service:
            return -1
        self.in_service = True
        self.current = src
        self.saved_pc = pc & 0xFFFF_FFFF
        self.takes += 1
        self.last_take = [src, cycle, self.saved_pc]
        return src

    def return_from_irq(self) -> None:
        if self.in_service:
            self.returns += 1
        self.in_service = False
        self.current = -1

    @property
    def irq_level(self) -> bool:
        return self.request()

    # ── state ────────────────────────────────────────────────────────
    def snapshot(self) -> dict:
        return {
            "pending": self.pending,
            "enable": self.enable,
            "global_enable": self.global_enabled,
            "status": self.read_word(0x08),
            "in_service": self.in_service,
            "source": self.current,
            "saved_pc": self.saved_pc,
            "vectors": list(self.vectors),
            "takes": self.takes,
            "returns": self.returns,
            "last_take": self.last_take,
        }

    def signature(self) -> int:
        h = _mix(0, 0, self.pending)
        h = _mix(h, 1, self.enable)
        h = _mix(h, 2, int(self.in_service))
        h = _mix(h, 3, self.current + 1)
        h = _mix(h, 4, self.saved_pc)
        for i, v in enumerate(self.vectors):
            h = _mix(h, 8 + i, v)
        return h
