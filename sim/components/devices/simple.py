"""Small memory-mapped devices: 8-digit indicator, buttons, keyboard,
timers, and a register-only sound generator.

Every read is side-effect free (see ``base.Device``). The keyboard consumes a
key with a store to ``ACK`` after inspecting it with ``PEEK`` so a speculative
or wrong-path load can never eat input.
"""
from __future__ import annotations

from .base import Device, _mix


class Seg7(Device):
    """8-digit hex indicator.

    ``DIGITS[0..7]`` at ``0x00..0x1C`` (bits 0-3 value, bit 4 decimal point),
    ``CTRL`` at ``0x20`` (bit0 enable, bits 4-7 brightness).
    """
    name = "seg7"

    def __init__(self):
        super().__init__()
        self.digits = [0] * 8
        self.ctrl = 0

    def read_word(self, off: int) -> int:
        w = off >> 2
        if 0 <= w < 8:
            return self.digits[w]
        if w == 8:
            return self.ctrl
        return 0

    def write_word(self, off: int, value: int) -> None:
        w = off >> 2
        if 0 <= w < 8:
            self.digits[w] = value & 0x1F
        elif w == 8:
            self.ctrl = value & 0xFF

    def snapshot(self) -> dict:
        return {
            "digits": list(self.digits),
            "ctrl": self.ctrl,
            "enabled": bool(self.ctrl & 1),
            "brightness": (self.ctrl >> 4) & 0xF,
        }

    def signature(self) -> int:
        h = 0
        for i, d in enumerate(self.digits):
            h = _mix(h, i, d)
        return _mix(h, 8, self.ctrl)


class Buttons(Device):
    """Eight buttons with edge latches.

    ``STATE`` (RO), ``EDGE`` (RO + W1C), ``IRQ_MASK`` (RW).
    ``set_mask`` is what the UI / input script drives.
    """
    name = "buttons"

    def __init__(self):
        super().__init__()
        self.state = 0
        self.edge = 0
        self.irq_mask = 0

    def set_mask(self, mask: int) -> None:
        mask &= 0xFF
        self.edge |= (self.state ^ mask) & 0xFF
        self.state = mask

    def read_word(self, off: int) -> int:
        return {0x0: self.state, 0x4: self.edge, 0x8: self.irq_mask}.get(off & 0xFFF, 0)

    def write_word(self, off: int, value: int) -> None:
        off &= 0xFFF
        if off == 0x4:
            self.edge &= ~value & 0xFF          # W1C
        elif off == 0x8:
            self.irq_mask = value & 0xFF

    @property
    def irq_level(self) -> bool:
        return bool(self.edge & self.irq_mask)

    def snapshot(self) -> dict:
        return {"state": self.state, "edge": self.edge, "irq_mask": self.irq_mask}

    def signature(self) -> int:
        h = _mix(0, 0, self.state)
        h = _mix(h, 1, self.edge)
        return _mix(h, 2, self.irq_mask)


class Keyboard(Device):
    """8-entry FIFO of key codes (ASCII-style), PEEK/ACK protocol."""
    name = "keyboard"

    def __init__(self, depth: int = 8):
        super().__init__()
        self.depth = depth
        self.fifo: list[int] = []
        self.ctrl = 0
        self.overflow = False
        self.held: set[int] = set()

    # ── input (UI / script) ──────────────────────────────────────────
    def press(self, key: int) -> None:
        key &= 0xFF
        self.held.add(key)
        if len(self.fifo) < self.depth:
            self.fifo.append(key)
        else:
            self.overflow = True

    def release(self, key: int) -> None:
        self.held.discard(key & 0xFF)

    # ── bus ──────────────────────────────────────────────────────────
    def read_word(self, off: int) -> int:
        off &= 0xFFF
        if off == 0x00:
            return (1 if self.fifo else 0) | (2 if len(self.fifo) >= self.depth else 0) \
                | (4 if self.overflow else 0)
        if off == 0x04:
            return self.fifo[0] if self.fifo else 0
        if off == 0x0C:
            return len(self.fifo)
        if off == 0x10:
            return self.ctrl
        return 0

    def write_word(self, off: int, value: int) -> None:
        off &= 0xFFF
        if off == 0x08:
            if self.fifo:
                self.fifo.pop(0)
            if not self.fifo:
                self.overflow = False
        elif off == 0x10:
            self.ctrl = value & 0x1

    @property
    def irq_level(self) -> bool:
        return bool(self.fifo) and bool(self.ctrl & 1)

    def snapshot(self) -> dict:
        return {
            "status": self.read_word(0),
            "level": len(self.fifo),
            "peek": self.fifo[0] if self.fifo else 0,
            "fifo": list(self.fifo),
            "overflow": self.overflow,
            "ctrl": self.ctrl,
            "held": sorted(self.held),
        }

    def signature(self) -> int:
        h = _mix(0, 0, self.ctrl)
        h = _mix(h, 1, int(self.overflow))
        for i, k in enumerate(self.fifo):
            h = _mix(h, 16 + i, k)
        return h


class Timer(Device):
    """Programmable down-counter timer.

    ``COUNT`` (RO), ``COMPARE`` (RW), ``CTRL`` (RW: bit0 run, bit1 periodic,
    bit2 irq-enable), ``STATUS`` (RO + W1C: bit0 match), ``PRESCALER`` (RW).
    """
    name = "timer"

    def __init__(self, name: str = "timer", period_units: int = 1):
        super().__init__()
        self._name = name
        self.count = 0
        self.compare = 0
        self.ctrl = 0
        self.status = 0
        self.prescaler = 1
        self._div = 0
        self.period_units = max(1, int(period_units))

    @property
    def name_(self):
        return self._name

    def read_word(self, off: int) -> int:
        return {0x0: self.count, 0x4: self.compare, 0x8: self.ctrl,
                0xC: self.status, 0x10: self.prescaler}.get(off & 0xFFF, 0)

    def write_word(self, off: int, value: int) -> None:
        off &= 0xFFF
        if off == 0x4:
            self.compare = value & 0xFFFF_FFFF
        elif off == 0x8:
            self.ctrl = value & 0x7
        elif off == 0xC:
            self.status &= ~value & 0x1        # W1C
        elif off == 0x10:
            self.prescaler = max(1, value & 0xFFF)

    def tick(self, units: int = 1) -> None:
        if not (self.ctrl & 1):
            return
        self._div += units
        if self._div < self.prescaler:
            return
        inc = self._div // self.prescaler
        self._div %= self.prescaler
        self.count += inc
        if self.compare and self.count >= self.compare:
            self.status |= 1
            if self.ctrl & 2:                 # periodic: reload
                self.count = self.count - self.compare
            else:
                self.count = self.compare
                self.ctrl &= ~1               # one-shot: stop at match

    @property
    def irq_level(self) -> bool:
        return bool(self.status & 1) and bool(self.ctrl & 4)

    def snapshot(self) -> dict:
        return {
            "name": self._name,
            "count": self.count,
            "compare": self.compare,
            "ctrl": self.ctrl,
            "status": self.status,
            "prescaler": self.prescaler,
            "running": bool(self.ctrl & 1),
            "periodic": bool(self.ctrl & 2),
            "irq_enable": bool(self.ctrl & 4),
        }

    def signature(self) -> int:
        h = _mix(0, 0, self.count)
        h = _mix(h, 1, self.compare)
        h = _mix(h, 2, self.ctrl)
        return _mix(h, 3, self.status)


class Sound(Device):
    """Four-channel register-only tone generator.

    Audio is presentation-only: the browser synthesizes it from this register
    state, so nothing here is architectural beyond the stored words.
    """
    name = "sound"
    CHANNELS = 4

    def __init__(self):
        super().__init__()
        self.master = 0
        self.channels = [{"period": 0, "volume": 0, "ctrl": 0, "duration": 0}
                         for _ in range(self.CHANNELS)]
        self._left = [0] * self.CHANNELS

    def read_word(self, off: int) -> int:
        off &= 0xFFF
        if off == 0x00:
            return self.master
        if 0x10 <= off < 0x10 + 0x10 * self.CHANNELS:
            i, sub = divmod(off - 0x10, 0x10)
            return self.channels[i][("period", "volume", "ctrl", "duration")[sub >> 2]]
        return 0

    def write_word(self, off: int, value: int) -> None:
        off &= 0xFFF
        if off == 0x00:
            self.master = value & 0x1F
            return
        if 0x10 <= off < 0x10 + 0x10 * self.CHANNELS:
            i, sub = divmod(off - 0x10, 0x10)
            key = ("period", "volume", "ctrl", "duration")[sub >> 2]
            if key == "ctrl" and (value & 0x10) and not (self.channels[i]["ctrl"] & 0x10):
                self._left[i] = self.channels[i]["duration"]
            self.channels[i][key] = value & 0xFFFF_FFFF

    def tick(self, units: int = 1) -> None:
        for i, ch in enumerate(self.channels):
            if ch["ctrl"] & 0x10 and ch["duration"]:
                self._left[i] = max(0, self._left[i] - units)
                if self._left[i] == 0:
                    ch["ctrl"] &= ~0x10       # channel done

    def snapshot(self) -> dict:
        return {
            "master": self.master,
            "muted": not (self.master & 1),
            "volume": (self.master >> 1) & 0xF,
            "channels": [dict(c, left=self._left[i])
                         for i, c in enumerate(self.channels)],
        }

    def signature(self) -> int:
        h = _mix(0, 0, self.master)
        for i, c in enumerate(self.channels):
            for j, k in enumerate(("period", "volume", "ctrl", "duration")):
                h = _mix(h, 1 + i * 4 + j, c[k])
        return h
