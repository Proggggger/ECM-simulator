"""The device bank: one object that owns every device, decodes the MMIO
window, advances time, replays input scripts, and produces the per-cycle
``devices`` snapshot the UI and parity tests consume.
"""
from __future__ import annotations

from .base import (
    MMIO_BASE, MMIO_END, FB0_BASE, FB1_BASE, TEXT_BASE, PATTERN_BASE,
    FB_WORDS, TEXT_CELLS, _mix,
)
from .display import Display
from .irq import IrqController
from .simple import Buttons, Keyboard, Seg7, Sound, Timer


class DeviceBank:
    """All devices, decoded from one flat MMIO window.

    ``script`` entries are ``{"at": {"cycle": N} | {"commit": N}, <payload>}``.
    ``commit`` counts *architectural register commits* (words whose value
    changed in the register file each cycle). That counter advances at exactly
    the same program points on every execution model — including superscalar,
    where two lanes retiring together count as two — so scripted input lands at
    the same instruction in all 36 presets. ``cycle`` triggers are wall-clock
    style, for live UI interaction only.
    """

    def __init__(self, script=None, timer_clock: str = "cycles",
                 frame_cycles: int = 1000):
        self.irq = IrqController()
        self.timers = [Timer("timer0"), Timer("timer1")]
        self.keyboard = Keyboard()
        self.buttons = Buttons()
        self.seg7 = Seg7()
        self.sound = Sound()
        self.display = Display(frame_cycles=frame_cycles)

        self.timer_clock = "commits" if timer_clock == "commits" else "cycles"
        self._commit_units = 0
        self.cycle = 0
        self.retired = 0

        self.script = [self._normalize_event(e) for e in (script or [])]
        self._fired = [False] * len(self.script)
        self.input_log = []       # [[cycle, event_index], ...]
        self._applied_now = []
        # Stream mode: keep display/input deltas until the chunk's one snapshot
        # instead of dropping them at the start of the next cycle.
        self._hold_deltas = False

    # ── script ───────────────────────────────────────────────────────
    @staticmethod
    def _normalize_event(ev: dict) -> dict:
        at = dict(ev.get("at") or {})
        return {"at": at, "payload": {k: v for k, v in ev.items() if k != "at"}}

    def apply_due(self, cycle: int, commits: int,
                  pc: int | None = None, pc_end: int | None = None) -> list:
        """Fire every script event whose trigger has been reached.

        ``pc`` triggers match the fetch group ``[pc, pc_end)`` about to issue,
        so the event lands at the same program point on every model.
        """
        if not self._hold_deltas:
            self._applied_now = []
        for i, ev in enumerate(self.script):
            if self._fired[i]:
                continue
            at = ev["at"]
            due = False
            if "cycle" in at and cycle >= int(at["cycle"]):
                due = True
            elif "pc" in at and pc is not None:
                target = int(at["pc"])
                end = pc_end if pc_end is not None else pc + 4
                due = pc <= target < end
            elif "commit" in at and commits >= int(at["commit"]):
                due = True
            if due:
                self._fired[i] = True
                self._apply(ev["payload"])
                self.input_log.append([cycle, i])
                self._applied_now.append(i)
        return self._applied_now

    def has_pending(self) -> bool:
        """True while scripted input is still scheduled (settle detection must
        not declare a waiting program complete)."""
        return any(not f for f in self._fired)

    def add_events(self, events) -> int:
        """Append events to the live script and return how many were added.

        Used by ``/live/event``: a running session cannot re-run its trace, so
        new input is scheduled for the next cycle instead of restarting. The
        caller does not fire them; ``apply_due`` picks them up on the next tick.
        """
        added = 0
        for ev in events or []:
            self.script.append(self._normalize_event(ev))
            self._fired.append(False)
            added += 1
        return added

    def _apply(self, payload: dict) -> None:
        kb = payload.get("keyboard")
        if isinstance(kb, dict) and "key" in kb:
            key = int(kb["key"]) & 0xFF
            if kb.get("down", True):
                self.keyboard.press(key)
            else:
                self.keyboard.release(key)
        btns = payload.get("buttons")
        if isinstance(btns, dict) and "mask" in btns:
            self.buttons.set_mask(int(btns["mask"]))
        seg = payload.get("seg7")
        if isinstance(seg, dict) and "digits" in seg:
            for i, d in enumerate(list(seg["digits"])[:8]):
                self.seg7.digits[i] = int(d) & 0x1F

    def note_commits(self, n: int) -> None:
        """Called by the runner after each tick with the number of register
        words that changed; consumed by timers in ``commits`` clock mode."""
        self.retired += n
        self._commit_units = n

    # ── decode ───────────────────────────────────────────────────────
    @staticmethod
    def contains(addr: int) -> bool:
        addr = int(addr) & 0xFFFF_FFFF
        return MMIO_BASE <= addr < MMIO_END

    def _slot_device(self, off: int):
        slot = off >> 12
        return {
            0: self.irq, 1: self.timers[0], 2: self.timers[1],
            3: self.keyboard, 4: self.buttons, 5: self.seg7,
            6: self.sound, 7: self.display,
        }.get(slot)

    def read(self, addr: int) -> int:
        off = (int(addr) & 0xFFFF_FFFF) - MMIO_BASE
        if off < 0:
            return 0
        if off < 0x10000:
            dev = self._slot_device(off)
            return dev.read(off & 0xFFF) if dev else 0
        if FB0_BASE - MMIO_BASE <= off < FB0_BASE - MMIO_BASE + FB_WORDS * 4:
            return self.display.read_fb(0, (off - (FB0_BASE - MMIO_BASE)) >> 2)
        if FB1_BASE - MMIO_BASE <= off < FB1_BASE - MMIO_BASE + FB_WORDS * 4:
            return self.display.read_fb(1, (off - (FB1_BASE - MMIO_BASE)) >> 2)
        if TEXT_BASE - MMIO_BASE <= off < TEXT_BASE - MMIO_BASE + TEXT_CELLS * 4:
            return self.display.read_text((off - (TEXT_BASE - MMIO_BASE)) >> 2)
        if PATTERN_BASE - MMIO_BASE <= off < PATTERN_BASE - MMIO_BASE + 8192:
            return self.display.read_pattern((off - (PATTERN_BASE - MMIO_BASE)) >> 2)
        return 0

    def write(self, addr: int, value: int) -> None:
        off = (int(addr) & 0xFFFF_FFFF) - MMIO_BASE
        if off < 0:
            return
        if off < 0x10000:
            dev = self._slot_device(off)
            if dev is not None:
                dev.write(off & 0xFFF, value)
            return
        if FB0_BASE - MMIO_BASE <= off < FB0_BASE - MMIO_BASE + FB_WORDS * 4:
            self.display.write_fb(0, (off - (FB0_BASE - MMIO_BASE)) >> 2, value)
        elif FB1_BASE - MMIO_BASE <= off < FB1_BASE - MMIO_BASE + FB_WORDS * 4:
            self.display.write_fb(1, (off - (FB1_BASE - MMIO_BASE)) >> 2, value)
        elif TEXT_BASE - MMIO_BASE <= off < TEXT_BASE - MMIO_BASE + TEXT_CELLS * 4:
            self.display.write_text((off - (TEXT_BASE - MMIO_BASE)) >> 2, value)
        elif PATTERN_BASE - MMIO_BASE <= off < PATTERN_BASE - MMIO_BASE + 8192:
            self.display.write_pattern((off - (PATTERN_BASE - MMIO_BASE)) >> 2, value)

    # ── clock ────────────────────────────────────────────────────────
    def begin_cycle(self) -> None:
        """Drop last cycle's dirty deltas, before this cycle's stores land."""
        if not self._hold_deltas:
            self.display.begin_cycle()

    def set_hold_deltas(self, hold: bool) -> None:
        """Keep dirty deltas and applied inputs until :meth:`flush_deltas`.

        A live 'stream' tick snapshots once per chunk, so dropping per-cycle
        deltas would lose every write that did not land on the final cycle.
        """
        self._hold_deltas = bool(hold)

    def flush_deltas(self) -> None:
        """Clear held deltas after the chunk's snapshot has been taken."""
        self.display.begin_cycle()
        self._applied_now = []

    def step(self) -> None:
        """Advance one CPU clock edge: timers, frame counter, sound, pending."""
        units = self._commit_units if self.timer_clock == "commits" else 1
        self._commit_units = 0
        for t in self.timers:
            t.tick(units)
        self.display.tick(1)
        self.sound.tick(1)
        self._update_pending()
        self.cycle += 1

    def levels(self) -> int:
        levels = 0
        for i, dev in enumerate((self.timers[0], self.timers[1], self.keyboard,
                                 self.buttons, self.display, self.sound)):
            if dev.irq_level:
                levels |= 1 << i
        return levels

    def _update_pending(self) -> None:
        self.irq.update_pending(self.levels())

    # ── interrupt helpers (used by the wiring layer / tests) ─────────
    def irq_request(self) -> bool:
        self._update_pending()
        return self.irq.request()

    def irq_vector(self) -> int:
        return self.irq.request_vector()

    def take_irq(self, pc: int) -> int:
        src = self.irq.take(pc, self.cycle)
        self._update_pending()
        return src

    def irq_ret(self) -> None:
        self.irq.return_from_irq()
        self._update_pending()

    # ── state ────────────────────────────────────────────────────────
    def snapshot(self) -> dict:
        return {
            "cycle": self.cycle,
            "irq": self.irq.snapshot(),
            "timer0": self.timers[0].snapshot(),
            "timer1": self.timers[1].snapshot(),
            "keyboard": self.keyboard.snapshot(),
            "buttons": self.buttons.snapshot(),
            "seg7": self.seg7.snapshot(),
            "sound": self.sound.snapshot(),
            "display": self.display.snapshot(),
            "inputs": list(self._applied_now),
            "retired": self.retired,
        }

    def signature(self) -> int:
        h = _mix(0, 0, self.levels())
        h = _mix(h, 1, self.irq.signature())
        h = _mix(h, 2, self.timers[0].signature())
        h = _mix(h, 3, self.timers[1].signature())
        h = _mix(h, 4, self.keyboard.signature())
        h = _mix(h, 5, self.buttons.signature())
        h = _mix(h, 6, self.seg7.signature())
        h = _mix(h, 7, self.sound.signature())
        h = _mix(h, 8, self.display.signature())
        return h

    def summary(self) -> dict:
        return {
            "frame_hash": self.display._hash,
            "frame": self.display.frame,
            "irq_takes": self.irq.takes,
            "irq_returns": self.irq.returns,
            "input_events": len(self.input_log),
            "input_log": list(self.input_log),
            "retired": self.retired,
        }
