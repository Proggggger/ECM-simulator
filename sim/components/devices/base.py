"""Shared plumbing for the memory-mapped device bank.

The simulator is Harvard-style: instruction memory is read-only and the data
path has one 64 KB RAM. Devices hang off a :class:`~sim.components.devices.bus.DeviceBus`
that decodes *before* the RAM wrap, so an address inside the MMIO window never
reaches (or aliases) RAM, and an address outside it behaves exactly as before.

Layout (see ``DEVICES_DESIGN.md``)::

    0x0010_0000  IRQ controller         0x0011_0000  FRAMEBUFFER 0
    0x0010_1000  TIMER0                 0x0011_4000  FRAMEBUFFER 1
    0x0010_2000  TIMER1                 0x0011_7000  TEXT BUFFER
    0x0010_3000  KEYBOARD               0x0011_8000  SPRITE PATTERNS
    0x0010_4000  BUTTONS
    0x0010_5000  SEG7
    0x0010_6000  SOUND
    0x0010_7000  DISPLAY control

All access is word-granular (the datapath has no byte enables): a register is a
32-bit word at a 4-byte aligned byte offset.
"""
from __future__ import annotations

MMIO_BASE = 0x0010_0000
MMIO_END = 0x0020_0000

IRQ_BASE = 0x0010_0000
TIMER0_BASE = 0x0010_1000
TIMER1_BASE = 0x0010_2000
KEYBOARD_BASE = 0x0010_3000
BUTTONS_BASE = 0x0010_4000
SEG7_BASE = 0x0010_5000
SOUND_BASE = 0x0010_6000
DISPLAY_BASE = 0x0010_7000

FB0_BASE = 0x0011_0000
FB1_BASE = 0x0011_4000
TEXT_BASE = 0x0011_7000
PATTERN_BASE = 0x0011_8000

FB_WORDS = 3072      # 128 x 96 pixels, 4 pixels per word
FB_PIXELS = 128 * 96
PATTERN_WORDS = 2048  # 256 tiles x 32 bytes
PALETTE_WORDS = 256
OAM_WORDS = 32

# Text layer: 16 x 12 cells of 8 x 8 pixels exactly covers the framebuffer.
# A cell is char | fg << 8 | bg << 12; bg 0 lets the framebuffer show through.
TEXT_COLS = 16
TEXT_ROWS = 12
TEXT_CELLS = TEXT_COLS * TEXT_ROWS

_M64 = 0xFFFF_FFFF_FFFF_FFFF


def mmio_contains(addr: int) -> bool:
    return MMIO_BASE <= (int(addr) & 0xFFFF_FFFF) < MMIO_END


def _mix(h: int, index: int, value: int) -> int:
    """XOR an order-independent 64-bit contribution into ``h``.

    Used for incremental content hashes: ``h ^= contrib(i, old) ^
    contrib(i, new)`` on every write keeps a full-frame hash up to date in
    O(1) per store instead of re-hashing thousands of words each cycle.
    """
    x = ((index + 0x9E3779B9) * 0x85EBCA6B) & _M64
    x ^= (value & 0xFFFF_FFFF) * 0xFF51AFD7ED558CCD & _M64
    x ^= x >> 33
    x = (x * 0xC4CEB9FE1A85EC53) & _M64
    x ^= x >> 33
    return h ^ x


class Device:
    """Register bank with word-granular reads/writes.

    Subclasses override :meth:`read_word`, :meth:`write_word`, and optionally
    :meth:`tick`, :meth:`snapshot`, :meth:`signature`, and :attr:`irq_level`.
    Reads must be pure: OoO executes loads speculatively and the pipeline
    drives the data address from every ALU result, so a read with a side
    effect would be consumed by wrong-path traffic.
    """
    name = "device"
    base = 0
    size = 0x1000

    def __init__(self):
        self.writes = 0
        self.reads = 0

    # ── access ────────────────────────────────────────────────────────
    def read(self, off: int) -> int:
        self.reads += 1
        return self.read_word(off) & 0xFFFF_FFFF

    def write(self, off: int, value: int) -> None:
        self.writes += 1
        self.write_word(off, value & 0xFFFF_FFFF)

    def read_word(self, off: int) -> int:  # pragma: no cover - overridden
        return 0

    def write_word(self, off: int, value: int) -> None:  # pragma: no cover
        pass

    # ── clock ─────────────────────────────────────────────────────────
    def tick(self, units: int = 1) -> None:
        """Advance one clock edge. ``units`` is 1 per CPU cycle (or per
        committed write in the deterministic ``timer_clock`` mode)."""

    # ── state ─────────────────────────────────────────────────────────
    @property
    def irq_level(self) -> bool:
        """Level-triggered interrupt cause (cleared by the device's own
        status/ACK registers)."""
        return False

    def snapshot(self) -> dict:
        return {}

    def signature(self) -> int:
        return 0
