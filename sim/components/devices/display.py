"""Framebuffer display: 128x96 8-bpp double-buffered pixels, a 256-entry
palette, a 32-entry sprite table, a 16x12 character layer, and pattern (tile)
memory.

Writes arrive through the bus as single words; the snapshot reports only the
words that changed since the previous cycle (dirty deltas) plus an incremental
content hash. The UI replays the deltas from cycle 0, so a scrub position can
always be reconstructed without shipping full 12 KB frames every cycle.

Sprite compositing is client-side: the model exposes OAM + pattern memory and
the UI layers sprites over the presented framebuffer. ``frame_hash`` covers the
presented framebuffer, palette, OAM, pattern, and text content, so parity tests
see sprite/text changes even though no hardware blitter or font ROM exists.
"""
from __future__ import annotations

from .base import (
    Device, FB_WORDS, PALETTE_WORDS, OAM_WORDS, PATTERN_WORDS,
    TEXT_COLS, TEXT_ROWS, TEXT_CELLS, _mix, MMIO_BASE,
    DISPLAY_BASE, FB0_BASE, FB1_BASE, PATTERN_BASE,
)

CTRL_ENABLE = 0x1
CTRL_FB_SEL = 0x2
CTRL_VBLANK_IRQ = 0x4
CTRL_TEXT = 0x8

DEFAULT_FRAME_CYCLES = 1000


class Display(Device):
    name = "display"

    def __init__(self, frame_cycles: int = DEFAULT_FRAME_CYCLES):
        super().__init__()
        self.ctrl = 0
        self.frame = 0
        self.scroll_x = 0
        self.scroll_y = 0
        self.frame_cycles = max(1, int(frame_cycles))
        self._acc = 0
        self._vblank = False

        self.palette = [0] * PALETTE_WORDS
        self.oam = [0] * OAM_WORDS
        self.fb = [[0] * FB_WORDS, [0] * FB_WORDS]
        self.patterns = [0] * PATTERN_WORDS
        self.text = [0] * TEXT_CELLS
        self.cursor = 0          # row << 8 | col

        # Dirty deltas since the last snapshot.
        self._dirty = [{}, {}]
        self._pattern_dirty = {}
        self._palette_dirty = {}
        self._text_dirty = {}
        self._hash = 0
        # Content hash so the quiescence detector notices pixel changes.
        # (Palette/OAM/pattern/text contributions are folded in as they change.)

    # ── control register bank (0x7000 slot) ──────────────────────────
    def read_word(self, off: int) -> int:
        off &= 0xFFF
        if off == 0x00:
            return self.ctrl
        if off == 0x04:
            return 1 if self._vblank else 0
        if off == 0x08:
            return self.frame
        if off == 0x0C:
            return self.scroll_x
        if off == 0x10:
            return self.scroll_y
        if off == 0x14:
            return self.frame_cycles
        if off == 0x18:
            return self.cursor
        if off == 0x20:
            return self.text[self._cursor_index()]
        if 0x100 <= off < 0x500:
            return self.palette[(off - 0x100) >> 2]
        if 0x800 <= off < 0xA00:
            return self.oam[(off - 0x800) >> 2]
        return 0

    def write_word(self, off: int, value: int) -> None:
        off &= 0xFFF
        if off == 0x00:
            self.ctrl = value & 0xF
        elif off == 0x04:
            if value & 1:
                self._vblank = False
        elif off == 0x0C:
            self.scroll_x = value & 0xFFFF
        elif off == 0x10:
            self.scroll_y = value & 0xFFFF
        elif off == 0x14:
            self.frame_cycles = max(1, value & 0xFFFF)
        elif off == 0x18:
            self._set_cursor(value)
        elif off == 0x20:
            self._write_text(self._cursor_index(), value & 0xFFFF)
            self._advance_cursor()
        elif 0x100 <= off < 0x500:
            i = (off - 0x100) >> 2
            self.palette[i] = value & 0xFFFF_FFFF
            self._palette_dirty[i] = value & 0xFFFF_FFFF
            self._hash = _mix(_mix(self._hash, 0x10000 + i, 0),
                             0x10000 + i, value)
        elif 0x800 <= off < 0xA00:
            i = (off - 0x800) >> 2
            old = self.oam[i]
            self.oam[i] = value & 0xFFFF_FFFF
            self._hash = _mix(_mix(self._hash, 0x20000 + i, old),
                              0x20000 + i, value)

    # ── text layer ───────────────────────────────────────────────────
    def _cursor_row(self) -> int:
        return (self.cursor >> 8) % TEXT_ROWS

    def _cursor_col(self) -> int:
        return self.cursor & 0xF

    def _cursor_index(self) -> int:
        return self._cursor_row() * TEXT_COLS + self._cursor_col()

    def _set_cursor(self, value: int) -> None:
        row = ((value >> 8) & 0xFF) % TEXT_ROWS
        self.cursor = (row << 8) | (value & 0xF)

    def _advance_cursor(self) -> None:
        col = self._cursor_col() + 1
        row = self._cursor_row()
        if col >= TEXT_COLS:
            col = 0
            row = (row + 1) % TEXT_ROWS
        self.cursor = (row << 8) | col

    def _write_text(self, index: int, cell: int) -> None:
        if not 0 <= index < TEXT_CELLS:
            return
        old = self.text[index]
        self.text[index] = cell
        self._text_dirty[index] = cell
        self._hash = _mix(_mix(self._hash, 0x40000 + index, old),
                          0x40000 + index, cell)

    def read_text(self, word: int) -> int:
        if 0 <= word < TEXT_CELLS:
            return self.text[word]
        return 0

    def write_text(self, word: int, value: int) -> None:
        self._write_text(word, value & 0xFFFF)

    # ── framebuffer / pattern access (decoded by the bank) ───────────
    def read_fb(self, buf: int, word: int) -> int:
        if 0 <= word < FB_WORDS:
            return self.fb[buf][word]
        return 0

    def write_fb(self, buf: int, word: int, value: int) -> None:
        if not 0 <= word < FB_WORDS:
            return
        old = self.fb[buf][word]
        value &= 0xFFFF_FFFF
        self.fb[buf][word] = value
        self._dirty[buf][word] = value
        base = 0 if buf == 0 else 0x100000
        self._hash = _mix(_mix(self._hash, base + word, old), base + word, value)

    def read_pattern(self, word: int) -> int:
        if 0 <= word < PATTERN_WORDS:
            return self.patterns[word]
        return 0

    def write_pattern(self, word: int, value: int) -> None:
        if not 0 <= word < PATTERN_WORDS:
            return
        old = self.patterns[word]
        value &= 0xFFFF_FFFF
        self.patterns[word] = value
        self._pattern_dirty[word] = value
        self._hash = _mix(_mix(self._hash, 0x300000 + word, old),
                          0x300000 + word, value)

    def fill_fb(self, buf: int, value: int) -> None:
        """Test/UI helper: fill a whole buffer (kept out of the datapath)."""
        for w in range(FB_WORDS):
            self.write_fb(buf, w, value)

    # ── clock ────────────────────────────────────────────────────────
    def begin_cycle(self) -> None:
        """Drop the dirty deltas from the previous cycle.

        Called at the start of the clock edge, before this cycle's writes, so
        a snapshot may be taken more than once for one cycle without losing
        information (the runner and the API both read state once).
        """
        self._dirty = [{}, {}]
        self._pattern_dirty = {}
        self._palette_dirty = {}
        self._text_dirty = {}

    def tick(self, units: int = 1) -> None:
        self._vblank = False
        if not (self.ctrl & CTRL_ENABLE):
            return
        self._acc += units
        if self._acc >= self.frame_cycles:
            self._acc %= self.frame_cycles
            self.frame = (self.frame + 1) & 0xFFFF_FFFF
            self._vblank = True

    @property
    def irq_level(self) -> bool:
        return self._vblank and bool(self.ctrl & CTRL_VBLANK_IRQ)

    @property
    def fb_sel(self) -> int:
        return 1 if self.ctrl & CTRL_FB_SEL else 0

    # ── state ────────────────────────────────────────────────────────
    def snapshot(self) -> dict:
        state = {
            "ctrl": self.ctrl,
            "status": 1 if self._vblank else 0,
            "frame": self.frame,
            "vblank": int(self._vblank),
            "fb_sel": self.fb_sel,
            "scroll_x": self.scroll_x,
            "scroll_y": self.scroll_y,
            "frame_cycles": self.frame_cycles,
            "enabled": bool(self.ctrl & CTRL_ENABLE),
            "text_mode": bool(self.ctrl & CTRL_TEXT),
            "cursor": self.cursor,
            "palette_updates": [[i, v] for i, v in self._palette_dirty.items()],
            "oam": list(self.oam),
            "pattern_updates": [[i, v] for i, v in self._pattern_dirty.items()],
            "text_updates": [[i, v] for i, v in self._text_dirty.items()],
            "framebuffers": [
                {"dirty": [[w, v] for w, v in self._dirty[0].items()]},
                {"dirty": [[w, v] for w, v in self._dirty[1].items()]},
            ],
            "frame_hash": self._hash,
        }
        return state

    def baseline(self) -> dict:
        """Full content, not deltas, so a client joining mid-stream can seed
        its framebuffer/palette/pattern caches."""
        return {
            "framebuffers": [list(self.fb[0]), list(self.fb[1])],
            "palette": list(self.palette),
            "patterns": list(self.patterns),
            "text": list(self.text),
        }

    def signature(self) -> int:
        return _mix(_mix(_mix(self._hash, 0x400000, self.frame),
                         0x400001, self.ctrl),
                    0x400002, self.cursor)
