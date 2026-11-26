"""Memory-mapped devices for the data path (see ``DEVICES_DESIGN.md``).

Public surface::

    from sim.components.devices import (
        DeviceBank, DeviceBus, MultiPortDeviceBus, MMIO_BASE,
    )
"""
from .base import (
    MMIO_BASE, MMIO_END, IRQ_BASE, TIMER0_BASE, TIMER1_BASE, KEYBOARD_BASE,
    BUTTONS_BASE, SEG7_BASE, SOUND_BASE, DISPLAY_BASE, FB0_BASE, FB1_BASE,
    TEXT_BASE, PATTERN_BASE, FB_WORDS, PALETTE_WORDS, OAM_WORDS,
    PATTERN_WORDS, TEXT_COLS, TEXT_ROWS, TEXT_CELLS,
)
from .bank import DeviceBank
from .bus import DeviceBus, MultiPortDeviceBus
from .display import Display
from .irq import IrqController, SRC_NAMES
from .simple import Buttons, Keyboard, Seg7, Sound, Timer
from .wiring import INTERRUPT_MODELS, supports_interrupts, wire_interrupts

# Kept for symmetry with the memory package's import style.
__all__ = [
    "MMIO_BASE", "MMIO_END", "IRQ_BASE", "TIMER0_BASE", "TIMER1_BASE",
    "KEYBOARD_BASE", "BUTTONS_BASE", "SEG7_BASE", "SOUND_BASE", "DISPLAY_BASE",
    "FB0_BASE", "FB1_BASE", "TEXT_BASE", "PATTERN_BASE", "FB_WORDS",
    "PALETTE_WORDS", "OAM_WORDS", "PATTERN_WORDS",
    "TEXT_COLS", "TEXT_ROWS", "TEXT_CELLS",
    "DeviceBank", "DeviceBus", "MultiPortDeviceBus", "Display",
    "IrqController", "SRC_NAMES", "Buttons", "Keyboard", "Seg7", "Sound",
    "Timer", "INTERRUPT_MODELS", "supports_interrupts", "wire_interrupts",
]
