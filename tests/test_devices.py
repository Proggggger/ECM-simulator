"""Memory-mapped devices: register banks, bus decoding, parity, interrupts.

Run: python3 -m pytest tests/test_devices.py -q
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sim.components.devices import (
    BUTTONS_BASE, DISPLAY_BASE, FB0_BASE, FB_WORDS, IRQ_BASE, KEYBOARD_BASE,
    MMIO_BASE, MMIO_END, PATTERN_BASE, SEG7_BASE, SOUND_BASE, TEXT_BASE,
    TEXT_CELLS, TIMER0_BASE, Buttons, DeviceBank, DeviceBus, Display,
    IrqController, Keyboard, MultiPortDeviceBus, Seg7, Sound, Timer,
)
from sim.components.memory.dmem import DataMemory, MultiPortDataMemory
from sim.harness import build_cpu, compile_and_simulate, simulate

ROOT = os.path.join(os.path.dirname(__file__), "..")
PROGRAMS = os.path.join(ROOT, "programs")
MODELS = ("single_cycle", "multicycle", "configurable", "pipeline", "ooo",
          "superscalar")


def _asm(*parts):
    return "\n".join(parts) + "\n"


# ── device register banks ────────────────────────────────────────────
def test_seg7_digits_mask_and_ctrl():
    d = Seg7()
    d.write(0x00, 0xFFFF_FFFF)
    assert d.read(0x00) == 0x1F          # 5 bits: 4 value bits + dp
    d.write(0x20, 0xFF)
    assert d.read(0x20) == 0xFF
    d.write(0x20, 0x01)
    snap = d.snapshot()
    assert snap["enabled"] is True
    assert d.writes == 3 and d.reads == 2


def test_keyboard_peek_is_pure_and_ack_pops():
    kb = Keyboard()
    assert kb.read(0x00) == 0
    kb.press(65)
    kb.press(66)
    assert kb.read(0x00) & 1
    assert kb.read(0x0C) == 2
    for _ in range(3):
        assert kb.read(0x04) == 65        # PEEK never consumes
    assert kb.read(0x0C) == 2
    kb.write(0x08, 1)                     # ACK
    assert kb.read(0x04) == 66
    kb.write(0x08, 1)
    assert kb.read(0x00) == 0 and kb.read(0x0C) == 0


def test_keyboard_overflow_and_ctrl_irq():
    kb = Keyboard(depth=2)
    kb.press(1)
    kb.press(2)
    kb.press(3)
    assert kb.overflow is True
    assert kb.read(0x00) & 2              # full
    assert kb.irq_level is False          # CTRL gate still closed
    kb.write(0x10, 1)
    assert kb.irq_level is True
    kb.write(0x08, 1)
    kb.write(0x08, 1)
    assert kb.fifo == [] and kb.overflow is False


def test_buttons_edges_are_w1c_and_mask_irq():
    b = Buttons()
    b.set_mask(0b0101)
    assert (b.state, b.edge) == (0b0101, 0b0101)
    b.write(0x04, 0b0001)                 # clear one edge bit
    assert b.edge == 0b0100
    b.write(0x08, 0b0100)
    assert b.irq_level is True
    b.write(0x04, 0b0100)
    assert b.irq_level is False
    b.set_mask(0)                         # release: new edges latch
    assert b.edge == 0b0101


def test_timer_one_shot_and_periodic():
    t = Timer()
    t.write(0x04, 3)                      # compare
    t.write(0x08, 0b101)                  # run | irq (one-shot)
    for _ in range(3):
        t.tick(1)
    assert t.count == 3 and t.status == 1 and t.irq_level is True
    t.tick(1)
    assert t.ctrl & 1 == 0                # one-shot stops at match
    t.write(0x0C, 1)                      # W1C status
    assert t.status == 0

    p = Timer()
    p.write(0x04, 2)
    p.write(0x08, 0b111)                  # run | periodic | irq
    for _ in range(5):
        p.tick(1)
    assert p.count == 1                   # 5 counters, reload at 2
    assert p.status == 1 and p.irq_level is True


def test_timer_prescaler_divides_units():
    t = Timer()
    t.write(0x10, 4)                      # prescaler 4
    t.write(0x08, 0b001)                  # run
    t.tick(1)
    t.tick(1)
    t.tick(1)
    assert t.count == 0
    t.tick(1)
    assert t.count == 1
    t.tick(8)
    assert t.count == 3


def test_sound_duration_counts_down():
    s = Sound()
    s.write(0x00, 0b1111)                 # master: enabled + volume
    s.write(0x10, 440)                    # ch0 period
    s.write(0x1C, 2)                      # ch0 duration
    s.write(0x18, 0b1_0000)               # ch0 gate -> arms duration
    assert s.snapshot()["channels"][0]["left"] == 2
    s.tick(1)
    s.tick(1)
    assert s.channels[0]["ctrl"] & 0x10 == 0
    assert s.snapshot()["muted"] is False


def test_display_dirty_deltas_and_incremental_hash():
    d = Display(frame_cycles=4)
    before = d._hash
    d.write_fb(0, 0, 0x01010101)
    d.write_fb(0, 1, 0x02020202)
    d.write_word(0x104, 0x00FF_00FF)   # PALETTE[1]
    snap = d.snapshot()
    assert snap["framebuffers"][0]["dirty"] == [[0, 0x01010101], [1, 0x02020202]]
    assert snap["palette_updates"] == [[1, 0x00FF_00FF]]
    assert d._hash != before
    d.begin_cycle()                       # deltas are per-cycle
    assert d.snapshot()["framebuffers"][0]["dirty"] == []
    assert d.read_fb(0, 0) == 0x01010101  # content persists


def test_display_text_cursor_wraps_and_buffer_is_decoded():
    d = Display()
    d.write_word(0x00, 0x9)               # CTRL: enable | text
    assert d.snapshot()["text_mode"] is True
    d.write_word(0x18, (1 << 8) | 15)     # row 1, last column
    d.write_word(0x20, 0x0200 | ord('A'))  # fg 2
    assert d.text[31] == 0x0241
    assert d.read_word(0x18) == (2 << 8)   # wraps to row 2 column 0
    assert d.snapshot()["text_updates"] == [[31, 0x0241]]
    d.begin_cycle()
    assert d.snapshot()["text_updates"] == []
    assert d.read_text(31) == 0x0241       # content persists

    bank = DeviceBank()
    bank.write(0x0011_7000, 0x0142)        # TEXT BUFFER word 0
    assert bank.read(0x0011_7000) == 0x0142
    assert bank.display.text[0] == 0x0142
    assert bank.display.baseline()["text"][0] == 0x0142


def test_display_text_cursor_masks_and_out_reads_the_cursor_cell():
    d = Display()
    d.write_word(0x00, 0xFF)                 # CTRL only keeps 4 bits
    assert d.read_word(0x00) == 0xF
    d.write_word(0x18, (0xFF << 8) | 0x1F)   # row mod 12, column nibble
    assert d.read_word(0x18) == ((0xFF % 12) << 8) | 0xF

    d.write_word(0x18, 0)
    d.write_word(0x20, 0x0142)               # 'B', fg 1 -> cursor advances
    assert d.text[0] == 0x0142
    assert d.read_word(0x20) == 0            # reads the *next* cell
    d.write_word(0x18, 0)
    assert d.read_word(0x20) == 0x0142       # rewind reads the cell at cursor


def test_bank_text_window_bounds_hash_and_signature():
    bank = DeviceBank()
    last = TEXT_BASE + (TEXT_CELLS - 1) * 4
    bank.write(last, 0x0F41)
    assert bank.read(last) == 0x0F41
    assert bank.display.text[-1] == 0x0F41

    # The 768-byte window ends before PATTERN_BASE; the gap reads 0 and
    # drops writes instead of aliasing pattern memory.
    gap = TEXT_BASE + TEXT_CELLS * 4
    bank.write(gap, 0x1234)
    assert bank.read(gap) == 0
    assert bank.display.text[-1] == 0x0F41

    h = bank.display._hash
    bank.write(TEXT_BASE, 0x0141)
    assert bank.display._hash != h           # text is part of frame_hash
    sig = bank.display.signature()
    bank.display.write_word(0x18, 1)
    assert bank.display.signature() != sig   # and the cursor is signed too


def test_text_deltas_fold_until_flush_in_stream_mode():
    bank = DeviceBank()
    bank.set_hold_deltas(True)
    bank.write(TEXT_BASE, 0x0141)
    bank.begin_cycle()                       # held: do not clear deltas
    assert bank.snapshot()["display"]["text_updates"] == [[0, 0x0141]]
    bank.write(TEXT_BASE, 0x0142)
    assert bank.snapshot()["display"]["text_updates"] == [[0, 0x0142]]
    bank.flush_deltas()
    assert bank.snapshot()["display"]["text_updates"] == []
    assert bank.display.read_text(0) == 0x0142


def test_display_vblank_pulses_once_per_frame():
    d = Display(frame_cycles=2)
    d.write_word(0x00, 1)                 # CTRL: enable
    d.tick(1)
    assert d.snapshot()["vblank"] == 0
    d.tick(1)                             # frame boundary
    assert d.snapshot()["vblank"] == 1
    d.tick(1)
    assert d.snapshot()["vblank"] == 0


def test_irq_priority_global_enable_and_nesting():
    irq = IrqController()
    irq.write_word(0x20, 0x100)
    irq.write_word(0x24, 0x200)
    irq.update_pending(0b11)
    assert irq.request() is False         # global gate closed
    irq.write_word(0x04, (1 << 31) | 0b11)
    assert irq.selected() == 0            # lowest index wins
    assert irq.request_vector() == 0x100
    irq.update_pending(0b10)
    assert irq.selected() == 1
    assert irq.take(0x40, cycle=7) == 1
    assert irq.request() is False         # one-deep: no nesting
    assert irq.saved_pc == 0x40
    irq.return_from_irq()
    assert irq.request() is True and irq.returns == 1


# ── DeviceBank decode and time ───────────────────────────────────────
def test_bank_decodes_all_slots():
    bank = DeviceBank()
    bank.write(SEG7_BASE, 9)
    bank.write(KEYBOARD_BASE + 0x10, 1)
    bank.write(FB0_BASE + 8, 0x0A0B0C0D)
    bank.write(PATTERN_BASE + 4, 0x11223344)
    assert bank.read(SEG7_BASE) == 9
    assert bank.read(FB0_BASE + 8) == 0x0A0B0C0D
    assert bank.read(PATTERN_BASE + 4) == 0x11223344
    assert bank.contains(MMIO_BASE) and bank.contains(MMIO_END - 4)
    assert not bank.contains(MMIO_END) and not bank.contains(0)


def test_script_triggers_cycle_pc_and_commit():
    bank = DeviceBank(script=[
        {"at": {"cycle": 3}, "keyboard": {"key": 65, "down": True}},
        {"at": {"pc": 16}, "buttons": {"mask": 3}},
        {"at": {"commit": 5}, "seg7": {"digits": [7]}},
    ])
    assert bank.apply_due(2, 0) == []
    assert bank.apply_due(3, 0) == [0]
    assert bank.keyboard.fifo == [65]
    assert bank.apply_due(3, 1, pc=12, pc_end=20) == [1]
    assert bank.buttons.state == 3
    assert bank.apply_due(4, 4) == []
    assert bank.apply_due(4, 5) == [2]
    assert bank.seg7.digits[0] == 7
    assert bank.has_pending() is False
    assert bank.input_log == [[3, 0], [3, 1], [4, 2]]


def test_add_events_extends_the_script_for_live_input():
    bank = DeviceBank(script=[
        {"at": {"cycle": 1}, "buttons": {"mask": 1}},
    ])
    assert bank.apply_due(1, 0) == [0]
    added = bank.add_events([
        {"at": {"cycle": 4}, "keyboard": {"key": 66}},
        {"at": {"cycle": 6}, "buttons": {"mask": 2}},
    ])
    assert added == 2
    assert bank.apply_due(3, 0) == []
    assert bank.apply_due(4, 0) == [1]
    assert bank.keyboard.fifo == [66]
    assert bank.apply_due(6, 0) == [2]
    assert bank.buttons.state == 2
    assert bank.has_pending() is False
    assert bank.input_log == [[1, 0], [4, 1], [6, 2]]


def test_timer_clock_commits_mode():
    bank = DeviceBank(timer_clock="commits")
    bank.write(TIMER0_BASE + 0x08, 0b001)  # run
    bank.note_commits(3)
    bank.step()                            # 3 counter units
    assert bank.timers[0].count == 3
    bank.step()                            # nothing retired -> no advance
    assert bank.timers[0].count == 3


# ── DeviceBus ────────────────────────────────────────────────────────
def _drive(bus, *, addr=0, waddr=0, waddr_valid=0, wdata=0, wen=0):
    bus["addr"] = addr
    bus["waddr"] = waddr
    bus["waddr_valid"] = waddr_valid
    bus["wdata"] = wdata
    bus["wen"] = wen
    bus.evaluate()


def test_bus_mmio_store_does_not_alias_ram():
    backend = DataMemory()
    bus = DeviceBus(backend=backend)
    _drive(bus, addr=0, waddr=SEG7_BASE, waddr_valid=1, wdata=12, wen=1)
    bus.rising_edge()
    assert bus.bank.seg7.digits[0] == 12
    assert all(v == 0 for v in backend._mem[:32])   # RAM untouched
    # 0x105000 would wrap to word 5120 if it leaked into RAM.
    assert backend._mem[5120] == 0


def test_bus_store_mmio_while_read_addr_is_ram():
    """OoO commits stores while an unrelated load drives `addr`."""
    backend = DataMemory()
    backend._mem[1] = 0xDEADBEEF
    bus = DeviceBus(backend=backend)
    _drive(bus, addr=4, waddr=FB0_BASE, waddr_valid=1, wdata=0x01020304, wen=1)
    assert bus["rdata"] == 0xDEADBEEF           # plain load unaffected
    bus.rising_edge()
    assert bus.bank.display.read_fb(0, 0) == 0x01020304
    assert backend._mem[5120] == 0             # no RAM alias at 0x5000
    assert backend._mem[1] == 0xDEADBEEF


def test_bus_mmio_load_is_side_effect_free():
    backend = DataMemory()
    bus = DeviceBus(backend=backend)
    bus.bank.keyboard.press(0x41)
    writes_before = bus.bank.keyboard.writes
    for _ in range(5):
        _drive(bus, addr=KEYBOARD_BASE + 0x04)   # PEEK
        assert bus["rdata"] == 0x41
    assert bus.bank.keyboard.fifo == [0x41]
    assert bus.bank.keyboard.writes == writes_before


def test_bus_keeps_dmem_snapshot_contract():
    backend = DataMemory()
    bus = DeviceBus(backend=backend)
    _drive(bus, addr=0)
    state = bus.get_state()
    for key in ("addr", "rdata", "wdata", "wen", "write_addr",
                "memory", "memory_hi", "size", "window"):
        assert key in state
    assert {"cycle", "irq", "timer0", "timer1", "keyboard", "buttons",
            "seg7", "sound", "display"} <= set(state["devices"])
    assert isinstance(state["device_sig"], int)


def test_multiport_forwards_same_group_store_then_load():
    backend = MultiPortDataMemory(num_lanes=2)
    bus = MultiPortDeviceBus(num_lanes=2, backend=backend)
    bus["addr_0"], bus["wdata_0"] = SEG7_BASE, 5
    bus["mem_write_0"], bus["mem_read_0"] = 1, 0
    bus["addr_1"], bus["mem_write_1"], bus["mem_read_1"] = SEG7_BASE, 0, 1
    bus.evaluate()
    assert bus["rdata_1"] == 5
    assert all(v == 0 for v in backend._mem[:32])


def test_multiport_applies_lane_writes_in_order():
    backend = MultiPortDataMemory(num_lanes=2)
    bus = MultiPortDeviceBus(num_lanes=2, backend=backend)
    bus["addr_0"], bus["wdata_0"], bus["mem_write_0"] = SEG7_BASE, 3, 1
    bus["addr_1"], bus["wdata_1"], bus["mem_write_1"] = SEG7_BASE, 4, 1
    bus.evaluate()
    bus.rising_edge()
    assert bus.bank.seg7.digits[0] == 4
    assert bus.get_state()["devices_conflicts"] == 1


# ── end-to-end: demos, parity, interrupts ────────────────────────────
def _run_demo(rel, model, *, devices=True, cycles=2000, until_stable=True):
    path = os.path.join(PROGRAMS, rel)
    with open(path) as f:
        asm = f.read()
    return simulate(preset=f"{rel.split('/')[0]}/{model}", asm=asm,
                    cycles=cycles, devices=devices, until_stable=until_stable)


def test_seg7_counter_demo_parity_all_models():
    base = None
    for model in MODELS:
        r = _run_demo("riscv/devices/seg7_counter.asm", model)
        dev = r.cycles[-1]["dmem"]["devices"]
        sig = (tuple(r.memory), tuple(dev["seg7"]["digits"]))
        if base is None:
            base = sig
        assert sig == base, f"{model} diverged from single_cycle"
        assert dev["seg7"]["digits"][0] == 15


def test_display_bands_demo_parity_all_models():
    hashes = set()
    for model in MODELS:
        r = _run_demo("riscv/devices/display_bands.asm", model)
        assert all(v == 0 for v in r.memory)      # framebuffer is not RAM
        hashes.add(r.cycles[-1]["dmem"]["devices"]["display"]["frame_hash"])
    assert len(hashes) == 1 and hashes != {0}


def test_display_trace_carries_per_cycle_deltas():
    """The UI replays dirty deltas; they must survive into the snapshot.

    Regression: ``bank.step`` used to clear the display's dirty lists *after*
    the clock edge's stores landed, so every trace carried empty deltas and
    the browser window could never paint a frame.
    """
    r = _run_demo("riscv/devices/display_bands.asm", "single_cycle")
    fb_cycles = [c for c in r.cycles
                 if any(fb["dirty"] for fb in
                        c["dmem"]["devices"]["display"]["framebuffers"])]
    pal_cycles = [c for c in r.cycles
                  if c["dmem"]["devices"]["display"]["palette_updates"]]
    assert fb_cycles and pal_cycles
    first = fb_cycles[0]["dmem"]["devices"]["display"]["framebuffers"][0]
    assert first["dirty"][0] == [0, 0x01010101]


def test_display_sprites_demo_parity_all_models():
    base = None
    for model in MODELS:
        r = _run_demo("riscv/devices/display_sprites.asm", model)
        d = r.cycles[-1]["dmem"]["devices"]["display"]
        sig = (tuple(r.memory), tuple(d["oam"]), d["frame_hash"])
        if base is None:
            base = sig
        assert sig == base, f"{model} diverged from single_cycle"
    assert d["ctrl"] == 1
    assert d["oam"][:12] == [40, 20, 0, 8, 80, 20, 1, 9, 60, 56, 1, 8]
    pat = [p for c in r.cycles
           for p in c["dmem"]["devices"]["display"]["pattern_updates"]]
    assert len(pat) == 16 and pat[0] == [0, 0x11111111]


def test_infinite_bands_demo_recolours_the_palette_forever():
    r = _run_demo("riscv/devices/infinite_bands.asm", "single_cycle",
                  cycles=1500, until_stable=False)
    updates = [u for c in r.cycles
               for u in c["dmem"]["devices"]["display"]["palette_updates"]]
    assert len(updates) > 8
    assert all(i >= 1 for i, _ in updates)     # palette[0] stays the backdrop
    fb = [w for c in r.cycles
          for w in c["dmem"]["devices"]["display"]["framebuffers"][0]["dirty"]]
    assert fb[0] == [0, 0x01010101]
    assert fb[-1][0] > fb[0][0]                # painting moves down the screen
    # The palette keeps changing, so the frame hash never settles.
    hashes = {c["dmem"]["devices"]["display"]["frame_hash"]
              for c in r.cycles[-200:]}
    assert len(hashes) > 20


def test_infinite_bands_demo_runs_on_every_model():
    for model in MODELS:
        r = _run_demo("riscv/devices/infinite_bands.asm", model,
                      cycles=600, until_stable=False)
        d = r.cycles[-1]["dmem"]["devices"]["display"]
        assert d["frame_hash"] != 0, model


def test_sprite_buttons_demo_runs_on_every_model():
    spec = {"script": [{"at": {"pc": 8}, "buttons": {"mask": 2}}]}
    for model in MODELS:
        r = _run_demo("riscv/devices/sprite_buttons.asm", model,
                      devices=spec, cycles=800, until_stable=False)
        oam = r.cycles[-1]["dmem"]["devices"]["display"]["oam"]
        assert oam[3] == 8, model          # sprite 0 enabled
        assert oam[0] > 56, model          # "right" was held


def test_sprite_buttons_demo_moves_and_clamps():
    asm = open(os.path.join(PROGRAMS,
                            "riscv/devices/sprite_buttons.asm")).read()
    script = [{"at": {"cycle": 50}, "buttons": {"mask": 2}},
              {"at": {"cycle": 500}, "buttons": {"mask": 0}}]
    r = simulate(preset="riscv/single_cycle", asm=asm, cycles=800,
                 devices={"script": script}, until_stable=False)
    xs = [c["dmem"]["devices"]["display"]["oam"][0] for c in r.cycles]
    ys = [c["dmem"]["devices"]["display"]["oam"][1] for c in r.cycles]
    assert 56 in xs and xs[-1] > 56 and max(xs) <= 120
    assert ys[-1] == 44 and max(ys) == 44      # only "right" was held
    pals = [u for c in r.cycles
            for u in c["dmem"]["devices"]["display"]["palette_updates"]]
    assert [1, 0x00FFE066] in pals             # sprite colour is programmed
    assert [0, 0x11111111] in [u for c in r.cycles
                               for u in c["dmem"]["devices"]["display"]["pattern_updates"]]

    held = simulate(preset="riscv/single_cycle", asm=asm, cycles=6000,
                    devices={"script": [{"at": {"cycle": 10},
                                         "buttons": {"mask": 2}}]},
                    until_stable=False)
    assert held.cycles[-1]["dmem"]["devices"]["display"]["oam"][0] == 120


def test_sound_chord_demo_parity_all_models():
    base = None
    for model in MODELS:
        r = _run_demo("riscv/devices/sound_chord.asm", model)
        s = r.cycles[-1]["dmem"]["devices"]["sound"]
        sig = (tuple(r.memory), s["master"],
               tuple((c["period"], c["volume"], c["ctrl"])
                     for c in s["channels"]))
        if base is None:
            base = sig
        assert sig == base, f"{model} diverged from single_cycle"
    s = r.cycles[-1]["dmem"]["devices"]["sound"]
    assert s["master"] == 0x11 and not s["muted"]
    assert [c["period"] for c in s["channels"][:3]] == [1912, 1517, 1276]
    assert all(c["ctrl"] & 0x10 for c in s["channels"][:3])


def test_keyboard_demo_pc_trigger_is_model_independent():
    asm = open(os.path.join(PROGRAMS, "riscv/devices/keyboard_echo.asm")).read()
    spec = {"script": [{"at": {"pc": 8},
                        "keyboard": {"key": 0x41, "down": True}}]}
    for model in MODELS:
        r = simulate(preset=f"riscv/{model}", asm=asm, cycles=500,
                     devices=spec, until_stable=True)
        digits = r.cycles[-1]["dmem"]["devices"]["seg7"]["digits"]
        assert digits[1] == 0x1 and digits[2] == 0x4, model
        assert r.device_summary["input_events"] == 1


def test_keyboard_demo_rearms_for_each_key():
    """The echo demo loops back to ``wait``: a second key must overwrite SEG7."""
    asm = open(os.path.join(PROGRAMS, "riscv/devices/keyboard_echo.asm")).read()
    spec = {"script": [
        {"at": {"cycle": 5}, "keyboard": {"key": 0x41, "down": True}},
        {"at": {"cycle": 200}, "keyboard": {"key": 0x5B, "down": True}},
    ]}
    r = simulate(preset="riscv/single_cycle", asm=asm, cycles=600,
                 devices=spec, until_stable=True)
    dev = r.cycles[-1]["dmem"]["devices"]
    assert dev["seg7"]["digits"][1] == 0xB and dev["seg7"]["digits"][2] == 0x5
    assert dev["keyboard"]["fifo"] == []
    assert r.device_summary["input_events"] == 2


def test_buttons_demo_tracks_held_mask():
    asm = open(os.path.join(PROGRAMS, "riscv/devices/buttons_seg7.asm")).read()
    spec = {"script": [{"at": {"pc": 8}, "buttons": {"mask": 5}}]}
    r = simulate(preset="riscv/single_cycle", asm=asm, cycles=300,
                 devices=spec, until_stable=True)
    assert r.cycles[-1]["dmem"]["devices"]["seg7"]["digits"][0] == 5


@pytest.mark.parametrize("model", ["single_cycle", "configurable"])
def test_timer_demo_takes_and_returns_interrupts(model):
    r = _run_demo("riscv/devices/timer_irq.asm", model, cycles=400,
                  until_stable=False)
    dev = r.cycles[-1]["dmem"]["devices"]
    takes, returns = dev["irq"]["takes"], dev["irq"]["returns"]
    assert takes > 5
    assert takes - returns in (0, 1)          # at most one in flight
    assert r.registers[9] > 5                 # s1 counts handler entries
    assert r.registers[8] != 0                # saved PC captured once


@pytest.mark.parametrize("model", ["multicycle", "pipeline", "ooo",
                                   "superscalar"])
def test_timer_demo_has_no_interrupts_on_other_models(model):
    r = _run_demo("riscv/devices/timer_irq.asm", model, cycles=200,
                  until_stable=False)
    assert r.cycles[-1]["dmem"]["devices"]["irq"]["takes"] == 0


def test_arm_and_x86_seg7_demos_agree_across_models():
    for rel, reg in (("arm/devices/seg7_counter.asm", 5),
                     ("x86/devices/seg7_counter.asm", 2)):
        sigs = set()
        for model in MODELS:
            if rel.startswith("x86") and model == "superscalar":
                continue                     # illustrative-only for x86
            r = _run_demo(rel, model)
            assert r.registers[reg] == 16, f"{rel} [{model}]"
            assert all(v == 0 for v in r.memory), f"{rel} [{model}]"
            sigs.add((tuple(r.memory),
                      tuple(r.cycles[-1]["dmem"]["devices"]["seg7"]["digits"])))
        assert len(sigs) == 1, f"{rel}: models diverged"
        assert r.cycles[-1]["dmem"]["devices"]["seg7"]["digits"][0] == 15


def test_keyboard_text_demo_parity_all_models():
    spec = DEMO_INPUT["keyboard_text"]
    base = None
    for model in MODELS:
        r = _run_demo("riscv/devices/keyboard_text.asm", model,
                      devices=spec, cycles=600)
        sig = _device_sig(r)
        if base is None:
            base = sig
        assert sig == base, f"{model} diverged from single_cycle"
    assert r.cycles[-1]["dmem"]["devices"]["display"]["cursor"] == 1


@pytest.mark.parametrize("isa", ("arm", "x86"))
def test_keyboard_text_demo_parity_on_arm_and_x86(isa):
    spec = DEMO_INPUT["keyboard_text"]
    sigs = set()
    for model in MODELS:
        if isa == "x86" and model == "superscalar":
            continue                         # illustrative-only for x86
        r = _run_demo(f"{isa}/devices/keyboard_text.asm", model,
                      devices=spec, cycles=600)
        d = r.cycles[-1]["dmem"]["devices"]["display"]
        sigs.add((tuple(r.memory), d["frame_hash"], d["cursor"],
                  d["text_mode"]))
    assert len(sigs) == 1, f"{isa}: models diverged"
    assert d["cursor"] == 1 and d["text_mode"] is True


def test_keyboard_text_demo_echoes_on_every_isa():
    """Each ISA assembles a keyboard echo that types into the text layer."""
    spec = {"script": [{"at": {"pc": 8},
                        "keyboard": {"key": 0x41, "down": True}}]}
    for isa in ("riscv", "rv32e", "rv32im", "rv32em", "arm", "x86"):
        r = _run_demo(f"{isa}/devices/keyboard_text.asm", "single_cycle",
                      devices=spec, cycles=600)
        dev = r.cycles[-1]["dmem"]["devices"]
        cells = [u for c in r.cycles
                 for u in c["dmem"]["devices"]["display"]["text_updates"]]
        assert dev["display"]["text_mode"] is True, isa
        assert dev["display"]["cursor"] == 1, isa
        assert [0, 0x0141] in cells, isa          # 'A' with fg 1
        assert dev["keyboard"]["fifo"] == [], isa
        assert r.device_summary["input_events"] == 1, isa


# ── RISC-V variant profiles and compiled-C demos ─────────────────────
RISCV_PROFILES = ("riscv", "rv32e", "rv32im", "rv32em")
ALL_ISAS = ("riscv", "rv32e", "rv32im", "rv32em", "arm", "x86")
C_DEMOS = os.path.join(PROGRAMS, "c")

DEMO_INPUT = {
    "buttons_seg7": {"script": [{"at": {"pc": 8}, "buttons": {"mask": 5}}]},
    "keyboard_echo": {"script": [{"at": {"pc": 8},
                                  "keyboard": {"key": 0x5A, "down": True}}]},
    "keyboard_text": {"script": [{"at": {"pc": 8},
                                  "keyboard": {"key": 0x41, "down": True}}]},
    "sprite_buttons": {"script": [{"at": {"pc": 8},
                                   "buttons": {"mask": 2}}]},
}


def _device_sig(r):
    d = r.cycles[-1]["dmem"]["devices"]
    return (tuple(r.memory), tuple(d["seg7"]["digits"]),
            d["display"]["frame_hash"], d["display"]["cursor"],
            d["buttons"]["state"],
            tuple(d["keyboard"]["fifo"]), d["sound"]["master"],
            tuple((c["period"], c["volume"], c["ctrl"])
                  for c in d["sound"]["channels"]))


@pytest.mark.parametrize("demo", ["seg7_counter", "buttons_seg7",
                                  "keyboard_echo", "keyboard_text",
                                  "display_bands", "display_sprites",
                                  "sound_chord", "infinite_bands",
                                  "sprite_buttons"])
@pytest.mark.parametrize("isa", ("rv32e", "rv32im", "rv32em"))
def test_variant_device_demos_match_riscv(isa, demo):
    spec = DEMO_INPUT.get(demo)
    devices = spec if spec is not None else True
    base = _run_demo(f"riscv/devices/{demo}.asm", "single_cycle", devices=devices)
    got = _run_demo(f"{isa}/devices/{demo}.asm", "single_cycle", devices=devices)
    assert _device_sig(got) == _device_sig(base)


@pytest.mark.parametrize("isa", ("rv32e", "rv32im", "rv32em"))
def test_variant_timer_demo_takes_interrupts(isa):
    base = _run_demo("riscv/devices/timer_irq.asm", "single_cycle",
                     cycles=400, until_stable=False)
    got = _run_demo(f"{isa}/devices/timer_irq.asm", "single_cycle",
                    cycles=400, until_stable=False)
    assert tuple(got.memory) == tuple(base.memory)
    assert (got.cycles[-1]["dmem"]["devices"]["irq"]["takes"]
            == base.cycles[-1]["dmem"]["devices"]["irq"]["takes"] > 5)


# ── ARM and x86 device demos ─────────────────────────────────────────
DEVICE_DEMO_SET = (
    "seg7_counter", "keyboard_echo", "keyboard_text", "buttons_seg7",
    "display_bands", "display_sprites", "sound_chord", "infinite_bands",
    "sprite_buttons",
)


@pytest.mark.parametrize("isa", ALL_ISAS)
def test_every_isa_ships_every_device_demo(isa):
    """Device demos are ISA-agnostic: each profile ships the same set.

    x86's X86Fetch has no interrupt ports, so its timer demo is the polling
    ``timer_poll`` variant; every other ISA ships ``timer_irq``.
    """
    dev_dir = os.path.join(PROGRAMS, isa, "devices")
    for name in DEVICE_DEMO_SET:
        assert os.path.isfile(os.path.join(dev_dir, name + ".asm")), (
            f"{isa}: missing {name}.asm")
    timer = "timer_poll" if isa == "x86" else "timer_irq"
    assert os.path.isfile(os.path.join(dev_dir, timer + ".asm")), (
        f"{isa}: missing {timer}.asm")


@pytest.mark.parametrize("isa", ("arm", "x86"))
@pytest.mark.parametrize("demo", ("seg7_counter", "buttons_seg7",
                                  "keyboard_echo", "display_bands",
                                  "display_sprites", "sound_chord"))
def test_arm_x86_device_demos_match_riscv_state(isa, demo):
    """Same program, same device state: these demos write a deterministic
    sequence, so even the incremental frame hash must match riscv."""
    spec = DEMO_INPUT.get(demo)
    devices = spec if spec is not None else True
    base = _run_demo(f"riscv/devices/{demo}.asm", "single_cycle",
                     devices=devices)
    got = _run_demo(f"{isa}/devices/{demo}.asm", "single_cycle",
                    devices=devices)
    assert _device_sig(got) == _device_sig(base)
    assert all(v == 0 for v in got.memory)      # MMIO never aliases RAM


@pytest.mark.parametrize("isa", ("arm", "x86"))
def test_infinite_bands_on_arm_and_x86_recolours_the_palette(isa):
    r = _run_demo(f"{isa}/devices/infinite_bands.asm", "single_cycle",
                  cycles=2500, until_stable=False)
    updates = [u for c in r.cycles
               for u in c["dmem"]["devices"]["display"]["palette_updates"]]
    fb = [w for c in r.cycles
          for w in c["dmem"]["devices"]["display"]["framebuffers"][0]["dirty"]]
    assert len(updates) > 8, isa
    assert all(i >= 1 for i, _ in updates), isa    # palette[0] stays background
    assert fb[0] == [0, 0x01010101], isa
    assert fb[-1][0] > fb[0][0], isa               # painting moves down the screen


@pytest.mark.parametrize("isa", ("arm", "x86"))
def test_button_sprite_demo_steers_on_arm_and_x86(isa):
    spec = {"script": [{"at": {"pc": 8}, "buttons": {"mask": 2}},
                       {"at": {"cycle": 400}, "buttons": {"mask": 0}}]}
    r = _run_demo(f"{isa}/devices/sprite_buttons.asm", "single_cycle",
                  devices=spec, cycles=800, until_stable=False)
    oam = r.cycles[-1]["dmem"]["devices"]["display"]["oam"]
    assert oam[3] == 8, isa              # sprite 0 enabled
    assert 56 < oam[0] <= 120, isa       # "right" moved it, within the clamp
    assert oam[1] == 44, isa             # vertical position untouched


@pytest.mark.parametrize("model", ("single_cycle", "configurable"))
def test_arm_timer_demo_takes_and_returns_interrupts(model):
    r = _run_demo("arm/devices/timer_irq.asm", model, cycles=400,
                  until_stable=False)
    dev = r.cycles[-1]["dmem"]["devices"]
    assert dev["irq"]["takes"] >= 6
    assert dev["irq"]["returns"] >= 5
    assert r.registers[9] == 6           # X9 counts handler entries
    assert dev["timer0"]["ctrl"] == 0    # stopped on the sixth interrupt


@pytest.mark.parametrize("model", ("multicycle", "pipeline", "ooo",
                                   "superscalar"))
def test_arm_timer_demo_polls_on_other_models(model):
    r = _run_demo("arm/devices/timer_irq.asm", model, cycles=200,
                  until_stable=False)
    assert r.cycles[-1]["dmem"]["devices"]["irq"]["takes"] == 0


def test_x86_timer_demo_polls_six_matches_and_stops():
    r = _run_demo("x86/devices/timer_poll.asm", "single_cycle", cycles=1000)
    dev = r.cycles[-1]["dmem"]["devices"]
    assert r.registers[7] == 6           # EDI counts the six match events
    assert dev["timer0"]["ctrl"] == 0    # stopped on the sixth
    assert dev["irq"]["takes"] == 0      # X86Fetch has no interrupt ports


def test_configurable_ram_stores_commit_behind_the_device_bus():
    """Regression: ``gate_mem_wen`` settles AFTER ``dmem`` in the eval order.

    DeviceBus used to hand the RAM backend the phase-1 port copy, so on the
    configurable model the backend latched a stale ``wen``/``wdata`` and RAM
    stores vanished (compiled Core-C then looped forever on a stale stack).
    """
    prog = ("LUI sp, 16\nADDI sp, sp, -8\nADDI t0, x0, 5\n"
            "SW t0, 0(sp)\nLW t1, 0(sp)\nADDI a0, t1, 0\n"
            "halt: JAL x0, halt\n")
    for devices in (None, True):
        r = simulate(preset="riscv/configurable", asm=prog, cycles=100,
                     devices=devices, until_stable=False)
        assert r.reg("a0") == 5, f"devices={bool(devices)}"
        assert r.nonzero_memory() == {65528: 5}, f"devices={bool(devices)}"


@pytest.mark.parametrize("isa", ALL_ISAS)
def test_c_seg7_counter_demo_reaches_15(isa):
    src = open(os.path.join(C_DEMOS, "devices_seg7_counter.c")).read()
    r = compile_and_simulate(isa, "single_cycle", src, cycles=1000,
                             devices={"enabled": True}, until_stable=True)
    assert r.cycles[-1]["dmem"]["devices"]["seg7"]["digits"][0] == 15


@pytest.mark.parametrize("isa", ALL_ISAS)
def test_c_buttons_demo_mirrors_held_mask(isa):
    src = open(os.path.join(C_DEMOS, "devices_buttons_seg7.c")).read()
    spec = {"enabled": True,
            "script": [{"at": {"cycle": 5}, "buttons": {"mask": 5}}]}
    r = compile_and_simulate(isa, "single_cycle", src, cycles=2000,
                             devices=spec, until_stable=True)
    assert r.cycles[-1]["dmem"]["devices"]["seg7"]["digits"][0] == 5


@pytest.mark.parametrize("isa", ALL_ISAS)
def test_c_keyboard_demo_echoes_nibbles(isa):
    src = open(os.path.join(C_DEMOS, "devices_keyboard_echo.c")).read()
    spec = {"enabled": True,
            "script": [{"at": {"cycle": 5},
                        "keyboard": {"key": 0x5A, "down": True}}]}
    r = compile_and_simulate(isa, "single_cycle", src, cycles=2000,
                             devices=spec, until_stable=True)
    dev = r.cycles[-1]["dmem"]["devices"]
    assert dev["seg7"]["digits"][1] == 0xA and dev["seg7"]["digits"][2] == 5
    assert dev["keyboard"]["fifo"] == []


@pytest.mark.parametrize("isa", ALL_ISAS)
def test_c_keyboard_demo_echoes_every_key(isa):
    src = open(os.path.join(C_DEMOS, "devices_keyboard_echo.c")).read()
    spec = {"enabled": True,
            "script": [{"at": {"cycle": 5},
                        "keyboard": {"key": 0x41, "down": True}},
                       {"at": {"cycle": 800},
                        "keyboard": {"key": 0x5B, "down": True}}]}
    r = compile_and_simulate(isa, "single_cycle", src, cycles=2000,
                             devices=spec, until_stable=True)
    dev = r.cycles[-1]["dmem"]["devices"]
    assert dev["seg7"]["digits"][1] == 0xB and dev["seg7"]["digits"][2] == 0x5
    assert dev["keyboard"]["fifo"] == []
    assert r.device_summary["input_events"] == 2


@pytest.mark.parametrize("isa", ALL_ISAS)
def test_c_display_bands_demo_matches_asm_frame(isa):
    base = _run_demo("riscv/devices/display_bands.asm", "single_cycle")
    base_hash = base.cycles[-1]["dmem"]["devices"]["display"]["frame_hash"]
    src = open(os.path.join(C_DEMOS, "devices_display_bands.c")).read()
    r = compile_and_simulate(isa, "single_cycle", src, cycles=4000,
                             devices={"enabled": True}, until_stable=True)
    assert r.cycles[-1]["dmem"]["devices"]["display"]["frame_hash"] == base_hash


@pytest.mark.parametrize("isa", ALL_ISAS)
def test_c_infinite_bands_demo_recolours_palette(isa):
    src = open(os.path.join(C_DEMOS, "devices_infinite_bands.c")).read()
    r = compile_and_simulate(isa, "single_cycle", src, cycles=4000,
                             devices={"enabled": True}, until_stable=False)
    ups = [u for c in r.cycles
           for u in c["dmem"]["devices"]["display"]["palette_updates"]]
    assert len(ups) >= 3 and all(i >= 1 for i, _ in ups)


@pytest.mark.parametrize("isa", ALL_ISAS)
def test_c_sprite_buttons_demo_tracks_buttons(isa):
    src = open(os.path.join(C_DEMOS, "devices_sprite_buttons.c")).read()
    spec = {"enabled": True,
            "script": [{"at": {"cycle": 100}, "buttons": {"mask": 2}},
                       {"at": {"cycle": 2000}, "buttons": {"mask": 0}}]}
    r = compile_and_simulate(isa, "single_cycle", src, cycles=3000,
                             devices=spec, until_stable=False)
    xs = [c["dmem"]["devices"]["display"]["oam"][0] for c in r.cycles]
    assert 56 in xs and xs[-1] > 56 and max(xs) <= 120
    pals = [u for c in r.cycles
            for u in c["dmem"]["devices"]["display"]["palette_updates"]]
    assert [1, 0x00FFE066] in pals


@pytest.mark.parametrize("isa", ALL_ISAS)
def test_compiled_c_demo_parity_across_models(isa):
    # ooo/superscalar are excluded: compiled Core-C on riscv/arm needs the
    # link register, and x86 superscalar is illustrative only (see AGENTS.md).
    src = open(os.path.join(C_DEMOS, "devices_seg7_counter.c")).read()
    sigs = set()
    for model in ("single_cycle", "multicycle", "configurable", "pipeline"):
        r = compile_and_simulate(isa, model, src, cycles=4000,
                                 devices={"enabled": True}, until_stable=True)
        dev = r.cycles[-1]["dmem"]["devices"]
        sigs.add((tuple(r.memory), tuple(dev["seg7"]["digits"])))
    assert len(sigs) == 1


# ── API surface ──────────────────────────────────────────────────────
@pytest.fixture()
def client():
    from api.app import app
    app.config.update(TESTING=True)
    return app.test_client()


def _post(client, path, body):
    return client.post(path, data=json.dumps(body),
                       content_type="application/json")


def test_harness_cli_devices_flag(capsys):
    from sim.harness import main
    path = os.path.join(PROGRAMS, "riscv/devices/seg7_counter.asm")
    rc = main(["--preset", "riscv/single_cycle", "--asm", path,
               "--cycles", "200", "--devices", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["devices_enabled"] is True
    assert "device_summary" in out

    rc = main(["--preset", "riscv/single_cycle", "--asm", path,
               "--cycles", "200", "--devices"])
    text = capsys.readouterr().out
    assert rc == 0 and "devices:" in text and "seg7" in text


def test_api_simulate_exposes_devices(client):
    data = _post(client, "/simulate", {
        "preset": "riscv/single_cycle", "cycles": 60, "input_mode": "asm",
        "asm_text": "LUI t0, 0x105\nADDI t1, x0, 7\nSW t1, 0(t0)\n",
        "devices": {"enabled": True},
    }).get_json()
    assert data["devices_enabled"] is True
    assert data["device_summary"]["frame_hash"] == 0
    dev = data["cycles"][-1]["dmem"]["devices"]
    assert dev["seg7"]["digits"][0] == 7
    assert data["cycles"][-1]["dmem"]["device_sig"]


def test_api_devices_off_by_default(client):
    data = _post(client, "/simulate", {
        "preset": "riscv/single_cycle", "cycles": 10, "input_mode": "asm",
        "asm_text": "ADDI x1, x0, 1\n",
    }).get_json()
    assert "devices_enabled" not in data
    assert "devices" not in data["cycles"][-1]["dmem"]


@pytest.mark.parametrize("devices", [
    "yes",
    {"enabled": "yes"},
    {"script": [{"keyboard": {"key": 65}}]},              # no 'at'
    {"script": [{"at": {"cycle": -1}, "keyboard": {"key": 65}}]},
    {"script": [{"at": {"cycle": 1}, "keyboard": {"key": 300}}]},
    {"script": [{"at": {"cycle": 1}, "buttons": {"mask": 256}}]},
    {"script": [{"at": {"cycle": 1}}]},                   # empty payload
    {"timer_clock": "seconds"},
])
def test_api_rejects_bad_devices_spec(client, devices):
    r = _post(client, "/simulate", {
        "preset": "riscv/single_cycle", "cycles": 10, "input_mode": "asm",
        "asm_text": "ADDI x1, x0, 1\n", "devices": devices,
    })
    assert r.status_code == 400
    assert "error" in r.get_json()


def test_api_presets_advertise_devices(client):
    data = client.get("/presets").get_json()
    assert data["devices"] is True


@pytest.mark.parametrize("isa", RISCV_PROFILES)
def test_api_examples_list_device_demos(client, isa):
    catalog = client.get("/examples").get_json()
    devices = catalog.get(isa, {}).get("devices")
    assert devices is not None, isa
    names = {item["name"] for item in devices["items"]}
    assert {"seg7_counter", "keyboard_echo", "keyboard_text",
            "buttons_seg7", "display_bands", "display_sprites", "timer_irq",
            "sound_chord", "infinite_bands", "sprite_buttons"} <= names


@pytest.mark.parametrize("isa", ("arm", "x86"))
def test_api_examples_list_arm_x86_device_demos(client, isa):
    catalog = client.get("/examples").get_json()
    names = {item["name"] for item in catalog[isa]["devices"]["items"]}
    expected = set(DEVICE_DEMO_SET)
    expected.add("timer_poll" if isa == "x86" else "timer_irq")
    assert expected <= names
