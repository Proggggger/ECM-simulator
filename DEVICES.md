# Memory-Mapped Devices — User Guide

The simulator has an optional **memory-mapped I/O** bank: SEG7 display, buttons,
keyboard, two timers, a sound generator, a framebuffer display with sprites, and
an interrupt controller. When the bank is off (the default) nothing changes — the
data path is the plain 64 KB RAM. When it is on, addresses inside
**`0x0010_0000`–`0x001F_FFFF`** decode to devices *before* the RAM wrap, so an
MMIO access can never read or corrupt RAM.

This file is the practical guide; [DEVICES_DESIGN.md](DEVICES_DESIGN.md) has the
rationale and the cycle-level contract.

## Enabling it

Python:

```python
from sim.harness import simulate

r = simulate(preset="riscv/single_cycle",
             asm=open("programs/riscv/devices/seg7_counter.asm").read(),
             cycles=200, until_stable=True,
             devices={"enabled": True})          # or just True

print(r.device_summary)                            # frame hash, IRQ counts…
print(r.cycles[-1]["dmem"]["devices"]["seg7"])     # any cycle's device state
```

Command line:

```bash
python3 -m sim.harness --preset riscv/single_cycle \
    --asm programs/riscv/devices/seg7_counter.asm \
    --cycles 200 --devices
```

HTTP `POST /simulate`:

```json
{
  "preset": "riscv/single_cycle",
  "input_mode": "asm",
  "asm_text": "LUI t0, 0x105\nADDI t1, x0, 7\nSW t1, 0(t0)\n",
  "devices": {
    "enabled": true,
    "timer_clock": "cycles",
    "frame_cycles": 1000,
    "script": [
      {"at": {"cycle": 30},  "keyboard": {"key": 65, "down": true}},
      {"at": {"commit": 12}, "buttons":  {"mask": 5}},
      {"at": {"pc": 32},     "seg7":     {"digits": [1, 2, 3]}}
    ]
  }
}
```

The response then carries `"devices_enabled": true`, a top-level
`"device_summary"`, and, for every cycle, `dmem.devices` (the full device
snapshot) plus `dmem.device_sig` (the architectural signature used by parity and
settle detection). Bad specs return `400 {"error": …}`.

## Reaching devices from Core-C

Core-C has no casts, so the compiler exposes two builtins for raw word access:

```c
poke(0x00105000, 15);            // store: SEG7 DIGITS[0] = 15
int d = peek(0x00105000);        // load: pure, side-effect free
```

Both compile on every backend (riscv, rv32e, rv32im, rv32em, arm, x86) and work
for any word-aligned address, not just MMIO. `peek()` takes one argument and
`poke()` two; a user-defined function with the same name shadows the builtin, so
existing programs cannot break. Device reads stay pure, so speculative loads are
harmless.

## Address map

| Address | Device | Notes |
|---|---|---|
| `0x0010_0000` | IRQ controller | pending / enable / vectors / return |
| `0x0010_1000` | TIMER0 | |
| `0x0010_2000` | TIMER1 | |
| `0x0010_3000` | KEYBOARD | 8-entry FIFO, PEEK/ACK |
| `0x0010_4000` | BUTTONS | 8 buttons, edge latches |
| `0x0010_5000` | SEG7 | 8-digit hex indicator |
| `0x0010_6000` | SOUND | 4 channels |
| `0x0010_7000` | DISPLAY | control, palette, OAM |
| `0x0011_0000` | FRAMEBUFFER 0 | 3072 words, 4 pixels each |
| `0x0011_4000` | FRAMEBUFFER 1 | second buffer (select with DISPLAY CTRL) |
| `0x0011_7000` | TEXT BUFFER | 192 words, 16×12 cells of 8×8 pixels |
| `0x0011_8000` | PATTERN MEMORY | 2048 words = 256 tiles × 8 rows |

Rules:

- **Word granular.** Every register is a 32-bit word at a 4-byte-aligned offset;
  the datapath has no byte enables.
- **Reads are pure.** Loads never pop FIFOs, clear flags, or advance time, so
  speculative and wrong-path loads are harmless (the OoO model relies on this).
  The keyboard consumes input only with a store to `ACK`.
- **Writes land at the clock edge** and appear in the snapshot one cycle later,
  exactly like RAM.
- Unmapped offsets inside the window read 0 and ignore writes.
- Same-address store→load ordering inside one superscalar group is honoured, but
  keep MMIO stores on lane 0: two lanes writing the same device word in one
  cycle is flagged as a conflict.

## Register reference

All offsets are relative to the device base. Bit positions are inclusive.

### SEG7 — `0x0010_5000`

| Offset | Register | Access | Meaning |
|---|---|---|---|
| `0x00..0x1C` | `DIGITS[0..7]` | RW | bits 0–3 value (hex digit), bit 4 decimal point |
| `0x20` | `CTRL` | RW | bit 0 enable, bits 4–7 brightness |

### BUTTONS — `0x0010_4000`

| Offset | Register | Access | Meaning |
|---|---|---|---|
| `0x00` | `STATE` | RO | currently held mask (bit *n* = button *n*) |
| `0x04` | `EDGE` | RO / W1C | latched press/release edges since last clear |
| `0x08` | `IRQ_MASK` | RW | which edges raise an interrupt |

### KEYBOARD — `0x0010_3000`

| Offset | Register | Access | Meaning |
|---|---|---|---|
| `0x00` | `STATUS` | RO | bit 0 data ready, bit 1 FIFO full, bit 2 overflow |
| `0x04` | `PEEK` | RO | oldest key code (pure read) |
| `0x08` | `ACK` | W | any write pops the oldest entry |
| `0x0C` | `LEVEL` | RO | FIFO depth (0–8) |
| `0x10` | `CTRL` | RW | bit 0 IRQ enable (level while non-empty) |

Typical loop: read `STATUS` until `bit0`, `LW` from `PEEK`, then `SW` any value
to `ACK`.

### TIMER0 / TIMER1 — `0x0010_1000`, `0x0010_2000`

| Offset | Register | Access | Meaning |
|---|---|---|---|
| `0x00` | `COUNT` | RO | current count |
| `0x04` | `COMPARE` | RW | match value |
| `0x08` | `CTRL` | RW | bit 0 run, bit 1 periodic, bit 2 IRQ enable |
| `0x0C` | `STATUS` | RO / W1C | bit 0 match flag |
| `0x10` | `PRESCALER` | RW | ticks per count increment (default 1) |

`COUNT` increments while running. On reaching `COMPARE` the match flag sets;
one-shot mode stops the timer, periodic mode reloads and continues. Write 1 to
`STATUS` to clear the flag.

Timers advance one unit per **CPU cycle** by default. With
`"timer_clock": "commits"` they advance per *architectural register commit*
instead, which makes timer programs time-model-independent (the same program
point on every preset, superscalar included).

### SOUND — `0x0010_6000`

| Offset | Register | Access | Meaning |
|---|---|---|---|
| `0x00` | `MASTER` | RW | bit 0 enable, bits 1–4 volume |
| `0x10 + 0x10·n` | `PERIOD` | RW | channel *n* half-period in units |
| `0x14 + 0x10·n` | `VOLUME` | RW | 0–15 |
| `0x18 + 0x10·n` | `CTRL` | RW | bit 4 gate (writing 1 retriggers) |
| `0x1C + 0x10·n` | `DURATION` | RW | units until the gate clears; 0 = forever |

Channels 0–3. The registers are the whole architectural interface: the browser
synthesizes square waves from them **only during Play** (a user gesture, which
satisfies autoplay policy). Frequency ≈ `1e6 / PERIOD` Hz.

### DISPLAY — `0x0010_7000`

| Offset | Register | Access | Meaning |
|---|---|---|---|
| `0x00` | `CTRL` | RW | bit 0 enable, bit 1 select FB1, bit 2 vblank IRQ, bit 3 text layer |
| `0x04` | `STATUS` | RO | bit 0 vblank |
| `0x08` | `FRAME` | RO | frame counter |
| `0x0C` | `SCROLL_X` | RW | present scroll offset |
| `0x10` | `SCROLL_Y` | RW | |
| `0x14` | `FRAME_CYCLES` | RW | cycles per frame (default 1000) |
| `0x18` | `TEXT_CURSOR` | RW | `row << 8 \| col`, row 0–11, col 0–15 |
| `0x20` | `TEXT_OUT` | RW | write: cell at cursor, then auto-advance; read: cell at cursor |
| `0x100..0x4FF` | `PALETTE[0..255]` | RW | `0x00RRGGBB`, palette index 0 is transparent *for sprites* |
| `0x800..0x9FF` | `OAM[0..31]` | RW | 4 words per sprite: `X, Y, TILE, ATTR` |

Framebuffer: 128×96 pixels, 8 bits per pixel, 4 pixels packed per word
(low byte = leftmost). `FRAMEBUFFER 0/1` at `0x0011_0000` / `0x0011_4000`,
3072 words each. Vblank pulses for one cycle every `FRAME_CYCLES`.

Text layer (`CTRL` bit 3): 16×12 cells of 8×8 pixels cover the framebuffer
exactly. A cell word is `char | fg << 8 | bg << 12`; `char` is the low byte,
`fg`/`bg` are palette indices, and `bg` 0 lets the framebuffer show through.
The glyph font lives in the UI (the model stores only cell words), and the
cursor is drawn as an underscore under `TEXT_CURSOR`. Cells can be written
through `TEXT_OUT` (one cell per store, auto-advancing with row wrap) or
directly through the 192-word `TEXT BUFFER` at `0x0011_7000`
(word *i* = row *i*÷16, column *i*%16).

Sprites (composited in the UI, no hardware blitter): 8×8 pixels, 4 bits per
pixel, tile `TILE` uses pattern words `TILE*8 … TILE*8+7` at `0x0011_8000`;
pixel 0 is transparent; `ATTR` bits: 0 flip-X, 1 flip-Y, 2 reserved, 3 enable.
Sprites draw in OAM order.

### IRQ controller — `0x0010_0000`

| Offset | Register | Access | Meaning |
|---|---|---|---|
| `0x00` | `PENDING` | RO | bit per source |
| `0x04` | `ENABLE` | RW | bit per source, **bit 31 = global enable** |
| `0x08` | `STATUS` | RO | bit 0 in service, bit 1 any pending, bits 8–15 current source |
| `0x10` | `SAVED_PC` | RO | PC the handler will return to |
| `0x14` | `RET` | W | any write performs the interrupt return |
| `0x20..0x3C` | `VECTOR[0..7]` | RW | handler address per source (word-aligned) |

Sources, fixed priority (lowest index first): `0` timer0, `1` timer1,
`2` keyboard, `3` buttons, `4` vblank, `5` sound, `6–7` spare.

Single-cycle and configurable models take **precise interrupts** (the fetch unit
redirects to the vector, saving the interrupted PC; a store to `RET` restores
it). One interrupt is in service at a time — no nesting. All other models poll
the same registers and never take an interrupt, so interrupt code should also
work as a polling loop if it must run everywhere. On x86 the variable-length
`X86Fetch` has no interrupt ports at all, so even `single_cycle`/`configurable`
x86 poll; `programs/x86/devices/timer_poll.asm` is that form of the timer demo.

> A tight `BEQ x0, x0, loop` blocks interrupt acceptance forever, because a taken
> branch has priority at the clock edge. Put a `NOP` (or any non-branch
> instruction) in the idle loop, as `timer_irq.asm` does.

## Input scripts

`script` entries run *before* the clock edge whose trigger matches:

| Trigger | Fires when |
|---|---|
| `{"at": {"cycle": N}}` | wall-clock cycle N (used by the UI for live input) |
| `{"at": {"pc": N}}` | the fetch group about to issue is `[N, N+4)` — model-independent |
| `{"at": {"commit": N}}` | N architectural register commits have happened — model-independent |

Payloads (one per event, non-empty):

```json
{"keyboard": {"key": 65, "down": true}}   // key 0..255; down false = release
{"buttons": {"mask": 5}}                  // held mask 0..255
{"seg7": {"digits": [1, 2, 3]}}           // up to 8 values 0..255
```

While events remain unfired, settle detection keeps the run alive, so a program
that spins waiting for input gets the full cycle budget instead of being
declared finished after 64 quiet cycles.

## Demo programs

| File | Shows |
|---|---|
| `programs/riscv/devices/seg7_counter.asm` | count 0–15 on the SEG7 indicator |
| `programs/riscv/devices/buttons_seg7.asm` | mirror the held button mask onto SEG7 |
| `programs/riscv/devices/keyboard_echo.asm` | PEEK/ACK nibble echo, re-armed after every key |
| `programs/riscv/devices/keyboard_text.asm` | PEEK/ACK echo of each key as a character on the text layer |
| `programs/riscv/devices/timer_irq.asm` | periodic TIMER0 interrupt, six handler entries, `RET` |
| `programs/riscv/devices/display_bands.asm` | palette + framebuffer colour bands |
| `programs/riscv/devices/display_sprites.asm` | pattern tiles, OAM sprites, flip-X |
| `programs/riscv/devices/sound_chord.asm` | three gated channels (C5/E5/G5) |
| `programs/riscv/devices/infinite_bands.asm` | eight bands recoloured from an xorshift PRNG forever |
| `programs/riscv/devices/sprite_buttons.asm` | OAM sprite driven by BUTTONS 0–3 (left/right/up/down) |
| `programs/rv32e/devices/*.asm` | the same ten demos on the 16-register RV32E profile |
| `programs/rv32im/devices/*.asm` | the same ten demos on RV32IM |
| `programs/rv32em/devices/*.asm` | the same ten demos on RV32EM |
| `programs/arm/devices/*.asm` | all ten demos on AArch64; `infinite_bands` drifts an additive colour ramp because the subset has no shift/multiply |
| `programs/x86/devices/*.asm` | all ten demos on IA-32; the timer demo is `timer_poll` (X86Fetch has no interrupt ports) |
| `programs/c/devices_seg7_counter.c` | Core-C: count 0–15 through `poke()` |
| `programs/c/devices_buttons_seg7.c` | Core-C: held button mask -> SEG7 |
| `programs/c/devices_keyboard_echo.c` | Core-C: `peek()`/ACK loop, echo both nibbles per key |
| `programs/c/devices_display_bands.c` | Core-C: palette + colour bands (needs ~3k cycles on ARM/x86) |
| `programs/c/devices_infinite_bands.c` | Core-C: bands recoloured forever (drifts colours; never settles) |
| `programs/c/devices_sprite_buttons.c` | Core-C: `peek()` BUTTONS, move/clamp an OAM sprite |

All bounded RISC-V demos are parity-checked across the six execution models:
with the same input script they commit identical registers and data memory, and
identical device state. The deterministic ARM and x86 demos are additionally
checked against the RISC-V state on `single_cycle` — identical registers, empty
RAM, and the same incremental framebuffer hash. The two infinite demos
(`infinite_bands`, `sprite_buttons`) are smoke-tested on every model instead —
they never settle, so a fixed cycle count retires a different number of
instructions per model and their device state is pinned per model, not across
models. The timer demo's IRQ counts are the exception by design — only
`single_cycle`/`configurable` take interrupts, and x86 polls even there. The
compiled Core-C demos run on
every ISA profile and are parity-checked on
`single_cycle`/`multicycle`/`configurable`/`pipeline` (compiled RISC-V/ARM code
inherits the documented OoO link-register gap, so `ooo` is out of scope there).

## The floating device windows

Click **Devices** in the toolbar to open the launcher, then open any of the seven
windows. Each is independent — its own floating window with a draggable header,
native resize (bottom-right corner), a close button, and Escape to close the
focused one. Windows raise on focus; the launcher closes on an outside click.

- **Display** paints the framebuffer + sprites for the scrubbed cycle and shows
  a palette strip. When `CTRL` bit 3 is set it draws the 16×12 text layer over
  the framebuffer (glyphs come from the client's monospace font) and marks the
  cursor cell.
- **Keyboard**: click the capture area, then type. Keys are appended to the
  input script at the scrubbed cycle and the run is re-simulated (debounced);
  in an Unlimited (live) run they are injected into the running session for
  the next cycle instead, without restarting it.
- **Buttons**: pads are momentary — held only while the mouse button (or a
  mapped key) is down. With the window selected, arrows drive B0–B3
  (left/right/up/down), Space/Enter drive B4/B5, Z/X drive B6/B7, and digits
  1–8 drive B0–B7. In an Unlimited run the mask is live (a tap is held for one
  tick so the program sees it); in a fixed trace a click scripts a 64-cycle
  pulse at the scrubbed cycle and the player lands inside it. Hold several pads
  at once in an Unlimited run.
- **SEG7** renders the eight digits as seven-segment SVGs.
- **Timers** show count/compare/prescaler with RUN / PER / IRQ / MATCH chips.
- **Sound** shows the mixer; press Play to hear it (audio is synthesized only
  while playing).
- **IRQ** shows global enable, in-service source, saved PC, pending/enable masks,
  vectors, and a log of takes.

After a plain Run the scrubber starts at cycle 0, so Next/Prev step through the
trace normally with device windows open. Injecting input re-runs the program:
a keystroke lands on the final cycle, a button click lands inside its pulse, so
the result is visible; scrub back from there. Scripted input is cleared
automatically when you edit the program text.

## Snapshot shape

Per cycle, `dmem.devices` contains `irq`, `timer0`, `timer1`, `keyboard`,
`buttons`, `seg7`, `sound`, `display`, `inputs` (events applied this cycle), and
`retired` (architectural word commits). The display is the only device whose
bulk state is delta-encoded to keep responses bounded:

- `framebuffers[buf].dirty` — `[[word, value], …]` written this cycle
- `palette_updates`, `pattern_updates`, `text_updates` — `[[index, value], …]`
- `oam` — all 32 words (small, and sprites need it every cycle)
- `text_mode` / `cursor` — `CTRL` bit 3 and `row << 8 | col`
- `frame_hash` — incremental content hash over framebuffers, palette, OAM,
  patterns, and text cells

The UI replays the deltas from cycle 0, so any scrub position reconstructs the
exact frame with bounded data per cycle.

## Limitations

- Interrupts are precise on `single_cycle` and `configurable` only; other models
  poll. This is architectural (fetch-time redirect), not a bug.
- `x86/superscalar` remains illustrative-only, as everywhere else.
- Word-granular access only; no byte or halfword MMIO.
- The cache never sees device traffic (the bus masks those lanes), so MMIO is
  uncached on every model.
- Sound is presentation-only; timing/quality depends on the browser audio
  backend, and the register state is the authoritative model.
