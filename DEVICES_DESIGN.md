# External devices — design plan

**Status: proposed, not implemented.** This document is the architecture plan for
memory-mapped I/O (MMIO) in the simulator: a bus that fronts data memory, a set
of teaching-grade devices (display with sprites, 8-digit indicator, keyboard,
button block, sound generator, timers), polling access first and interrupt
access second. The user-facing documentation is written **after** the device
interface exists (see [§12](#12-documentation-after-implementation)).

Related docs: `GRAPHICS_DESIGN.md` (GPU, separate and untouched),
`CACHE_DESIGN.md` (cache timing rules), `AGENTS.md` (invariants).

---

## 1. Where devices sit in the machine

The simulator is Harvard-style: a read-only `InstructionMemory` and a 64 KB,
word-addressed `DataMemory` (`sim/components/memory/dmem.py`). Both start at
address 0, DMEM wraps its index at `(addr >> 2) % 16384`, and there is no
self-modifying code (`README.md`, "Memory model").

Devices therefore hang off the **data path only**:

```
                       ┌─────────────┐        ┌──────────────────────────┐
 fetch.pc ───────────► │ Instruction │        │ DeviceBus                │
                       │ Memory      │        │  decode(addr)            │
                       └─────────────┘        │   ├─ MMIO window → device│
                                              │   └─ else → RAM backend  │
 alu.result / store_commit.addr ────────────► │        (plain / cached / │
                                              │         multi-port)      │
                                              └──────────────────────────┘
```

Two hard rules:

1. **Decode before the wrap.** `DataMemory` maps any address modulo 64 KB, so an
   address of `0x0001_0008` currently *aliases* RAM word 2. The bus must claim
   its window before the backend ever sees the address. This is also what keeps
   every existing program bit-identical: non-MMIO addresses are forwarded
   untouched, wrap and all.
2. **Devices are not cached.** The bus decodes first, so MMIO never enters
   `CachedDataMemory`. Programmers must treat device registers as
   non-cacheable — which is free here, because the cache sits *behind* the bus.

Instruction memory, the compiler's memory map (globals `[0, 2032)`,
`PRINT_ADDR = 2040`, stack down from `65528`) and the cache are all unchanged.

---

## 2. Bus mechanics

### 2.1 Composition, not subclassing

`DeviceBus` **contains** its RAM backend and mirrors the current dmem port
surface (`addr`, `waddr`, `waddr_valid`, `wdata`, `wen`, `rdata`) plus optional
`mem_read` / `stall` / `ready` (declared always, meaningful only when the
backend is timed). It delegates:

- `evaluate()` → if `addr` is in the MMIO window, `rdata = device.read(off)`;
  otherwise `rdata = backend.read(addr)` (combinational, as today).
- `rising_edge()` → if the effective write address (`waddr` when
  `waddr_valid`, else `addr`) is in the window, `device.write(off, wdata)`;
  otherwise `backend.write(...)`.
- `get_state()` → backend snapshot **merged** with `"devices"`, keeping the
  `"memory"`, `"memory_hi"`, `"size"`, `"window"`, `"addr"`, `"rdata"`,
  `"wdata"`, `"wen"`, `"write_addr"` keys the UI and contract tests depend on.
- Properties `_mem`, `_size`, `timing_enabled`, `use_mem_read_port`, `cache`
  delegate to the backend, so `SimResult.memory`, `/simulate` cache stats and
  the single-cycle cache-timing gate keep working.

Presets already accept `dmem=` on all 36 combinations
(`sim/isa/*/presets/*.py`), so **Phase M1 needs zero preset edits** — the
harness injects `DeviceBus(ram=...)` exactly where `CachedDataMemory` goes
today. Only interrupts (M3) touch preset wiring.

`MultiPortDeviceBus` mirrors `MultiPortDataMemory` (`addr_i`, `wdata_i`,
`wen_i`, `rdata_i`, …) with two documented rules:

- Reads stay combinational and side-effect free, so every lane may read.
- Writes apply in lane order at the clock edge. Two lanes writing the **same**
  MMIO word in one cycle is not a real single-ported register file; the bus
  applies them in lane order and bumps a `conflicts` counter in its state.
  Device-touching programs are expected to keep MMIO stores to lane 0; the
  parity suite pins exactly that (and a test asserts `conflicts == 0`).

### 2.2 Access width

Stores and loads are **word-granular end to end** (decoders emit `SW`/`LW`
semantics; `DataMemory` has a 32-bit `wdata` and no byte enables). Device
registers are therefore 32-bit, 4-byte aligned. Framebuffer words pack four
8-bit pixels. `SB`/`SH` decode to the same word store today; if byte enables
are ever added, the bus interface grows a `be` mask — out of scope.

### 2.3 Bounded snapshots

`get_state()` must stay JSON-safe and small (`AGENTS.md` invariant 3):

- Register banks and FIFOs are emitted in full (tens of words).
- The framebuffer (12 KB) is emitted as a **running hash + dirty words since
  the previous snapshot**, plus a full frame (`base64`, palette indices) at
  cycle 0 and every `FRAMEBUFFER_KEYFRAME = 250` cycles. Dirty traffic is
  bounded by store throughput (≤ N words/cycle), not by frame size.
- The UI reconstructs any scrub position from the nearest keyframe + deltas;
  parity tests compare the frame hash.

---

## 3. Address map

Base **`0x0010_0000` (1 MiB)**, a 1 MiB window in 4 KiB slots. `0x100000` is
cheap to build on every ISA with existing encoders:

| ISA | construction |
|---|---|
| RISC-V | `LUI rd, 0x100` (fixed addresses such as SEG7 `0x0010_5000` need only `LUI rd, 0x105`) |
| ARM | `MOVZ Xd, 0x100000` — the assembler's two-operand `MOVZ` picks `hw=1` automatically |
| x86 | `MOV eax, 0x00100000` (5 bytes) |

| Range | Device | Notes |
|---|---|---|
| `0x0010_0000` | IRQ controller | pending / enable / vectors / return |
| `0x0010_1000` | TIMER0 | |
| `0x0010_2000` | TIMER1 | |
| `0x0010_3000` | KEYBOARD | FIFO + peek/ack |
| `0x0010_4000` | BUTTONS | 8 buttons, edge latches |
| `0x0010_5000` | SEG7 | 8-digit hex indicator |
| `0x0010_6000` | SOUND | 4 channels |
| `0x0010_7000` | DISPLAY control | palette, sprite table, text layer, status |
| `0x0011_0000` | FRAMEBUFFER 0 | 128×96, 8 bpp = 12 KiB |
| `0x0011_4000` | FRAMEBUFFER 1 | double buffer |
| `0x0011_7000` | TEXT BUFFER | 16×12 cells, char + fg/bg palette index |
| `0x0011_8000` | SPRITE PATTERNS | 256 tiles × 8×8 4 bpp = 8 KiB |

Unmapped offsets inside the window read 0 and ignore writes (documented, not an
error). Addresses outside `[0x0010_0000, 0x0020_0000)` behave exactly as today.

---

## 4. Device reference

All offsets are **byte** offsets from the device base; all fields 32-bit words.
`RO` = read-only from software, `RW` = read/write, `W1C` = write 1 to clear.

### 4.1 IRQ controller — `0x0010_0000`

| Off | Name | Access | Meaning |
|---|---|---|---|
| `0x00` | `PENDING` | RO | bit per source; 0=irq0 … 7=irq7 |
| `0x04` | `ENABLE` | RW | per-source enable mask (bit 31 = global enable) |
| `0x08` | `STATUS` | RO | `{bit0 in_service, bit1 any_pending, bits8.. source_index}` |
| `0x0C` | — | — | reserved, reads 0 |
| `0x10` | `SAVED_PC` | RO | PC the current handler will return to (mirrored from fetch for debug) |
| `0x14` | `RET` | W | any write performs the return (see §6) |
| `0x20`..`0x3C` | `VECTOR[0..7]` | RW | handler address per source |

The table lives in the controller's own registers, not in RAM: fetch has no
data-memory read path, so hardware vectoring must produce the handler address
without a load. Software writes eight words at startup; the controller drives
the selected entry straight to fetch.

Sources: `0 TIMER0`, `1 TIMER1`, `2 KEYBOARD`, `3 BUTTONS`, `4 DISPLAY vblank`,
`5 SOUND channel-done`, `6..7` spare. Pending is level-triggered from the
device's own cause flag, so clearing the device cause clears `PENDING`.

### 4.2 Timers — `0x0010_1000`, `0x0010_2000`

| Off | Name | Access | Meaning |
|---|---|---|---|
| `0x00` | `COUNT` | RO | cycles (or retire ticks — §7.2) since start |
| `0x04` | `COMPARE` | RW | match value |
| `0x08` | `CTRL` | RW | bit0 run, bit1 periodic, bit2 irq-enable |
| `0x0C` | `STATUS` | RO + W1C | bit0 match flag |
| `0x10` | `PRESCALER` | RW | divide clock by 1..4096 |

On `COUNT == COMPARE`: flag set, IRQ (if enabled), and either reload to 0
(periodic) or stop.

### 4.3 Keyboard — `0x0010_3000`

| Off | Name | Access | Meaning |
|---|---|---|---|
| `0x00` | `STATUS` | RO | bit0 data_ready, bit1 fifo_full, bit2 overflow |
| `0x04` | `PEEK` | RO | oldest keycode — **no side effect** |
| `0x08` | `ACK` | W | pop the oldest key |
| `0x0C` | `LEVEL` | RO | FIFO occupancy (depth 8) |
| `0x10` | `CTRL` | RW | bit0 IRQ on key press |

Reads are pure by design: in OoO a load executes speculatively, and in the
pipeline the address bus is shared by all ALU results, so a "pop on read"
register would be consumed by wrong-path or non-load traffic. Consume with
`PEEK` then `ACK` (a store, hence ordered and non-speculative).

### 4.4 Buttons — `0x0010_4000`

| Off | Name | Access | Meaning |
|---|---|---|---|
| `0x00` | `STATE` | RO | bitmap of held buttons |
| `0x04` | `EDGE` | RO + W1C | latched press/release since last clear |
| `0x08` | `IRQ_MASK` | RW | per-button interrupt enable |

### 4.5 8-digit indicator — `0x0010_5000`

`DIGITS[0..7]` at `0x00..0x1C` (bits 0-3 hex value, bit 4 decimal point),
`CTRL` at `0x20` (bit0 enable, bits 4-7 brightness). Writing a digit word
updates exactly one digit — convenient for the UI, which also shows a
seven-segment rendering.

### 4.6 Sound — `0x0010_6000`

`MASTER` at `0x00` (bit0 enable, bits 1-4 volume). Four channel blocks at
`0x10 + 0x10*i`:

| Off | Name | Meaning |
|---|---|---|
| `+0x00` | `PERIOD` | tone period in cycles |
| `+0x04` | `VOLUME` | 0-15 |
| `+0x08` | `CTRL` | bits 0-1 waveform (square / triangle / noise / saw), bits 2-3 duty, bit 4 enable |
| `+0x0C` | `DURATION` | cycles to play, 0 = until disabled |

Audio is presentation-only: the browser synthesizes it with WebAudio from the
register state during live playback. Nothing about audio is architectural, so
it never affects parity.

### 4.7 Display — `0x0010_7000`, frame buffers, sprite patterns

| Off | Name | Access | Meaning |
|---|---|---|---|
| `0x00` | `CTRL` | RW | bit0 enable, bit1 fb_sel, bit2 vblank irq |
| `0x04` | `STATUS` | W1C | bit0 vblank flag |
| `0x08` | `FRAME` | RO | frame counter |
| `0x0C` | `SCROLL_X` | RW | |
| `0x10` | `SCROLL_Y` | RW | |
| `0x14` | `FRAME_CYCLES` | RW | cycles per frame (default 1000) |
| `0x100`..`0x4FF` | `PALETTE[0..255]` | RW | `0x00RRGGBB` |
| `0x800`..`0x9FF` | `OAM[32]` | RW | 4 words/sprite: X, Y, TILE, ATTR |

Framebuffer: `128×96`, 8 bpp, row-major, 32 words per row. Pixel `(x, y)` =
word `y*32 + (x >> 2)`, byte `x & 3` (little-endian). Two buffers; `fb_sel`
chooses the one presented, giving flicker-free double buffering.

Sprites: 32 entries, 8×8, 4 bpp from `SPRITE_PATTERNS` (256 tiles, 32 bytes
each), attr bits = flip-x, flip-y, reserved (bit 2), enable. Compositing is
**client-side** from the framebuffer + OAM + pattern memory. There is no
hardware blitter in the simulator: "sprite hardware" here is a documented,
deterministic layer model, and `frame_hash` covers the composed pixels so
parity tests still see sprite changes.

Vblank is deterministic: a frame is `FRAME_CYCLES` CPU cycles, the flag is set
for one cycle at each boundary, and the optional IRQ is level for that cycle.

---

## 5. Software access — polling

Core-C can talk to MMIO **today**; no compiler change is needed for polling.
Verified against the current compiler:

```c
int main() {
    int seg7 = 0x105000;          /* SEG7 DIGITS[0]  */
    int btn  = 0x104000;          /* BUTTONS STATE   */
    int i;
    for (i = 0; i < 16; i = i + 1) {
        *seg7 = i;
        while (*btn == 0) { }     /* spin until any button is held */
    }
    return 0;
}
```

compiles (RISC-V) to `LUI t0, 0x105` / `LUI t0, 0x104` for the two MMIO bases
and ordinary `SW`/`LW` through those pointers, and the same shape works on ARM
and x86. Hand-written assembly demo programs for every device live in
`programs/<isa>/devices/`.

Practical notes for programs:

- Build the base once per function and keep it in a local — each full address
  costs two instructions on RISC-V.
- Everything is word-sized; use shifts to pack/unpack the framebuffer or SEG7
  digits.
- Polling keyboard: `PEEK`/`ACK`, never a "pop on read" register (§4.3).

---

## 6. Interrupts

### 6.1 The convention (shared by all six ISAs)

There is no CSR file in this simulator and x86's model has **no CALL/RET**, so
interrupts use one uniform, hardware-mediated convention:

1. Software writes the eight handler addresses into `IRQ.VECTOR[0..7]`, then
   sets `IRQ_ENABLE`.
2. A source asserts; the controller selects the **lowest-numbered** pending
   enabled source (fixed priority = source index).
3. The fetch unit redirects to `VECTOR[src]`, latches the PC it did not
   execute (`SAVED_PC`), and enters `in_service`.
4. The handler clears the device cause (`STATUS` W1C, `ACK`, …) and ends with a
   single store to `IRQ_RET`. Hardware restores the PC and leaves
   `in_service`.

Because the return is a **store**, it needs only an address and a value — it
works identically on RISC-V, RV32E, ARM and x86-without-CALL/RET, is ordered
in OoO (store commit), and cannot be used accidentally as a jump.

**Take rule:** `global_enable ∧ ∃pending∧enabled ∧ ¬irq_block ∧ ¬ret_pending`,
and **`branch_taken` wins** (a redirecting branch is older than the
interrupting moment); the interrupt is retried next cycle. `in_service` blocks
a second take until `RET`, so a level-pending source cannot re-interrupt its
own handler. Nesting is **not** supported in v1 (documented limitation).

### 6.2 Precise point, per model

The interrupt is taken at the **fetch PC**, i.e. the next instruction that has
not been executed. Every older instruction completes; every younger one is
discarded. The per-model `irq_block` qualifier is the only difference:

| Model | `irq_block` (= do not take) | Front-end action | Saved PC |
|---|---|---|---|
| `single_cycle` | 0 | none | `fetch.pc` |
| `configurable` | `¬cyc_ctrl.commit` | none | `fetch.pc` |
| `multicycle` | `¬cyc_ctrl.commit` | none | `fetch.pc` |
| `pipeline` | `hazard_det.stall` | flush `if_id`, `id_ex` | `fetch.pc` |
| `ooo` | `¬rob.empty` | drain, then redirect | `fetch.pc` |
| `superscalar` | front-end `stall` | squash the fetch group | `fetch.pc` |

Costs differ by design (1 cycle single-cycle, up to an instruction budget in
multicycle, 2 flush bubbles in the pipeline, a ROB drain in OoO). Cycle counts
may differ; **committed state may not** — that is the parity contract, now
extended to device state (§7.4).

### 6.3 Wiring

`SimpleFetch` grows optional ports (unwired inputs default to 0, so all presets
keep working untouched):

- inputs: `irq_req`, `irq_vector`, `irq_block`, `ret_req`
- outputs: `irq_taken`, `irq_saved_pc`

Precedence in `rising_edge`: `branch_taken` > `stall` > `ret_req` >
`irq_taken` > `predict_taken` > `pc+4`. Two properties follow: an interrupt
never abandons a stalled instruction, and a return deferred by a hazard is
level-held by the bus and retried.

When a preset is built with devices, one shared helper
(`sim/components/devices/wiring.py: attach_devices(builder, bus)`) adds:

- `bus.irq_req → fetch.irq_req`, `bus.irq_vector → fetch.irq_vector`
- `fetch.irq_taken → bus.irq_ack`
- `fetch.irq_saved_pc → bus.saved_pc` (read-only `IRQ.SAVED_PC` mirror)
- OoO: `rob.empty` inverted → `fetch.irq_block` (a tiny `Not` wrapper); the
  other models leave it unwired
- pipeline: `fetch.irq_taken → if_id.flush`, `→ id_ex.flush`

That helper is called from the preset when `devices` is passed, so all 18
concrete preset modules (6 models × 3 ISA families; RV32E/IM/EM inherit) gain
one optional kwarg and one call, not new datapath code.

---

## 7. Determinism, parity, snapshots

### 7.1 Why determinism needs a policy

Inputs arrive from wall-clock in a real machine. A simulator that injects "key
pressed at cycle 400" would deliver it at a *different program point* in
single-cycle vs multicycle vs OoO, and the parity contract (identical final
registers and memory) would depend on timing — which is exactly what this
project forbids.

### 7.2 Input scripts

`/simulate` (and `sim.harness.simulate`) accept an optional script:

```json
"devices": {
  "enabled": true,
  "script": [
    {"at": {"commit": 40}, "keyboard": {"key": 65, "down": true}},
    {"at": {"commit": 44}, "keyboard": {"key": 65, "down": false}},
    {"at": {"commit": 90}, "buttons": {"mask": 1}},
    {"at": {"cycle": 120}, "buttons": {"mask": 0}}
  ],
  "timer_clock": "commits"
}
```

- `{"commit": N}` fires after the N-th **committed write** (a register or data
  write — `regfile.wen | dmem.wen`, which is the same program-order event in
  every model) so scripts land at the same program point in all 36 presets.
  This is what parity tests use.
- `{"cycle": N}` is wall-clock-style and used by the UI for live interaction;
  it is *not* parity-safe and is documented as such.
- `timer_clock: "commits"` makes timers count committed writes instead of
  cycles. Realistic devices tick on cycles (default); the deterministic mode
  exists so timer-IRQ programs can be compared across models. Both modes are
  in the pinning tests.

The runner applies due events **before** `cpu.tick()`, never mid-cycle.
Devices therefore observe input at an unambiguous clock boundary.

### 7.3 `run_to_completion`

`_arch_signature` (`sim/runner_v2.py`) treats architectural quiet as
completion. A polling program waiting on a key is architecturally quiet for
hundreds of cycles and would be declared "completed" after 64. When a device
script or an enabled timer is present, the signature **includes the device
state hash**, so waiting is not confusion with completion. A timer-enabled
program with `run_to_completion` therefore runs to the cap unless it parks in a
state that also quiesces its timers — documented, and the UI uses an explicit
cycle count for device runs.

### 7.4 Extended parity contract

For every preset and every device program:

- final registers and data memory are identical to `single_cycle` (unchanged),
- `devices` register state is identical,
- `frame_hash` (composed framebuffer + OAM + palette) is identical,
- the applied input-event log is identical (asserted, not assumed).

MMIO is non-cacheable by construction; a single-cycle run with cache timing and
devices is part of the matrix.

---

## 8. API, harness, runner

- `sim/harness.py`: `build_cpu(..., devices=None)`, `simulate(..., devices=None)`,
  `SimResult.devices` property. When `devices` is set, the preset is built
  with `dmem=DeviceBus(ram=<plain|cached|multiport>)` and the device script is
  attached.
- `api/app.py` `/simulate`:
  - `devices`: `{enabled, script, timer_clock}` validated at the boundary
    (unknown device name, malformed trigger, out-of-range values → `400
    {"error": ...}`), consistent with the existing route contract.
  - response gains `"devices"` per-cycle state (inside the `dmem` snapshot) and
    a final `"device_summary"` (`frame_hash`, IRQ counts, conflict count).
  - device runs may need more cycles than the current demo programs; the
    existing `MAX_CYCLES` clamp stays, and a too-short run is the client's
    error (no silent extension).
- `/presets` advertises `"devices": true` so the UI can show the workspace
  only where it is supported (it is uniform across presets, so this is a
  policy flag, not a per-model feature).
- No `/step` endpoint (invariant): interactive input re-runs `/simulate` with an
  extended script.

---

## 9. UI

The device workspace is **one floating, non-blocking window per device**, opened
from a **Devices** menu in the toolbar (same pattern as the Full Memory window:
draggable header, native CSS resize, Escape to close, z-order on focus). Each
window can be opened and closed independently:

- **Display** — `<canvas>` 512×384 scaled from 128×96; renders FB, palette,
  sprites (composited from OAM + patterns) for the scrubbed cycle. Clicking
  the canvas does not inject input; input comes from the keyboard/button
  windows.
- **Keyboard** — a focusable area that captures keydown/keyup and turns them
  into script events; a QWERTY map is documented in the help popover.
- **Buttons** — 8 labelled buttons; a click toggles that button in the held
  mask (injected as a script event).
- **SEG7** — seven-segment rendering of the 8 digits.
- **Sound** — mixer panel, muted by default, WebAudio synthesis during live
  playback only (the Play click is the audio gesture).
- **Timers** — one card per timer with count / compare / prescaler, run and
  match chips, and a progress bar.
- **IRQ** — global enable, in-service source, saved PC, takes/returns, the
  pending/enable masks per source, vectors, and a short IRQ log so "with and
  without interrupts" is observable side by side.

Live input flow: the windows keep an event log (`{at: {cycle: N}}` plus the
current edited program), re-POST `/simulate` on every input (debounced), and
land on the new final cycle so the effect is visible; the log resets when the
program text changes. Runs are milliseconds, so this stays snappy without a
`/step` endpoint. Device state arrives per cycle — framebuffers as dirty
`[word, value]` deltas replayed from cycle 0 — so scrubbing shows historical
device state, exactly like the memory window.

A plain Run with any device window open jumps to the final cycle (the window is
otherwise showing the pre-run, empty snapshot). The Program Lab gets the 7-seg
and display windows read-only in the first cut;
interactive input lands in the main simulator first.

---

## 10. Testing plan

- **Bus unit tests** (`tests/test_devices_bus.py`): decode boundaries, RAM
  forwarding untouched (including the modulo wrap above 64 KB that still
  applies outside the window), unmapped offsets, `get_state` shape/JSON/bounds,
  `SimResult.memory` still populated, cache stats pass-through.
- **Device unit tests**: each register bank, timer match/periodic/prescaler,
  keyboard FIFO overflow and PEEK/ACK ordering, button edges, SEG7, sound,
  palette/OAM/pattern writes, framebuffer pack/unpack, vblank cadence, dirty
  words + keyframes, `frame_hash` stability.
- **Polling parity** (`tests/test_devices_parity.py`): the 36-preset matrix on
  device programs (SEG7 counter, framebuffer fill, keyboard poll) — final
  regs/DMEM/devices/frame hash equal to the single-cycle oracle; input log
  identical; superscalar `conflicts == 0`.
- **Interrupt tests** (`tests/test_devices_interrupts.py`): timer IRQ
  increments a counter in a loop; keyboard IRQ; mask on/off; `in_service`
  prevents re-entry; RET restores the exact PC; handler in C on RISC-V/ARM and
  in assembly on x86 (no CALL/RET there); per-model `irq_block` behavior
  (OOO takes only on ROB-empty — asserted by cycle traces, not just final
  state).
- **Determinism**: same script twice → byte-identical snapshots; commit-keyed
  script produces the same event order in every model.
- **Cache interaction**: `single_cycle` + cache timing + devices — device
  traffic visible, no fill/eviction for MMIO, `cache_stats` unchanged for pure
  RAM programs.
- **API contract**: `tests/test_api_devices.py` mirrors the cache tests —
  validation errors are 400, response keys exist, and every `getElementById`
  used by the new JS resolves in the template.
- **UI**: selector/asset existence tests in the style of `test_lab_page.py`.

---

## 11. Milestones

Each milestone is independently verifiable and leaves the suite green.

| # | Deliverable | Exit criteria |
|---|---|---|
| **M0** | This plan | Approved |
| **M1** | `DeviceBus` + `MultiPortDeviceBus`, SEG7, BUTTONS, KEYBOARD; harness/API injection; read-only UI panel | All 36 presets unchanged with `devices=None`; polling parity green; API 400s |
| **M2** | TIMER0/1, IRQ controller registers, scripted input (commit + cycle keys) | Device demos in Core-C; timer polling parity; **no interrupts yet** |
| **M3** | Interrupts: fetch ports, `attach_devices` helper, per-model `irq_block`, flush wiring, `ret_req`; C handler demos | Interrupt parity across the 6 models; x86 assembly handler; OOO drain pinned |
| **M4** | DISPLAY: frame buffers, palette, OAM, patterns, vblank; canvas + sprite compositing; dirty/keyframe snapshots | Frame hash parity; scrub shows historical frames; double buffering flicker-free |
| **M5** | SOUND + WebAudio; live input capture with re-simulation; IRQ log panel | Interacting with a demo changes its run; sound mute-safe |
| **M6** | Docs (§12), `programs/devices/` examples per ISA, README + AGENTS recipes | Docs reviewed; full suite green |

M1–M2 are pure additions (new files + injection points). M3 is the only
phase that edits preset datapaths, and it is gated by the existing parity
suites.

---

## 12. Documentation after implementation

The user-facing documentation requested alongside this plan, written once the
interface is stable:

1. `DEVICES.md` — user guide: address map, register tables (copied from §3–4
   with the final values), polling examples in C/asm per ISA, interrupt
   convention and a complete worked handler, sound/display programming notes,
   and the known limits (no nesting, no byte access, MMIO bypasses the cache,
   timer clock modes).
2. `README.md` — a Highlights bullet and a link to `DEVICES.md`.
3. `AGENTS.md` — recipes: "add a device" (register bank + bus decode + state +
   tests), "add a preset wiring hook", and the parity rule for device state.
4. `/simulate` script format documented next to the existing cache knobs, with
   the commit-vs-cycle trigger distinction spelled out.

---

## 13. Decisions taken and open questions

Defaulted in this plan (say the word to change them):

- **Bus in front of RAM**, MMIO base `0x0010_0000`, 64 KB RAM untouched.
  Rationale: zero behavior change for existing programs, no compiler relayout.
- **Word-granular registers**, 8 bpp framebuffer, client-side sprite
  compositing.
- **One-deep interrupt servicing, no nesting**, return via a store to `IRQ_RET`.
- **Fixed priority = source index**, 8-word vector table in the controller's
  registers (fetch has no data path to read a RAM table).
- **Timers default to cycles**, with a commit-tick mode for parity tests.

Worth a look before M3:

- Whether the handler table should eventually support more than 8 sources, or
  a RAM-side table (which would require a fetch-visible data read port — the
  reason it is not the default).
- Whether `run_to_completion` should accept a "done marker" device register so
  timed/IRQ programs can stop deterministically.
- Whether the Program Lab should get interactive input in M5 or stay read-only
  until after the docs.
