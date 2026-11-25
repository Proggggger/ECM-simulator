# Architecture Simulator — Multi-ISA CPU Simulator & C Compiler

> **Fork:** This repository is a fork of
> [blakecragen/architecture_simulator](https://github.com/blakecragen/architecture_simulator).

A pure-Python, **zero-dependency core** CPU simulator that shows how source code
becomes machine code and how that code actually executes on hardware. It pairs a
**from-scratch retargetable C compiler** with a **cycle-accurate microarchitecture
simulator** and an interactive web UI that renders the datapath, registers, and
memory **one clock at a time**.

It models **36 configurations**: **6 ISA profiles** — RISC-V RV32I, RV32E
(16 registers), RV32IM and RV32EM (hardware multiply/divide), ARM AArch64, and
x86 IA-32 — × **6 execution models** — single-cycle, multicycle, configurable
(per-class cycle budgets), 5-stage pipeline, out-of-order Tomasulo, and N-wide
superscalar. All ISAs use **real instruction encodings**, and the RISC-V
profiles enforce their own register files and extensions (RV32I rejects M
instructions, RV32E rejects x16+).

![Out-of-order (Tomasulo) datapath](OoO_img1.png)

## Highlights

- **Cycle-accurate microarchitecture simulator** built on a custom Port / Wire /
  clocked-component framework. Reusable hardware blocks (fetch, decode, regfile,
  ALU, branch, memory, writeback, pipeline registers, ROB / reservation stations /
  register-alias table) are wired into a CPU via a fluent builder that advances
  one clock per tick and emits a per-cycle state snapshot.
- **Out-of-order execution** implements Tomasulo with a reorder buffer,
  reservation stations, and register renaming; the **superscalar** model is
  N-wide with multi-port memory so independent memory ops scale with lane width.
- **Retargetable C compiler** (`sim/compiler/`): a from-scratch lexer → parser →
  AST → per-ISA code generator with backends for **RISC-V (RV32I/RV32E and
  their M-enabled variants), ARM, and x86** that emit the simulator's own real
  machine code. Supports functions and recursion,
  arrays and pointers, globals, and full expression / control-flow lowering.
- **Real assemblers** (`sim/assembler/`): two-pass per-ISA assemblers producing
  real encodings, including x86 variable-length byte encoding with automatic
  short/near branch relaxation.
- **Interactive web UI**: a live SVG block diagram of the datapath plus register
  and memory views, scrubbable cycle by cycle. The program listing highlights the
  active line and scrolls to follow it, and a floating, non-blocking **Full
  Memory** window dumps the entire address space as a compact hex grid (8 words
  per row, non-zero / changed / currently-written words marked, optional
  non-zero-only mode, draggable and resizable, with Data/Instructions tabs). A **Program
  Lab** provides source-level stepping (into / over / out), breakpoints on C
  lines, a call-stack breadcrumb, and a `print()` console — showing exactly how
  compiled C flows through the pipeline.
- **Memory-mapped devices**: an optional MMIO bank (SEG7, buttons, keyboard,
  two timers, sound, a 128×96 framebuffer display with palette/OAM sprites, and
  an 8-source interrupt controller) decoded ahead of the RAM wrap. Each device
  has its own floating, closable window — keyboard/button input is injected back
  into the run at the scrubbed cycle, and timer interrupts are precise on the
  single-cycle and configurable models. Demos in assembly and Core-C
  (`programs/*/devices/`, `programs/c/devices_*.c`); see [DEVICES.md](DEVICES.md).
- **Cross-model "Compile & Race"** grid: cycles-to-completion for the same
  program across every ISA and execution model, parity-checked against a
  single-cycle oracle.
- **6,700+ test cases** enforcing cross-model correctness — every model's
  committed register and memory state is validated against the single-cycle
  oracle for every ISA profile.

![Superscalar datapath](superScaler_1.png)

## Quickstart

The core simulator needs nothing but Python 3; Flask is only for the web UI/API.

```bash
pip install -r requirements.txt      # flask, flask-cors (gunicorn for prod)

# Run the server -> http://127.0.0.1:5051   (appctl.py is the single entry point)
python3 appctl.py                    # == 'appctl.py run'; --host/--port/--debug

# Run the full test suite
python3 appctl.py test               # forwards args to pytest, e.g. '-k riscv'
```

Open <http://127.0.0.1:5051> for the simulator, or `/lab` for the Program Lab
(Core-C editor ↔ generated assembly ↔ live mini-CPU).

### Playback and timing

A run is precomputed: `POST /simulate` returns the complete per-cycle trace, and
Prev / Next / Play / the slider only index into it (there is no per-cycle
`/step` endpoint; Unlimited mode uses chunked `/live/tick` polling instead).

- **Playback speed** is in trace cycles per second: `1×` = 2.5 c/s, up to
  `Max` ≈ 3600 c/s. High rates advance several cycles per animation frame, so
  intermediate frames are skipped visually — the state shown for any cycle is
  exact, and playback speed never changes results.
- **Auto cycles** runs to completion and stops after 64 architecturally quiet
  cycles; explicit runs are capped at 2,000 cycles and auto runs at 10,000. A
  trace that stops early means the program settled (or a polling loop went
  quiet), not that it was truncated.
- **Budget** (`100`–`2,000`, or **Unlimited**) sets the explicit run length.
  Unlimited opens a *live session* instead of precomputing a trace:
  `POST /live/start` builds the CPU once, and the page polls `POST /live/tick`
  for chunks while the server keeps advancing the same machine. The browser
  keeps a rolling window of the most recent snapshots (900, or one whole tick
  when a larger speed setting raises it, so memory stays bounded however long
  it runs); cycle labels stay absolute and
  scrubbing works inside the retained window. Sessions are in-memory: idle
  ones expire after ~2 minutes, at most 8 are kept, and the deployment must run
  a single worker (the default gunicorn config does). Devices stay live too —
  each chunk carries a full framebuffer/palette/pattern baseline so the
  display window stays correct after the window slides, though scrubbing back
  inside a live window may show the most recent completed frame rather than
  the exact pixels of that older cycle. Device input in an Unlimited run
  (`POST /live/event`) is queued onto the running CPU for its next cycle —
  keystrokes and button presses never restart the session.
- **Live speed** (`1×`/`2×`/`4×`/`Max`) picks the chunk size and poll delay:
  300 cycles every 200 ms up to 2,000 cycles as soon as the previous chunk
  returns. **Snapshot mode** picks what each chunk returns: *full history*
  keeps a state per cycle (exact scrubbing) and grows its window to at least
  one whole chunk (1,200 / 2,000 states at the fast settings), so the chunk's
  display baseline is never trimmed away; *stream* builds only the chunk's
  final state and folds every device write since the previous tick into it.
  Stream mode is roughly 5× faster (state building dominates a live tick) and
  keeps a 120-state window; its slider then steps in whole chunks.
- **Emulated timing** is separate from playback: cycle counts are not wall-clock
  time. The Configurable model's cycle-class costs and clock period (its
  `time_model`) are what express relative hardware timing; playback speed only
  changes how fast you watch.

## Architecture

- **`sim/component/`** — the framework: `Port`/`ComponentBase` (declare I/O and
  combinational/clocked behavior), `Wire` (connect `src.port → dst.port`), and
  `CPUBuilder` (fluent `.add()/.wire()/.set_eval_order().build()`). `CPU.tick()`
  propagates wires, evaluates components in topological order, then clocks every
  component on the rising edge.
- **`sim/components/`** — shared hardware: ALU, branch (+ predictors), fetch,
  memory, regfile, writeback, pipeline registers, OoO (ROB/RS/RAT), superscalar,
  multicycle.
- **Memory model** — instruction and data memory are separate components with
  independent address spaces, both starting at byte 0 (Harvard-style): instruction
  memory is read-only and loaded once from the program, data memory is 64 KB
  (16,384 word-addressed words). Code can never be read as data or modified, so
  there is no self-modifying code and no fetch/data aliasing. Real RV32I is von
  Neumann (one address space); the split is a deliberate teaching simplification.
- **`sim/isa/<arch>/`** — per-ISA decoder, constants, config, and the six
  execution-model presets. The **decoder is the single hot-swap point** between
  ISAs: every decoder exposes a common superset of control signals, so the
  execution models never change when the ISA does. The RISC-V variants share
  one parameterized core (register count, zero register, extension set).
- **`sim/compiler/`** — the Core-C compiler (lexer, parser, AST, per-ISA codegen).
- **`sim/assembler/`** — per-ISA two-pass assemblers.
- **`api/app.py`** — the Flask app (routes + preset registry), launched by
  `appctl.py`.
- **`ui/`** — templates + `layout_engine.js` / `layouts/*.js` rendering the live
  block diagram with d3.

## Deployment

The repo ships a `render.yaml` for one-click deployment as a
[Render](https://render.com) web service (gunicorn serving `api.app:app`). Any
WSGI host works the same way.

## License

Personal project by [Blake Cragen](https://github.com/blakecragen).
