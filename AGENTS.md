# AGENTS.md — Developer Guide

Orientation for coding agents working in this repository. Read this before
editing; it captures the invariants that are easy to break silently.

## What this project is

A pure-Python (stdlib-only core) CPU simulator plus a from-scratch C compiler:

- **3 ISA families / 6 profiles** — RISC-V RV32I, RV32E (16 registers),
  RV32IM and RV32EM (M extension: hardware multiply/divide), ARM AArch64,
  x86 IA-32 — using real encodings.
- **6 execution models** — `single_cycle`, `multicycle` (FetDecExe),
  `configurable`, `pipeline`, `ooo` (Tomasulo), `superscalar` — as per-profile
  **presets**, giving 36 combinations.
- A Flask web UI that renders the datapath, registers, and memory per cycle.
- Fork of `blakecragen/architecture_simulator`.

`single_cycle` is the **correctness oracle**: every model must commit identical
final registers and data memory. Cycle counts may differ; architectural state
may not.

## Commands

```bash
python3 appctl.py                  # server on http://127.0.0.1:5051
python3 appctl.py run --debug     # Flask debug + reloader
python3 appctl.py test            # full pytest suite (args forwarded)
python3 appctl.py test -k riscv -q
./run_tests.sh                    # pytest tests/ -v

# Backend only, no Flask — the fastest way to check behavior
python3 -m sim.harness --list-presets
python3 -m sim.harness --preset riscv/pipeline --asm prog.s --cycles 100 --json
```

On Windows without `python3`, use `python` or `venv/Scripts/python.exe`.
`appctl.py` is the only supported entry point (`app/flask_app.py` is retired).

## Repo map

| Path | Purpose |
|---|---|
| `sim/component/` | Framework: `Port`, `ComponentBase`, `Wire`, `CPU`, `CPUBuilder`, topology export |
| `sim/components/` | Hardware blocks by family: `alu/`, `branch/` (+ predictors), `devices/` (MMIO bank + bus), `fetch/`, `memory/` (+ `cache/`), `multicycle/`, `pipeline/`, `ooo/`, `regfile/`, `superscalar/`, `writeback/` |
| `sim/isa/<isa>/` | Per-ISA `config.py`, `constants.py`, `decoder_component.py`, and `presets/<model>.py` (each exports `build()`) |
| `sim/compiler/` | Core-C lexer → parser → AST → per-ISA codegen (`codegen/riscv.py`, `arm.py`, `x86.py`) |
| `sim/assembler/` | Two-pass per-ISA assemblers + `cheatsheet.py` + translatable help in `locales/` |
| `sim/harness.py` | Canonical programmatic entry (`simulate`, `build_cpu`, `compile_and_simulate`) and CLI |
| `sim/runner_v2.py` | Tick loop, per-cycle snapshots, stable-state completion detection |
| `api/app.py` | Module-level Flask `app`; all HTTP routes; gunicorn target |
| `ui/templates/`, `ui/static/` | Pages + d3 layout engine; **no bundler** |
| `tests/` | pytest suite; no `conftest.py`, no pytest config |
| `programs/` | Hand-written asm per ISA (`programs/<isa>/…`) and Core-C samples (`programs/c/`) |
| `app/` | **Retired stub — never use** |
| `sim/execution/`, `sim/core/`, `sim/cpu.py` | Legacy Amaranth-era code; not on the live path |
| `sim/gpu/` | WIP: only `GPUSpec` so far (see `GRAPHICS_DESIGN.md`) |

## Data flow

```
Core-C source ──compile_c()──► asm text ──assemble()──► list[int] ──preset build()──► CPU ──run_simulation()──► cycles[]
programs/<isa>/**/*.asm ─────────────────────────────────┘
```

Two front doors over one backend:

1. `sim.harness.simulate(...)` → `SimResult` (registers, memory, snapshots).
2. `api/app.py` routes (thin Flask layer over harness + compiler + assembler).

## Non-negotiable invariants

1. **Oracle parity.** Any datapath/timing change must leave final registers and
   data memory identical to `single_cycle` for all applicable presets. Parity is
   enforced by `tests/test_cycle_state_contract.py`, `test_matrix.py`,
   `test_isa_model_predictor_matrix.py`, `test_program_results.py`,
   `test_example_results.py`.
2. **Topological eval order.** `CPU.tick()` runs three phases: (1) for each
   component in eval order, propagate incoming wires then `evaluate()`;
   (2) propagate all wires again (closes feedback/back-edges); (3) `rising_edge()`
   in order. A wrong order silently produces one-cycle-stale behavior.
3. **Snapshots are JSON.** Every component's `get_state()` must be serializable
   and bounded (dense memory window + sparse `memory_hi`; never dump huge arrays).
   Registers live under the `"registers"` key; the UI and contract tests depend
   on component names and port keys.
4. **Core stays dependency-free.** No numpy/third-party imports under `sim/`.
   Flask/flask-cors/gunicorn belong only to `api/`/deployment.
5. **Keep `api.app:app` module-level.** Gunicorn and tests import it directly.
6. **Prefix-safe URLs.** Templates must use `url_for` and JS must prepend
   `window.CPU_API_URL` (`{{ request.script_root }}`); never hardcode `/…` API
   paths.
7. **Validate at the boundary.** New/modified routes clamp inputs and return
   `400 {"error": ...}` — never a raw 500.
8. **Writes appear next cycle.** Register and memory commits happen on the clock
   edge; snapshots show them one cycle later. Do not "fix" this by peeking.
9. **Don't weaken tests.** If cycles legitimately change, update affected
   `Expected:` program headers/tables; if behavior must stay pinned (known
   limitations), keep the pinning test.

## Component framework contract

From `sim/component/base.py` and `wire.py`:

- Subclass `ComponentBase`; declare `ports_spec` (`Port` width/direction) and
  UI labels (`ui_label`, `ui_category`).
- Access ports via `self["name"]`; writes are masked to the port width.
- Implement `evaluate()` (combinational) and/or `rising_edge()` (stateful).
- Override `get_state()` for the UI; `reset()` zeroes **ports only** — reset
  internal state explicitly if needed.
- `CPUBuilder.add(name, comp).wire("a.port", "b.port").set_eval_order([...]).build()`
  validates ports and that eval order is unique and complete.
- Gotchas: widths truncate silently; unwired inputs keep their last value; when
  two wires drive one port, the later declaration wins; pipeline registers must
  evaluate before consumers; avoid combinational loops (gate writes/branches, not
  the memory write-enable itself).

## Recipes

### Add an instruction

1. Opcode/funct constants: `sim/isa/<isa>/constants.py`.
2. Decode it: `sim/isa/<isa>/decoder_component.py` (all ISAs expose a shared
   control-signal superset; add `AluOp`/`BranchCond` in `sim/core/signals.py`
   only if genuinely new).
3. Encode it: `sim/assembler/<isa>.py` (`_encode` + opcode tables). For x86 also
   update `_estimate_instruction_size` — it **must** agree with `_encode`.
4. Cheat sheet: add the language-neutral entry to `sim/assembler/cheatsheet.py`
   and its prose to **every shipped locale** — both
   `sim/assembler/locales/en.json` and `sim/assembler/locales/uk.json` must
   cover each instruction's `description`/`details` (the locale suite enforces
   this). Adding a *new* language needs only a drop-in `locales/<code>.json`
   whose `meta` block is its config — see `sim/assembler/locales/README.md`;
   missing keys fall back to English.
5. Tests: decoder suite + assembler round-trip (`tests/test_decoders_*.py`,
   `tests/test_assembler_roundtrip.py`). If Core-C should emit it, extend the
   compiler (below).

### RISC-V profiles (RV32E / RV32IM / RV32EM)

Variants are **separate ISA entries** wrapping the one parameterized RISC-V
core — never a boolean on `riscv`:

- `sim/isa/riscv/config.py` defines `RISCV` (`RV32I` alias), `RV32E`,
  `RV32IM`, `RV32EM`. A profile is just `num_regs`, `register_names()`,
  `extensions`, and `decoder_cls`.
- `sim/isa/rv32e|rv32im|rv32em/presets/<model>.py` are thin wrappers that
  inject `isa_cfg=<Profile>` into the matching `sim/isa/riscv/presets` build.
- Presets call `resolve_isa_config(isa_cfg, RISCV)` (accepts class or
  instance) and derive `num_regs`, `zero_reg*`, `pc_reset`, `default_nop()`
  and the decoder from it. Preserve this when adding core parameters.
- Extension gating is strict and lives in the **decoder**: `_decode_r_alu`
  rejects `funct7=0000001` unless `"m" in extensions`; `_validate_regs` rejects
  registers `>= num_regs` because regfiles alias modulo `num_regs` (x16 would
  silently become x0 on RV32E). Assemblers mirror both gates.
- M ops are implemented in `StandardALU` as 1-cycle ops (Py `//` floors, so
  signed divide uses `_trunc_div`). `alu_op` is **5 bits** (4 would truncate
  opcode 16 → ADD) — widen every port carrying it when adding opcodes.
- The compiler parameterizes its scratch registers per profile
  (`RV32ECodeGen` repurposes gp/tp and drops a6/a7); M-enabled profiles emit
  hardware `MUL/DIV/REM` via `has_hw_mul` / `has_hw_div`.

### Add an ISA

Clone the shape of `sim/isa/riscv/`: `config.py`, `constants.py`,
`decoder_component.py`, and six `presets/<model>.py` modules exporting
`build(program, ...) -> CPU`. Then register it:

- `sim/harness.py` — `ISA_CONFIGS` and `_ISA_DISPLAY` (presets auto-discover).
- `api/app.py` — `_VALID_ISAS` validation.
- UI — ISA dropdown in `ui/templates/cpu_simulator.html`, `program_lab.js` list,
  and an assembler/compiler backend if Core-C support is expected.
- The registry tests (`tests/test_harness.py`, `test_isa_model_predictor_matrix.py`)
  are the checklist; they will fail until every preset builds.

### Add / change an execution model or preset

- Add `sim/isa/<isa>/presets/<model>.py` with module-level `build()`.
- Add its label to `_MODEL_LABEL` in `sim/harness.py` (this defines `MODELS`).
- Route distinct kwargs (lanes, predictors, budgets, cache) through
  `harness.build_cpu` and the matching branch in `api/app.py`.
- `/topology` has a D3 auto-layout fallback, so a fixed layout is optional; add
  `ui/static/js/layouts/<model>.js` plus selectors in `cpu_simulator.js` /
  `program_lab.js` for a curated diagram.
- It must pass oracle parity and `tests/test_harness.py` preset-count checks.

### Add a Core-C feature

Lexer tables (`sim/compiler/lexer.py`) → AST node with `to_dict()`
(`sim/compiler/ast.py`) → parser production (`sim/compiler/parser.py`) →
dispatch in `sim/compiler/codegen/base.py` (`_gen_stmt` / `_gen_expr`, and
`_children` for traversal) → a new `emit_*` primitive in `base.py` **and all
three** backends (`riscv.py`, `arm.py`, `x86.py`). Keep `source_map` aligned
(x86's NOP peephole calls `_reindex_source_map`). Add tests in
`tests/test_compiler*.py` and `test_codegen_cross_isa.py`.

### Add an API route / field

Put the route in `api/app.py`, clamp inputs, return `400 {"error": ...}` on bad
input, and add coverage under `tests/test_api_*.py`. Changing an existing
response shape means updating `tests/test_api_response_contract.py` and the
matching UI consumer. There is **no single-cycle `/step` endpoint**: stepping is
client-side scrubbing of the `/simulate` cycles array.

`/live/start|tick|stop` are the exception — a stateful session for Unlimited
runs. `_prepare_live_cpu` duplicates `/simulate` validation (keep the two in
sync); `step_simulation` in `sim/runner_v2.py` advances the held CPU and stamps
absolute `_cycle` numbers without retaining history, so the browser can keep a
900-snapshot rolling window. Sessions live in a module dict (`_LIVE_SESSIONS`)
with a lock, a 120 s idle TTL and an 8-session cap — this requires a single
worker process (the gunicorn config uses `--workers 1`). Because sliding the
window drops per-cycle device deltas, the first state of every tick carries a
full display `baseline`; the UI seeds its framebuffer cache from it and shifts
its `frame.applied` / `irqLog.applied` indices on `onWindowSlide`.

`/live/tick` also accepts `snapshot: "cycle"` (default, one state per cycle) or
`"tick"` (one state per chunk, ~5× faster because `get_cycle_state` dominates a
live tick). Tick mode passes `snapshot_each=False` to `step_simulation` and
wraps the chunk in `DeviceBank.set_hold_deltas(True)` / `flush_deltas()` so the
display's dirty dicts and applied-input list accumulate instead of being cleared
each cycle; the chunk's single state carries the whole chunk's deltas plus the
baseline. Its rolling window is 120 states (they are chunks apart). In full
history mode the window is at least one whole chunk (900 states, raised to
1,200/2,000 by the fast speed presets); it must never be smaller than a chunk,
or the trim would drop the only baseline and device replay would start from
zeros (sprites lost their pattern/palette content).

`/live/event` is how device input reaches a live run: unlike `/simulate` (which
re-runs from cycle 0 with an extended script), it appends to
`DeviceBank.add_events`, stamped at the session's current cycle, so the next
tick applies it. The route is only valid when the session was started with
devices enabled; the UI posts keyboard/button payloads there whenever
`liveSession` is active and falls back to the replay path otherwise.

### Add a UI datapath block

1. Emit matching component/port state from the simulator's `get_state()`.
2. Add the component and wires to `ui/static/js/layouts/<model>.js` (keyed by
   state IDs; shapes `rect`/`mux`/`pipeline_bar`).
3. Add a `_summarize` case in `ui/static/js/layout_engine.js`.
4. Include any new script tag and selector in `cpu_simulator.js` /
   `program_lab.js`.

The UI uses ordered global `<script>` tags (no ES modules, no npm). D3 v7 comes
from a CDN. `tests/test_lab_page.py` asserts every `$('id')` lookup has a
matching template id and that referenced assets exist.

## Toolchain notes

### Compiler (Core-C)

Entry point: `sim.compiler.compile_c(source, isa)` → `CompileResult`
(`.asm`, `.tokens`, `.ast`, `.source_map`, `.symbols`).

Supported: `int`/`void`, `if`/`else`, `while`, `for`, `return`, `break`,
`continue`, `const`; functions with recursion (except x86), array/pointer
parameters, arrays, pointers, globals, the `print()` builtin
(writes to `PRINT_ADDR = 2040`), and the `peek(addr)` / `poke(addr, value)`
builtins (raw word load/store — the only way to reach a fixed or MMIO address,
since the language has no casts; reads stay side-effect free). A user-defined
function with the same name shadows a builtin. Rejected: `char`, `float`,
`struct`, `switch`, `goto`, `malloc`, and pointer locals.

Model limits and conventions:

- One accumulator with spill slots: left operand in a temp slot, right in the
  accumulator, then "slot OP acc".
- Frames grow down from `STACK_TOP = 65528`; globals live in `[0, 2032)`;
  `STACK_LIMIT = 4096` guards collisions.
- Per-ISA conventions are documented in each backend's header: RISC-V uses `t0`
  accumulator / `sp` frame / `a0-a7` args; ARM uses `X9` accumulator / `X28`
  frame (SP aliases XZR) / 8-byte slots; x86 uses `EAX` accumulator / `EBP`
  fixed at 256 and does not support recursion (no CALL/RET in the ISA model).
- Errors: `CompilerError(message, line, col)`, `AssemblerError`; `/compile` and
  `/assemble` map them to HTTP 400.

### Assembler

`sim.assembler.assemble(isa, text)` → words (RISC-V/ARM) or bytes (x86).
Two passes: labels → PC, then encode. RISC-V/ARM are fixed-width; x86 is
variable-length with automatic rel8→rel32 branch relaxation (`_wide_jumps` is
sticky). Labels must match `[A-Za-z_]\w*`; generated labels are `L_<base>_<n>`.
Mnemonics are project-defined — check `sim/assembler/cheatsheet.py` and the
example programs before inventing syntax.

### Help locales (Program Help + component descriptions)

`sim/help/` serves two translated surfaces from one set of
`locales/<code>.json` files. Adding a language is one drop-in file with a
`meta` block; no Python or registry edits (see `sim/help/locales/README.md`).

- `GET /program-help?lang=<code>` — the floating Program Help window. Section
  ids/order and item types come from `locales/en.json`; the payload also carries
  the Help-menu labels.
- `GET /component-help?lang=<code>` — per-component descriptions shown in the
  datapath detail panel after the live state. Entries are keyed by component
  *family* (`alu`, `regfile`, ...); the UI strips lane suffixes (`alu_0` ->
  `alu`), and `en.json` must cover every family that appears in any preset
  (enforced by the test suite). Input/output signal names are **not** in the
  locale files — the UI reads them from `/topology` so they stay accurate
  per model and need no translation.

Both selectors share the saved `cpu_sim_lang`, and switching language in any
surface reloads the others. Tests: `tests/test_program_help_locales.py`,
`tests/test_component_help_locales.py`.

### Cache and GPU (in-progress areas)

- Cache (`sim/components/memory/cache/`): observe-only works on all 36 presets;
  **timing is implemented only for `single_cycle`**. `cached_dmem_for(...)` raises
  for other models with timing enabled. OoO cache statistics use an
  address-change heuristic and intentionally overcount (pinned by tests). See
  `CACHE_DESIGN.md`.
- GPU: only `sim/gpu/config.py` (`GPUSpec`) exists. `GRAPHICS_DESIGN.md` is the
  approved design; no GPU routes yet.

### Memory-mapped devices (`sim/components/devices/`)

- `DeviceBus` / `MultiPortDeviceBus` decode MMIO **before** the RAM address
  wrap. Mask the backend's *read* address and *write* channel independently: the
  OoO model can commit a store to `waddr` while an unrelated load drives `addr`.
  Merging the two masks corrupts RAM and breaks oracle parity.
- The bus must **re-drive the RAM backend in `rising_edge()`** from its current
  ports. On the configurable model `gate_mem_wen` settles *after* `dmem` in the
  eval order, so the phase-1 port copy is one step stale; a plain `DataMemory`
  reads its own ports at the edge, and without the re-drive RAM stores vanished
  (pinned by a regression test in `tests/test_devices.py`).
- Device reads must stay side-effect free (the keyboard consumes with an ACK
  store) — OoO executes loads speculatively.
- The display clears dirty deltas in `bank.begin_cycle()` at the **start** of a
  rising edge, not inside `bank.step()`, so the post-edge snapshot carries the
  cycle's framebuffer writes. A trace-level test pins this.
- Precise interrupts are wired only for `single_cycle` and `configurable`; the
  other models poll. A taken branch has edge priority, so idle loops need a NOP.
- UI: one floating, closable window per device (`ui/static/js/devices_ui.js`,
  `ui/static/css/devices.css`). A new device needs a template window, a
  launcher entry, a render function, and a `DEVICES` list entry; input is
  replayed by re-POSTing `/simulate` with an extended script. See `DEVICES.md`.

## Testing

- Run from the repo root: `python3 appctl.py test` (≈2,200 test functions in 47
  files). No `conftest.py`, no pytest/ruff/mypy config, no CI.
- Files add the repo root to `sys.path` themselves; helpers are sometimes shared
  across test modules by import.
- `run_simulation(until_stable=True)` stops after 64 architecturally-quiet
  cycles; PC is excluded from the signature (finished programs may spin).
- Intentional pins — do not "fix" without updating the pinning test and
  documenting why:
  - `x86/superscalar` is illustrative-only, excluded from correctness matrices.
  - `x86 POP` is a documented `xfail`.
  - Configurable + cache timing has a test asserting the *corruption* that
    justifies excluding it.
  - `/presets`' `models` label map omits `configurable` (pinned).
- After changing simulator behavior: run the full suite, then the parity suites
  above. Update `Expected:` headers in `programs/` only when behavior is
  intentionally corrected across **all** models.

## Deployment / environment

- `render.yaml` runs `gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 4
  --timeout 120 api.app:app` with `FLASK_ENV=production`.
- Env vars: `HOST` (default `127.0.0.1`), `PORT` (default `5051`),
  `FLASK_DEBUG` (truthy enables the reloader).
- Dependencies: `flask`, `flask-cors`, `gunicorn` only.

## Further design docs

- `README.md` — user-facing overview and quickstart.
- `DEVICES.md` — memory-mapped device user guide (address map, registers,
  input scripts, demo programs, UI windows).
- `DEVICES_DESIGN.md` — bus/interrupt/display design and the cycle contract.
- `CACHE_DESIGN.md` — cache status, timing contract, known limits.
- `CYCLE_EFFICIENCY.md` — pinned cross-model cycle tables and the
  "cycles ≠ time" rationale.
- `GRAPHICS_DESIGN.md` — approved, unimplemented GPU plan.
- `FUTURE_DIRECTIONS.md` — local-only notes (gitignored).
