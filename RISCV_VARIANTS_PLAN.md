# RISC-V Architecture Variants — Implementation Plan

Status: **implemented (Phases 0-4), verified 2026-11-18.**
Date: 2026-11-18.

Goal: add selectable RISC-V architecture variants — **RV32E** (16 registers)
and the **M extension** (RV32IM) — without duplicating the datapath or
regressing the existing RV32I behavior. RV32EM is optional and nearly free
once both profiles exist.

## Current state

- 3 ISAs × 6 models = 18 presets; `single_cycle` is the correctness oracle.
- RISC-V presets hardcode 32 registers and `RISCVDecoder()`.
- `alu_op` is a 4-bit port; `AluOp` already uses all 16 values (0-10 used).
- The RISC-V compiler emits software `__mul` / `__divmod` routines.
- No variable ALU latency machinery exists in pipeline/OoO/superscalar.
- No illegal-instruction trap model exists; invalid encodings currently
  produce silent defaults.

## Variant matrix

| ISA key | Registers | Extensions | Multiply/divide | Presets |
|---|---|---:|---|---:|
| `riscv` (unchanged) | 32 | I | software `__mul` / `__divmod` | 6 |
| `rv32e` | 16 | I | software, constrained registers | 6 |
| `rv32im` | 32 | I + M | hardware `MUL/DIV/REM` | 6 |
| `rv32em` (optional) | 16 | I + M | hardware M | 6 |

With ARM and x86, **30 presets** (36 with `rv32em`).

Decision: expose variants as **separate ISA entries built on one
parameterized RISC-V core**, not as a boolean inside `riscv`. This fits the
existing directory/registry design and avoids threading a variant knob
through every API route. The `riscv` key and its outputs stay unchanged.

Rejected alternative: a variant toggle on the existing `riscv` ISA. It keeps
18 presets but makes `/simulate`, `/compile`, `/assemble`, and `/compare`
variant-aware, and requires new UI state.

---

## Phase 0 — Parameterize the RISC-V core (no behavior change)

**Files**

- `sim/isa/base.py` — add `extensions: tuple[str, ...] = ("i",)`.
- `sim/isa/riscv/config.py` — define `RV32I` (keep `RISCV` alias), `RV32E`,
  `RV32IM`, `RV32EM` with `num_regs`, `extensions`, and ABI name lists.
- `sim/isa/riscv/presets/{single_cycle,multicycle,configurable,pipeline,ooo,superscalar}.py`
  — accept a keyword-only `isa_cfg` (default `RISCV`) and replace hardcoded
  values:
  - `SimpleFetch(pc_reset=0)` → `cfg.pc_reset`
  - `nop_encoding=0x00000013` → `cfg.default_nop()`
  - `RISCVDecoder()` → `cfg.decoder_cls()`
  - `StandardRegisterFile(num_regs=32, ...)` → `cfg.num_regs`, `cfg.zero_reg`
  - `WideRegisterFile(num_regs=32)` → `cfg.num_regs`
  - OoO `RAT NUM_REGS=32` → parameterized
- `sim/compiler/codegen/riscv.py` — move module constants `ACC`, `T1`, `T2`,
  `MAX_ARGS` into class attributes so a subclass can override the register
  profile.
- `sim/assembler/riscv.py` — make `_parse_reg` profile-aware (`max_reg`,
  ABI map) instead of a module-level `0..31` check.

**Done when** the full suite is green, preset count is still 18, and the
existing RV32I snapshots/outputs are unchanged.

---

## Phase 1 — RV32E end-to-end

**Config and package**

- `sim/isa/riscv/config.py`: `RV32E` with `num_regs=16` and ABI names
  `zero, ra, sp, gp, tp, t0-t2, s0-s1, a0-a5`.
- New `sim/isa/rv32e/` package: `__init__.py`, `config.py` re-export, and six
  three-line preset wrappers:
  ```python
  from sim.isa.riscv.config import RV32E
  from sim.isa.riscv.presets.single_cycle import build as _build
  def build(program, **kw):
      return _build(program, isa_cfg=RV32E, **kw)
  ```

**Decoder**

- `RV32EDecoder(RISCVDecoder)` validates `rd/rs1/rs2 < 16`.
- This is mandatory: `StandardRegisterFile` and `WideRegisterFile` currently
  alias addresses modulo `num_regs`, so x16-x31 silently become x0-x15.
- Policy: raise a clear `ValueError` on invalid registers; there is no trap
  model. Ensure `/simulate` maps this to `400 {error}`, never a raw 500.

**Assembler**

- RV32E profile rejects `x16..x31`, `a6/a7`, `s2-s11`, `t3-t6`.
- `sim/assembler/__init__.py` dispatch adds `rv32e`; `cheatsheet.py` maps it
  to the RISC-V cheatsheet.

**Compiler**

- `RV32ECodeGen(RISCVCodeGen)` with `MAX_ARGS=6`.
- Refactor `_emit_mul_routine` / `_emit_divmod_routine` (currently use
  `t1-t6`, `a0-a2`) to draw temporaries from a profile list; use
  `gp/tp/s0/s1` where needed. Document that gp/tp are repurposed in this
  educational backend.
- Verify recursion, arrays, calls, `print()`, and `* / %` all stay within
  x0-x15.

**Examples**

- Reuse the fib demo (it only uses x1-x4).
- Add `programs/rv32e/` samples that use only x0-x15.

**Done when**

- All six `rv32e/*` presets build.
- Oracle parity passes across all six models.
- Decoder, assembler, and compiler never emit ≥x16.
- The variant appears in the UI ISA dropdown.

---

## Phase 2 — M extension core (functional, 1-cycle)

**ALU control**

- `sim/core/signals.py`: add `MUL=11`, `MULH=12`, `MULHSU=13`, `MULHU=14`,
  `DIV=15`, `DIVU=16`, `REM=17`, `REMU=18`; extend `ALU_OP_NAMES`.
- **Widen `alu_op` 4 → 5 bits** in:
  - `sim/isa/riscv/decoder_component.py`
  - `sim/isa/arm/decoder_component.py`
  - `sim/isa/x86/decoder_component.py`
  - `sim/components/pipeline/registers.py` (`ID_EX`, and any other stage that
    carries `alu_op`)
  - `sim/components/ooo/reservation_station.py`
  - any other `alu_op` port found by grep
- This is the highest-risk step: a missed 4-bit port silently truncates
  opcode 16 to 0 (ADD). Add an end-to-end test that drives all 8 ops through
  every execution model.

**ALU semantics** (`sim/components/alu/standard.py`)

- `MUL`: low 32 bits of the product.
- `MULH`: signed × signed high 32.
- `MULHSU`: signed × unsigned high 32.
- `MULHU`: unsigned × unsigned high 32.
- `DIV`: truncate toward zero; div-by-zero → `-1`; `INT_MIN / -1` → `INT_MIN`.
- `DIVU`: div-by-zero → `0xFFFFFFFF`.
- `REM`: dividend-sign remainder; div-by-zero → dividend; `INT_MIN % -1` → 0.
- `REMU`: div-by-zero → dividend.
- Note: Python `//` floors negatives; implement signed division via
  absolute values plus a sign fix-up, or an explicit truncating helper.

**Decode / assemble**

- `sim/isa/riscv/constants.py`: `Funct7.M_EXT = 0b0000001`.
- Decoder maps funct7=0x01, funct3 0-7 to the eight ops.
- **Gate by extension**: RV32I/RV32E reject funct7=1; RV32IM/RV32EM accept.
  This keeps the "RV32I" label honest instead of silently executing M ops.
- `sim/assembler/riscv.py`: add the eight mnemonics to the R-type table
  (`funct7=0b0000001`); reject them for I-only profiles.
- `sim/assembler/cheatsheet.py`: add a "Multiply/Divide (M)" category, shown
  only for M-enabled variants.

**Timing**

- Keep M ops in the existing `alu` class (1 cycle) for all models.
- **Out of scope:** variable/multi-cycle divide latency. That would require a
  new stall/scoreboard path in pipeline, multicycle, OoO, and superscalar.

**Done when**

- Decoder, assembler, and ALU unit tests pass, including edge cases.
- All six models pass oracle parity on an M-instruction program.
- Configurable/multicycle budgets treat M as `alu` (no change needed).

---

## Phase 3 — RV32IM compiler + registry/API/UI wiring

**Compiler**

- Implement `emit_mul` / `emit_div` in `RISCVCodeGen`; the base dispatch
  already branches on `has_hw_mul` / `has_hw_div`, but RISC-V currently does
  not implement those methods.
- Set the flags true only for M-enabled profiles (`rv32im`, `rv32em`).
- `rv32im` then emits `MUL/DIV/REM` instead of linking `__mul` / `__divmod`.
- Thread the profile through `sim/compiler/__init__.py` (`compile_c`),
  `sim/compiler/codegen/__init__.py` (`get_codegen`), `sim/harness.py`
  (`compile_and_simulate`), and `api/app.py` (`/compile`).

**Registry**

- `sim/harness.py`: add `rv32e`, `rv32im` (and `rv32em` later) to
  `ISA_CONFIGS` and `_ISA_DISPLAY`; presets auto-discover.
- `api/app.py`: extend `_VALID_ISAS`; extend `/isa/<name>` metadata with
  `num_regs`, register names, and extensions.

**UI**

- Add ISA options in `ui/templates/cpu_simulator.html` and
  `ui/templates/program_lab.html`.
- Extend `ISA_LABELS` / `ISA_ORDER` in `ui/static/js/cpu_simulator.js` and
  `ui/static/js/program_lab.js`.
- Map variant ISA names to the existing RISC-V assembly classifier and
  compiler backend.
- Extend `/examples` and `/cheatsheet/<isa>`.
- Decide compare-grid presentation for 30-36 presets (group or filter the
  RISC-V variants).

**Docs**

- README: update "18 configurations" and the ISA list.
- `AGENTS.md`: add variant/profile notes to the ISA recipe and record the
  M-extension decoder/ALU conventions.

**Done when**

- `python3 -m sim.harness --preset rv32im/pipeline --asm ... --cycles 200`
  works.
- C programs using `* / %` lower to hardware M on `rv32im`.
- Cycle counts change only for `rv32im` (hardware path); all models agree
  architecturally.

---

## Phase 4 — Optional RV32EM, docs, compare UX

- Enable `rv32em` by composing the E register profile with M flags
  (expected: config plus preset wrappers only).
- Finalize compare-grid presentation for the larger preset set.
- Update design/user docs and add sample programs.

---

## Test updates (intentional, do not weaken)

Update pinned counts and ISA lists:

- `tests/test_harness.py` (18 presets, 3 ISAs, label map)
- `tests/test_isa_configs.py` (`ISA_CLASSES`, register counts)
- `tests/test_matrix.py` (`len(PRESETS)`, per-ISA policy maps)
- `tests/test_api_response_contract.py`
- `tests/test_isa_model_predictor_matrix.py` (`REG_MAPS`, `PROGRAMS`)
- `tests/test_decoders_riscv_arm.py` (MUL currently decodes as ADD;
  `alu_op` width assertion 4 → 5)
- `tests/test_assembler_errors.py` (MUL in unknown-mnemonic list)
- `tests/test_assembler_roundtrip.py`, `test_examples.py`,
  `test_api_compile.py`, `test_cache.py` (ISA enumeration)

New coverage:

- ALU M-op boundary cases: div-by-zero, `INT_MIN/-1`, signed vs unsigned high
  multiply, negative remainders.
- Decoder mapping for all 8 M ops; rejection on I-only variants.
- Assembler round-trip for M mnemonics; rejection on I/E-only profiles.
- RV32E register rejection at decoder, assembler, and compiler layers.
- Compiler output on RV32E uses only x0-x15 and ≤6 args.
- Per-variant six-model oracle parity.
- API and UI variant selection.

**Known limitation to document:** no illegal-instruction trap; invalid
register/encoding use raises a clear build/simulation error.

---

## Risks

1. **`alu_op` widening is cross-ISA.** A missed port silently corrupts M
   results. Grep every `alu_op` port; add a cross-model M test.
2. **RV32E register aliasing.** Register files mask modulo `num_regs`;
   validation must happen in the decoder, with assembler/compiler guards and
   tests.
3. **RV32E compiler register pressure.** The software divide routine needs
   more temps than RV32E comfortably provides; refactor to a profile temp
   list and test recursion/mul/div.
4. **Preset explosion.** 18 → 30/36 affects compare UI and many pinned test
   assertions; decide the presentation before Phase 3.
5. **Cycle counts.** Only `rv32im` compiled programs change (hardware M
   replaces software routines); update per-variant expected results rather
   than weakening parity tests.
6. **Variant honesty.** Decode/assemble M strictly per extension, otherwise
   "RV32I" programs can silently use M.

---

## Open decisions (recommended defaults)

1. **Variant set:** `rv32e` + `rv32im` now, `rv32em` later — recommended.
2. **Exposure:** separate ISA entries (recommended, 30 presets) vs. a variant
   toggle inside `riscv`.
3. **M timing:** functional 1-cycle now (recommended); multi-cycle divide
   latency is a separate project.
4. **Strictness:** RV32I rejects M instructions (recommended) rather than
   executing them silently.

---

## Acceptance commands

```bash
# Phase 0: no behavior change
python3 appctl.py test

# Phase 1: RV32E presets
python3 -m sim.harness --preset rv32e/pipeline --asm programs/rv32e/demo.asm --cycles 200 --json

# Phase 2: M instructions
python3 -m sim.harness --preset rv32im/single_cycle --asm programs/riscv/m_extension/muldiv.asm --cycles 200

# Phase 3: compiled C with hardware M
python3 -m sim.harness --preset rv32im/ooo --isa rv32im --cycles 2000 ...  # via compile_and_simulate

# Full regression
python3 appctl.py test
```

Estimated effort: **4–6 focused days** (Phase 0: 0.5–1, Phase 1: 1–2, Phase 2:
1–1.5, Phase 3: 1).

## Out of scope

- Multi-cycle multiply/divide latency and scoreboard/wakeup changes.
- A trap/exception model for illegal instructions or invalid registers.
- New execution models; all six existing models must support the variants.
- Changes to ARM or x86 behavior beyond the `alu_op` port width.
