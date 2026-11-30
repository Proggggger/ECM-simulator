"""
RTL CPU Simulator API.

GET  /topology/<preset>   -> nodes + edges for the UI block diagram
POST /simulate            -> per-cycle state for every component
POST /live/start          -> open a stateful session (unlimited runs)
POST /live/tick           -> advance a live session, return the new cycles
                            (snapshot="cycle" per cycle, "tick" one per chunk)
POST /live/event          -> queue device input on a running live session
POST /live/stop           -> drop a live session
GET  /presets             -> structured list of ISAs and execution models
GET  /isa/<name>          -> register names, description, demo program
POST /assemble            -> assemble text to hex program
POST /compile             -> compile Core-C source to assembly + program
GET  /compiler/examples   -> catalog of Core-C sample programs
GET  /compiler/examples/<name> -> content of a single Core-C sample
GET  /cheatsheet/<isa>    -> instruction help (optional ?lang=<code>)
GET  /examples            -> catalog of loadable example programs
GET  /examples/<path>     -> content of a single example file
"""
from flask import Flask, request, jsonify, send_from_directory, render_template
try:
    from flask_cors import CORS
except ImportError:
    CORS = None

import sys
import os
import re
import threading
import time
import uuid

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from sim.component.topology import generate_topology
from sim.runner_v2 import (
    run_simulation, step_simulation, _arch_signature, capture_console_events,
)

# ── Simulator registry — single source of truth lives in sim.harness ──
from sim.harness import (
    PRESETS, ISA_CONFIGS, PREDICTOR_CLASSES,
    parse_initial_input, seed_initial_input,
)

# ── ISA-specific preset imports ──────────────────────────────────
# (build functions + ISA configs now come from sim.harness, imported above)

# ── Assembler ────────────────────────────────────────────────────
from sim.assembler import assemble
from sim.assembler.cheatsheet import get_help, UnknownLanguageError
from sim.help import get_component_help, get_program_help

# ── Core-C compiler ──────────────────────────────────────────────
from sim.compiler import compile_c
from sim.compiler.errors import CompilerError
from sim.components.multicycle.budget_controller import (
    clock_period as _clock_period, CLASSES as _CYCLE_CLASSES, WORK as _CYCLE_WORK,
    DEFAULT_COSTS as _DEFAULT_COSTS)
from sim.components.memory.cache import (
    CacheConfig as _CacheConfig,
    TIMING_MODELS as _CACHE_TIMING_MODELS,
    cached_dmem_for as _cached_dmem_for,
    policy_catalog as _cache_policy_catalog,
    supports_timing as _cache_supports_timing,
)

UI_DIR = os.path.join(ROOT, "ui")
PROGRAMS_DIR = os.path.join(ROOT, "programs")

# ── Request-input limits (DoS / robustness guards) ───────────────
MAX_CYCLES = 2000  # raised from 500: compiled Core-C is verbose (see /compile)
MAX_AUTO_CYCLES = 10000  # cap for run_to_completion (settle-detected) runs
MAX_LANES = 8
MAX_PROGRAM_WORDS = 4096

# Live sessions: unbounded runs need server-held state, so the session budget
# is a count of CPU objects, not simulation cycles. Ticks are client-driven.
LIVE_TICK_MAX = 2000
LIVE_SNAPSHOT_MODES = ("cycle", "tick")
LIVE_MAX_SESSIONS = 8
LIVE_IDLE_TTL = 120.0        # seconds
LIVE_MAX_EVENTS = 64         # input events accepted in one /live/event call
_LIVE_SESSIONS = {}
_LIVE_LOCK = threading.Lock()


def _coerce_int(value, default):
    """Coerce a request value to int.

    Returns ``default`` when ``value`` is None, or ``None`` when the value
    is present but not convertible (the caller turns that into a 400).
    """
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        # OverflowError: Python's json module ACCEPTS the non-standard literals
        # Infinity/-Infinity, and int(inf) overflows. Without this the route
        # would raise a raw 500 instead of the documented JSON 400.
        return None


def _build_devices_spec(body):
    """Validate the request's ``devices`` object, or return None.

    Shape::

        {"enabled": true,
         "script": [{"at": {"pc": 8}, "keyboard": {"key": 65, "down": true}},
                    {"at": {"cycle": 40}, "buttons": {"mask": 1}}],
         "timer_clock": "cycles" | "commits",
         "frame_cycles": 1000}
    """
    raw = body.get("devices")
    if raw in (None, False):
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("'devices' must be an object (or true for defaults)")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("devices['enabled'] must be a boolean")
    if not enabled:
        return None

    timer_clock = raw.get("timer_clock", "cycles")
    if timer_clock not in ("cycles", "commits"):
        raise ValueError("devices['timer_clock'] must be 'cycles' or 'commits'")

    frame_cycles = _coerce_int(raw.get("frame_cycles", 1000), 1000)
    if frame_cycles is None:
        raise ValueError("devices['frame_cycles'] must be an integer")
    frame_cycles = max(1, min(frame_cycles, 1_000_000))

    script = raw.get("script", []) or []
    if not isinstance(script, list):
        raise ValueError("devices['script'] must be a list")
    if len(script) > 1000:
        raise ValueError("devices['script'] has too many events (max 1000)")

    events = []
    for ev in script:
        if not isinstance(ev, dict):
            raise ValueError("each device event must be an object")
        at = ev.get("at")
        if not isinstance(at, dict) or not any(k in at for k in ("cycle", "commit", "pc")):
            raise ValueError(
                "each device event needs an 'at' with 'cycle', 'commit', or 'pc'")
        trigger = {}
        for key in ("cycle", "commit", "pc"):
            if key in at:
                val = _coerce_int(at[key], None)
                if val is None or val < 0:
                    raise ValueError(f"device event at['{key}'] must be a "
                                     "non-negative integer")
                trigger[key] = val
        payload = {}
        kb = ev.get("keyboard")
        if kb is not None:
            if not isinstance(kb, dict):
                raise ValueError("device event 'keyboard' must be an object")
            key = _coerce_int(kb.get("key"), None)
            if key is None or not 0 <= key <= 255:
                raise ValueError("keyboard['key'] must be 0..255")
            down = kb.get("down", True)
            if not isinstance(down, bool):
                raise ValueError("keyboard['down'] must be a boolean")
            payload["keyboard"] = {"key": key, "down": down}
        btns = ev.get("buttons")
        if btns is not None:
            if not isinstance(btns, dict):
                raise ValueError("device event 'buttons' must be an object")
            mask = _coerce_int(btns.get("mask"), None)
            if mask is None or not 0 <= mask <= 0xFF:
                raise ValueError("buttons['mask'] must be 0..255")
            payload["buttons"] = {"mask": mask}
        seg = ev.get("seg7")
        if seg is not None:
            if not isinstance(seg, dict) or not isinstance(seg.get("digits"), list):
                raise ValueError("seg7 event needs a 'digits' list")
            digits = []
            for d in seg["digits"][:8]:
                dv = _coerce_int(d, None)
                if dv is None or not 0 <= dv <= 255:
                    raise ValueError("seg7 digit values must be 0..255")
                digits.append(dv)
            payload["seg7"] = {"digits": digits}
        if not payload:
            raise ValueError("device event has no payload "
                             "(keyboard, buttons, or seg7)")
        events.append({"at": trigger, **payload})

    return {"script": events, "timer_clock": timer_clock,
            "frame_cycles": frame_cycles}


def _build_cache_dmem(body, model, num_lanes):
    """Build a cache-modelling dmem from a request body, or None.

    Absent/false ``cache`` -> None (the plain DataMemory path, unchanged).
    Raises ValueError with a user-facing message on any bad input, which the
    caller turns into the documented JSON 400.
    """
    raw = body.get("cache")
    if raw in (None, False):
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("'cache' must be an object (or true for defaults)")

    timing = raw.get("timing_enabled", False)
    if not isinstance(timing, bool):
        raise ValueError("cache['timing_enabled'] must be a boolean")
    if timing and not _cache_supports_timing(model):
        raise ValueError(
            f"cache timing is not supported on the '{model}' model "
            f"(supported: {list(_CACHE_TIMING_MODELS)}). Omit "
            f"'timing_enabled' to collect statistics without stalling.")

    # Coerce the numeric knobs through _coerce_int so Infinity/NaN/strings are
    # rejected with a 400 like every other numeric field, then let CacheConfig
    # apply its own power-of-two and range validation.
    cfg_kwargs = {}
    for key in ("size_kb", "line_bytes", "assoc", "hit_cycles", "miss_penalty"):
        if key in raw:
            val = _coerce_int(raw[key], None)
            if val is None:
                raise ValueError(f"cache['{key}'] must be an integer")
            cfg_kwargs[key] = val
    for key in ("policy", "write_policy"):
        if key in raw:
            if not isinstance(raw[key], str):
                raise ValueError(f"cache['{key}'] must be a string")
            cfg_kwargs[key] = raw[key]
    if "write_allocate" in raw:
        if not isinstance(raw["write_allocate"], bool):
            raise ValueError("cache['write_allocate'] must be a boolean")
        cfg_kwargs["write_allocate"] = raw["write_allocate"]

    try:
        config = _CacheConfig(**cfg_kwargs)
    except ValueError as exc:
        raise ValueError(f"invalid cache config: {exc}") from exc

    return _cached_dmem_for(model, config, timing_enabled=timing,
                            num_lanes=num_lanes)


app = Flask(__name__, static_folder=os.path.join(UI_DIR, "static"), template_folder=os.path.join(UI_DIR, "templates"))
if CORS:
    CORS(app)


# ISA_CONFIGS, PRESETS, and PREDICTOR_CLASSES are imported from sim.harness
# (the standalone backend simulator — single source of truth for the registry).


# ── Demo-program text formatters ────────────────────────────────
def _format_demo_text_words(isa_cfg):
    """Format word-format demo programs (RISC-V, ARM) for the textarea."""
    program = isa_cfg.demo_program()
    comments = _get_demo_comments(isa_cfg.name)
    lines = []
    for i, word in enumerate(program):
        hex_str = f"0x{word:08X}"
        comment = comments[i] if i < len(comments) else ""
        if comment:
            lines.append(f"{hex_str}  # {comment}")
        else:
            lines.append(hex_str)
    return "\n".join(lines)


def _format_demo_text_bytes(isa_cfg):
    """Format byte-format demo programs (x86) for the textarea."""
    annotations = _get_x86_demo_annotations()
    lines = []
    for ann in annotations:
        byte_str = " ".join(f"{b:02X}" for b in ann["bytes"])
        lines.append(f"{byte_str}  # {ann['comment']}")
    if not annotations:
        for b in isa_cfg.demo_program():
            lines.append(f"{b:02X}")
    return "\n".join(lines)


def _get_demo_comments(isa_name):
    if isa_name == "riscv":
        return [
            "ADDI  x1, x0, 10   ; N = 10",
            "ADDI  x2, x0, 0    ; fib_prev = 0",
            "ADDI  x3, x0, 1    ; fib_curr = 1",
            "ADD   x4, x2, x3   ; temp = prev + curr",
            "ADDI  x2, x3, 0    ; prev = curr",
            "ADDI  x3, x4, 0    ; curr = temp",
            "ADDI  x1, x1, -1   ; N--",
            "BNE   x1, x0, loop ; if N != 0 goto loop",
        ]
    elif isa_name == "arm":
        return [
            "MOVZ X1, #10       ; N = 10",
            "MOVZ X2, #0        ; fib_prev = 0",
            "MOVZ X3, #1        ; fib_curr = 1",
            "ADD  X4, X2, X3    ; temp = prev + curr",
            "ADD  X2, X3, XZR   ; prev = curr",
            "ADD  X3, X4, XZR   ; curr = temp",
            "SUB  X1, X1, #1    ; N--",
            "CMP  X1, XZR       ; set flags",
            "B.NE loop          ; if N != 0 goto loop",
        ]
    return []


def _get_x86_demo_annotations():
    return [
        {"bytes": [0xB9, 0x0A, 0x00, 0x00, 0x00], "comment": "MOV ECX, 10  ; N = 10"},
        {"bytes": [0xB8, 0x00, 0x00, 0x00, 0x00], "comment": "MOV EAX, 0   ; fib_prev = 0"},
        {"bytes": [0xBB, 0x01, 0x00, 0x00, 0x00], "comment": "MOV EBX, 1   ; fib_curr = 1"},
        {"bytes": [0x89, 0xC2],                     "comment": "MOV EDX, EAX ; temp = prev"},
        {"bytes": [0x01, 0xDA],                     "comment": "ADD EDX, EBX ; temp += curr"},
        {"bytes": [0x89, 0xD8],                     "comment": "MOV EAX, EBX ; prev = curr"},
        {"bytes": [0x89, 0xD3],                     "comment": "MOV EBX, EDX ; curr = temp"},
        {"bytes": [0x83, 0xE9, 0x01],               "comment": "SUB ECX, 1   ; N--"},
        {"bytes": [0x83, 0xF9, 0x00],               "comment": "CMP ECX, 0   ; set flags"},
        {"bytes": [0x75, 0xF0],                     "comment": "JNE loop     ; if N != 0"},
    ]


# ── Routes ───────────────────────────────────────────────────────
@app.route("/")
@app.route("/rtl_cpu")
def index():
    return render_template("cpu_simulator.html")


@app.route("/lab")
@app.route("/program_lab")
def program_lab():
    """Program Lab — the compiler-first Translation Bench page."""
    return render_template("program_lab.html")


@app.route("/presets")
def list_presets():
    """Return structured preset data grouped by ISA and model."""
    isas = {}
    for name, isa_cfg in ISA_CONFIGS.items():
        isas[name] = {
            "display_name": isa_cfg.display_name,
            "description": isa_cfg.description,
            "program_format": isa_cfg.program_format,
        }

    presets = {}
    for name, p in PRESETS.items():
        presets[name] = {
            "label": p["label"],
            "isa": p["isa"],
            "model": p["model"],
        }

    models = {
        "single_cycle": "Single Cycle",
        "multicycle": "FetDecExe",
        "pipeline": "Pipeline",
        "ooo": "Out-of-Order",
        "superscalar": "Superscalar",
    }

    return jsonify({
        "isas": isas,
        "models": models,
        "presets": presets,
        # MMIO devices are uniform across every preset: the bus composes with
        # the RAM backend and the model's existing dmem injection point.
        "devices": True,
    })


@app.route("/isa/<name>")
def isa_info(name: str):
    """Return ISA info including demo programs in both hex and assembly."""
    if name not in ISA_CONFIGS:
        return jsonify({"error": f"Unknown ISA '{name}'"}), 404

    isa_cfg = ISA_CONFIGS[name]
    reg_names = isa_cfg.register_names()
    program = isa_cfg.demo_program()

    if isa_cfg.program_format == "bytes":
        demo_text = _format_demo_text_bytes(isa_cfg)
    else:
        demo_text = _format_demo_text_words(isa_cfg)

    return jsonify({
        "name": isa_cfg.name,
        "display_name": isa_cfg.display_name,
        "description": isa_cfg.description,
        "num_regs": isa_cfg.num_regs,
        "extensions": list(isa_cfg.extensions),
        "reg_names": reg_names,
        "program_format": isa_cfg.program_format,
        "demo_program": program,
        "demo_program_text": demo_text,
        "demo_program_asm": isa_cfg.demo_program_asm(),
    })


@app.route("/predictors")
def list_predictors():
    """Return available branch predictor options (dynamically discovered)."""
    result = []
    for name, cls in sorted(PREDICTOR_CLASSES.items()):
        result.append({
            "name": name,
            "label": getattr(cls, "ui_label", name),
        })
    return jsonify({"predictors": result})


@app.route("/cache/policies")
def list_cache_policies():
    """Cache replacement policies + the geometry/timing limits the UI needs.

    Policies are auto-discovered by scanning the policies package, exactly like
    /predictors scans the predictors package — dropping in a new policy module
    makes it appear here with no registration step.
    """
    from sim.components.memory.cache import (
        DEFAULT_ASSOC, DEFAULT_LINE_BYTES, DEFAULT_MISS_PENALTY,
        DEFAULT_POLICY, DEFAULT_SIZE_KB, DEFAULT_WRITE_POLICY, WRITE_POLICIES,
    )
    from sim.components.memory.cache.model import (
        MAX_ASSOC, MAX_LINE_BYTES, MAX_MISS_PENALTY, MAX_SIZE_KB,
        MIN_ASSOC, MIN_LINE_BYTES, MIN_SIZE_KB,
    )

    def _pow2_range(lo, hi):
        out, v = [], lo
        while v <= hi:
            out.append(v)
            v *= 2
        return out

    return jsonify({
        "policies": _cache_policy_catalog(),
        "write_policies": list(WRITE_POLICIES),
        "defaults": {
            "size_kb": DEFAULT_SIZE_KB,
            "line_bytes": DEFAULT_LINE_BYTES,
            "assoc": DEFAULT_ASSOC,
            "policy": DEFAULT_POLICY,
            "write_policy": DEFAULT_WRITE_POLICY,
            "write_allocate": True,
            "miss_penalty": DEFAULT_MISS_PENALTY,
        },
        # Only powers of two are legal (index/offset are bit-slices), so hand
        # the UI the exact allowed values rather than a min/max it would have
        # to re-derive.
        "choices": {
            "size_kb": _pow2_range(MIN_SIZE_KB, MAX_SIZE_KB),
            "line_bytes": _pow2_range(MIN_LINE_BYTES, MAX_LINE_BYTES),
            "assoc": _pow2_range(MIN_ASSOC, MAX_ASSOC),
        },
        "miss_penalty_max": MAX_MISS_PENALTY,
        # Models whose presets wire the stall path. Everywhere else the cache
        # collects statistics without changing cycle counts.
        "timing_models": list(_CACHE_TIMING_MODELS),
    })


@app.route("/topology/<path:preset_name>")
def topology(preset_name: str):
    if preset_name not in PRESETS:
        return jsonify({"error": f"Unknown preset '{preset_name}'"}), 404

    isa_name = PRESETS[preset_name]["isa"]
    isa_cfg = ISA_CONFIGS[isa_name]
    demo = isa_cfg.demo_program()

    model = PRESETS[preset_name]["model"]
    num_lanes = _coerce_int(request.args.get("num_lanes", 2), 2)
    if num_lanes is None:
        return jsonify({"error": "'num_lanes' must be an integer"}), 400
    num_lanes = max(1, min(num_lanes, MAX_LANES))
    bp_name = request.args.get("branch_predictor", "")
    bp_stage = request.args.get("prediction_stage", "id")
    if bp_name and bp_name not in PREDICTOR_CLASSES:
        return jsonify({"error": f"Unknown branch predictor '{bp_name}'"}), 400
    bp_cls = PREDICTOR_CLASSES.get(bp_name)
    branch_predictor = bp_cls(prediction_stage=bp_stage) if bp_cls else None

    try:
        if model == "superscalar":
            cpu = PRESETS[preset_name]["build"](demo, num_lanes=num_lanes,
                                                branch_predictor=branch_predictor)
        else:
            kwargs = {}
            if branch_predictor is not None:
                kwargs["branch_predictor"] = branch_predictor
            cpu = PRESETS[preset_name]["build"](demo, **kwargs)
        topo = generate_topology(cpu)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    topo["model"] = model
    return jsonify(topo)


@app.route("/simulate", methods=["POST"])
def simulate():
    body = request.get_json(force=True, silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "JSON body must be an object"}), 400

    preset_name = body.get("preset", "riscv/single_cycle")
    program     = body.get("program", None)
    input_mode  = body.get("input_mode", "hex")
    asm_text    = body.get("asm_text", "")

    cycles = _coerce_int(body.get("cycles", 20), 20)
    if cycles is None:
        return jsonify({"error": "'cycles' must be an integer"}), 400
    cycles = max(0, min(cycles, MAX_CYCLES))
    try:
        initial_input = parse_initial_input(body.get("initial_input"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    # Run-to-completion mode: ignore 'cycles' and simulate until the
    # architectural state settles, capped at MAX_AUTO_CYCLES.
    run_to_completion = bool(body.get("run_to_completion", False))

    num_lanes = _coerce_int(body.get("num_lanes", 2), 2)
    if num_lanes is None:
        return jsonify({"error": "'num_lanes' must be an integer"}), 400
    num_lanes = max(1, min(num_lanes, MAX_LANES))

    bp_name     = body.get("branch_predictor", "")
    bp_stage    = body.get("prediction_stage", "id")
    # Guard the TYPE before the dict lookup: a JSON list/object is unhashable
    # and `x not in dict` would raise TypeError -> raw 500.
    if bp_name is not None and not isinstance(bp_name, str):
        return jsonify({"error": "'branch_predictor' must be a string"}), 400
    if bp_name and bp_name not in PREDICTOR_CLASSES:
        return jsonify({"error": f"Unknown branch predictor '{bp_name}'"}), 400
    bp_cls = PREDICTOR_CLASSES.get(bp_name)
    branch_predictor = bp_cls(prediction_stage=bp_stage) if bp_cls else None

    if not isinstance(preset_name, str):
        return jsonify({"error": "'preset' must be a string"}), 400
    if preset_name not in PRESETS:
        return jsonify({"error": f"Unknown preset '{preset_name}'"}), 400

    isa_name = PRESETS[preset_name]["isa"]
    isa_cfg = ISA_CONFIGS[isa_name]
    model = PRESETS[preset_name]["model"]

    # Assembly mode: assemble text to program
    if input_mode == "asm" and asm_text:
        try:
            program = assemble(isa_name, asm_text)
        except Exception as exc:
            return jsonify({"error": f"Assembly error: {str(exc)}"}), 400

    # If no program provided, use demo
    if not program:
        program = isa_cfg.demo_program()

    if not isinstance(program, (list, tuple)):
        return jsonify({"error": "'program' must be a list"}), 400
    if len(program) > MAX_PROGRAM_WORDS:
        return jsonify({"error": f"program too long (max {MAX_PROGRAM_WORDS} entries)"}), 400

    # Convert hex strings to ints if needed
    try:
        program = [int(p, 0) if isinstance(p, str) else int(p) for p in program]
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"invalid program entry: {exc}"}), 400

    # Per-instruction-class cycle budgets for the "configurable" model.
    cycle_costs = None
    if model == "configurable":
        raw = body.get("cycle_costs") or {}
        if not isinstance(raw, dict):
            return jsonify({"error": "'cycle_costs' must be an object"}), 400
        cycle_costs = {}
        for k in _CYCLE_CLASSES:
            v = _coerce_int(raw.get(k, _DEFAULT_COSTS[k]), _DEFAULT_COSTS[k])
            if v is None:
                return jsonify({"error": f"cycle_costs['{k}'] must be an integer"}), 400
            cycle_costs[k] = max(1, min(v, 64))   # clamp to 1..64 cycles

    try:
        cache_dmem = _build_cache_dmem(body, model, num_lanes)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        devices_spec = _build_devices_spec(body)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    # The device bus wraps whatever RAM/cache backend was requested. MMIO is
    # decoded in front of it, so the cache never sees device traffic.
    bus, device_bank = None, None
    if devices_spec is not None:
        from sim.harness import make_device_bus, finish_device_cpu
        try:
            bus, device_bank = make_device_bus(devices_spec, model,
                                               num_lanes=num_lanes,
                                               backend=cache_dmem)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
    dmem_backend = bus if bus is not None else cache_dmem
    console_events = []
    console_writes = None

    def observe_console(cpu, cycle):
        nonlocal console_writes
        events, console_writes = capture_console_events(cpu, cycle, console_writes)
        console_events.extend(events)

    try:
        if model == "superscalar":
            cpu = PRESETS[preset_name]["build"](program, num_lanes=num_lanes,
                                                branch_predictor=branch_predictor,
                                                **({"dmem": dmem_backend} if dmem_backend else {}))
        elif model == "configurable":
            cpu = PRESETS[preset_name]["build"](program,
                                                branch_predictor=branch_predictor,
                                                cycle_costs=cycle_costs,
                                                **({"dmem": dmem_backend} if dmem_backend else {}))
        else:
            kwargs = {}
            if branch_predictor is not None:
                kwargs["branch_predictor"] = branch_predictor
            if dmem_backend is not None:
                kwargs["dmem"] = dmem_backend
            cpu = PRESETS[preset_name]["build"](program, **kwargs)
        if bus is not None:
            finish_device_cpu(cpu, model, device_bank)
        seed_initial_input(cpu, initial_input)
        if run_to_completion:
            states = run_simulation(cpu, num_cycles=MAX_AUTO_CYCLES,
                                    include_reset=True, until_stable=True,
                                    device_bank=device_bank,
                                    after_tick=observe_console)
        else:
            states = run_simulation(cpu, num_cycles=cycles, include_reset=True,
                                    device_bank=device_bank,
                                    after_tick=observe_console)
    except ValueError as exc:
        # Unsupported encodings for a profile (e.g. x16 on RV32E) raise here;
        # they are client-input errors, not server faults.
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    resp = {
        "preset": preset_name,
        "isa": isa_name,
        "model": model,
        "reg_names": isa_cfg.register_names(),
        "program_format": isa_cfg.program_format,
        "cycles": states,
        "console_events": console_events,
    }
    if run_to_completion:
        # Stopped early == the architectural state settled within the cap.
        # (+1 accounts for the reset cycle prepended by include_reset.)
        resp["run_to_completion"] = True
        resp["completed"] = len(states) < MAX_AUTO_CYCLES + 1
    if cache_dmem is not None:
        # Final cache statistics for the run. The per-cycle set view already
        # rides along inside each cycle's dmem state; this is the summary the
        # UI's readout needs without walking every cycle.
        resp["cache_stats"] = cache_dmem.cache.to_dict()
        resp["cache_stats"]["timing_enabled"] = cache_dmem.timing_enabled
    if device_bank is not None:
        resp["device_summary"] = device_bank.summary()
        resp["devices_enabled"] = True
    if model == "configurable":
        # Time model: clock period (work units/cycle) is set by the busiest
        # class; total time = cycles x period. "cycles" is the TRUE completion
        # (last cycle the architectural state changes, +1) so the trailing
        # settle window doesn't inflate it — the UI shows that fewer
        # cycles/instr costs a longer clock.
        final_sig = _arch_signature(states[-1]) if states else None
        settle = 0
        for i, s in enumerate(states):
            if _arch_signature(s) != final_sig:
                settle = i
        settle_cycle = (settle + 1) if states else 0
        period = _clock_period(cycle_costs)
        resp["time_model"] = {
            "costs": cycle_costs,
            "clock_period": period,
            "work": _CYCLE_WORK,
            "cycles": settle_cycle,
            "total_time": settle_cycle * period,
        }
    return jsonify(resp)


# ── Live sessions: an unbounded run with a sliding client window ─────
# A trace that never ends cannot be one response; these routes keep the CPU
# (and device bank) on the server and hand back each tick's new snapshots.
# The client retains the last N cycles, so memory stays bounded on both ends.

def _prepare_live_cpu(body):
    """Validate a /simulate-style body and build the CPU without running it."""
    preset_name = body.get("preset", "riscv/single_cycle")
    if not isinstance(preset_name, str) or preset_name not in PRESETS:
        raise ValueError(f"Unknown preset '{preset_name}'")
    isa_name = PRESETS[preset_name]["isa"]
    isa_cfg = ISA_CONFIGS[isa_name]
    model = PRESETS[preset_name]["model"]
    initial_input = parse_initial_input(body.get("initial_input"))

    program = body.get("program", None)
    if body.get("input_mode", "hex") == "asm" and body.get("asm_text"):
        try:
            program = assemble(isa_name, body["asm_text"])
        except Exception as exc:
            raise ValueError(f"Assembly error: {exc}")
    if not program:
        program = isa_cfg.demo_program()
    if not isinstance(program, (list, tuple)):
        raise ValueError("'program' must be a list")
    if len(program) > MAX_PROGRAM_WORDS:
        raise ValueError(f"program too long (max {MAX_PROGRAM_WORDS} entries)")
    try:
        program = [int(p, 0) if isinstance(p, str) else int(p) for p in program]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid program entry: {exc}")

    num_lanes = _coerce_int(body.get("num_lanes", 2), 2)
    if num_lanes is None:
        raise ValueError("'num_lanes' must be an integer")
    num_lanes = max(1, min(num_lanes, MAX_LANES))

    bp_name = body.get("branch_predictor", "")
    bp_stage = body.get("prediction_stage", "id")
    if bp_name is not None and not isinstance(bp_name, str):
        raise ValueError("'branch_predictor' must be a string")
    if bp_name and bp_name not in PREDICTOR_CLASSES:
        raise ValueError(f"Unknown branch predictor '{bp_name}'")
    bp_cls = PREDICTOR_CLASSES.get(bp_name)
    branch_predictor = bp_cls(prediction_stage=bp_stage) if bp_cls else None

    cycle_costs = None
    if model == "configurable":
        raw = body.get("cycle_costs") or {}
        if not isinstance(raw, dict):
            raise ValueError("'cycle_costs' must be an object")
        cycle_costs = {}
        for k in _CYCLE_CLASSES:
            v = _coerce_int(raw.get(k, _DEFAULT_COSTS[k]), _DEFAULT_COSTS[k])
            if v is None:
                raise ValueError(f"cycle_costs['{k}'] must be an integer")
            cycle_costs[k] = max(1, min(v, 64))

    cache_dmem = _build_cache_dmem(body, model, num_lanes)
    devices_spec = _build_devices_spec(body)
    bus, bank = None, None
    if devices_spec is not None:
        from sim.harness import make_device_bus, finish_device_cpu
        bus, bank = make_device_bus(devices_spec, model,
                                    num_lanes=num_lanes, backend=cache_dmem)
    dmem_backend = bus if bus is not None else cache_dmem

    if model == "superscalar":
        cpu = PRESETS[preset_name]["build"](
            program, num_lanes=num_lanes, branch_predictor=branch_predictor,
            **({"dmem": dmem_backend} if dmem_backend else {}))
    elif model == "configurable":
        cpu = PRESETS[preset_name]["build"](
            program, branch_predictor=branch_predictor, cycle_costs=cycle_costs,
            **({"dmem": dmem_backend} if dmem_backend else {}))
    else:
        kwargs = {}
        if branch_predictor is not None:
            kwargs["branch_predictor"] = branch_predictor
        if dmem_backend is not None:
            kwargs["dmem"] = dmem_backend
        cpu = PRESETS[preset_name]["build"](program, **kwargs)
    if bus is not None:
        finish_device_cpu(cpu, model, bank)
    seed_initial_input(cpu, initial_input)

    return {
        "cpu": cpu, "bank": bank, "cache": cache_dmem,
        "preset": preset_name, "isa": isa_name, "isa_cfg": isa_cfg,
        "model": model,
    }


def _purge_live_sessions():
    """Drop idle sessions. Caller must hold _LIVE_LOCK."""
    now = time.time()
    for sid, entry in list(_LIVE_SESSIONS.items()):
        if (now - entry["last_used"] > LIVE_IDLE_TTL
                and not entry["lock"].locked()):
            del _LIVE_SESSIONS[sid]


def _live_cache_stats(cache_dmem):
    if cache_dmem is None:
        return None
    stats = cache_dmem.cache.to_dict()
    stats["timing_enabled"] = cache_dmem.timing_enabled
    return stats


def _seed_display_baseline(state, bank):
    """Give the first snapshot of a tick the full framebuffer/palette/pattern
    content. The UI keeps a sliding window, so its delta replay can start at a
    cycle whose earlier deltas were dropped."""
    display = getattr(bank, "display", None)
    devices = (state.get("dmem") or {}).get("devices") if bank is not None else None
    if display is None or not isinstance(devices, dict):
        return
    slot = devices.get("display")
    if isinstance(slot, dict):
        slot["baseline"] = display.baseline()


def _normalize_live_events(raw):
    """Validate live input payloads; returns bank-ready dicts without ``at``."""
    if not isinstance(raw, list) or not raw:
        raise ValueError("'events' must be a non-empty list")
    if len(raw) > LIVE_MAX_EVENTS:
        raise ValueError(f"too many events (max {LIVE_MAX_EVENTS})")
    events = []
    for ev in raw:
        if not isinstance(ev, dict):
            raise ValueError("each event must be an object")
        unknown = set(ev) - {"keyboard", "buttons", "seg7", "at"}
        if unknown:
            raise ValueError(f"unknown event field '{sorted(unknown)[0]}'")
        payload = {}
        kb = ev.get("keyboard")
        if kb is not None:
            if not isinstance(kb, dict) or "key" not in kb:
                raise ValueError("keyboard event needs 'key'")
            try:
                payload["keyboard"] = {"key": int(kb["key"]) & 0xFF,
                                       "down": bool(kb.get("down", True))}
            except (TypeError, ValueError):
                raise ValueError("keyboard 'key' must be an integer")
        btns = ev.get("buttons")
        if btns is not None:
            if not isinstance(btns, dict) or "mask" not in btns:
                raise ValueError("buttons event needs 'mask'")
            try:
                payload["buttons"] = {"mask": int(btns["mask"]) & 0xFF}
            except (TypeError, ValueError):
                raise ValueError("buttons 'mask' must be an integer")
        seg = ev.get("seg7")
        if seg is not None:
            if not isinstance(seg, dict) or "digits" not in seg:
                raise ValueError("seg7 event needs 'digits'")
            try:
                digits = [int(d) & 0x1F for d in list(seg["digits"])[:8]]
            except (TypeError, ValueError):
                raise ValueError("seg7 'digits' must hold integers")
            payload["seg7"] = {"digits": digits}
        if not payload:
            raise ValueError("event has no keyboard/buttons/seg7 payload")
        events.append(payload)
    return events


@app.route("/live/start", methods=["POST"])
def live_start():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "JSON body must be an object"}), 400
    try:
        prep = _prepare_live_cpu(body)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    reset = prep["cpu"].get_cycle_state()
    reset["_cycle"] = 0
    session_id = uuid.uuid4().hex
    entry = {
        "cpu": prep["cpu"], "bank": prep["bank"], "cache": prep["cache"],
        "cycle": 0, "commits": 0, "last_used": time.time(),
        "console_writes": None,
        "lock": threading.Lock(),
        "meta": {
            "preset": prep["preset"], "isa": prep["isa"], "model": prep["model"],
            "reg_names": prep["isa_cfg"].register_names(),
            "program_format": prep["isa_cfg"].program_format,
        },
    }
    with _LIVE_LOCK:
        _purge_live_sessions()
        if len(_LIVE_SESSIONS) >= LIVE_MAX_SESSIONS:
            oldest = min(_LIVE_SESSIONS.items(), key=lambda kv: kv[1]["last_used"])
            if not oldest[1]["lock"].locked():
                del _LIVE_SESSIONS[oldest[0]]
        _LIVE_SESSIONS[session_id] = entry

    resp = dict(entry["meta"])
    resp.update({
        "session": session_id,
        "live": True,
        "cycles": [reset],
        "console_events": [],
        "devices_enabled": entry["bank"] is not None,
    })
    if entry["cache"] is not None:
        resp["cache_stats"] = _live_cache_stats(entry["cache"])
    if entry["bank"] is not None:
        resp["device_summary"] = entry["bank"].summary()
    return jsonify(resp)


@app.route("/live/tick", methods=["POST"])
def live_tick():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "JSON body must be an object"}), 400
    session_id = body.get("session")
    if not isinstance(session_id, str):
        return jsonify({"error": "'session' must be a string"}), 400
    cycles = _coerce_int(body.get("cycles", 200), 200)
    if cycles is None:
        return jsonify({"error": "'cycles' must be an integer"}), 400
    cycles = max(1, min(cycles, LIVE_TICK_MAX))
    snapshot = body.get("snapshot", "cycle")
    if snapshot not in LIVE_SNAPSHOT_MODES:
        return jsonify({"error": "'snapshot' must be 'cycle' or 'tick'"}), 400
    stream = snapshot == "tick"

    with _LIVE_LOCK:
        entry = _LIVE_SESSIONS.get(session_id)
    if entry is None:
        return jsonify({"error": "unknown or expired session"}), 400

    with entry["lock"]:
        if _LIVE_SESSIONS.get(session_id) is not entry:
            return jsonify({"error": "session was stopped"}), 400
        bank = entry["bank"]
        if bank is not None:
            # One snapshot per chunk: keep the per-cycle display/input deltas
            # so the frames written before the final cycle still paint.
            bank.set_hold_deltas(stream)
        console_events = []
        console_writes = entry["console_writes"]

        def observe_console(cpu, cycle):
            nonlocal console_writes
            events, console_writes = capture_console_events(cpu, cycle, console_writes)
            console_events.extend(events)

        try:
            states, commits = step_simulation(
                entry["cpu"], cycles, start_cycle=entry["cycle"],
                commits=entry["commits"], device_bank=bank,
                snapshot_each=not stream, after_tick=observe_console)
        finally:
            if bank is not None:
                bank.set_hold_deltas(False)
        entry["cycle"] += cycles
        entry["commits"] = commits
        entry["console_writes"] = console_writes
        entry["last_used"] = time.time()
        start = entry["cycle"] - len(states) + 1 if states else entry["cycle"]
        if states and bank is not None:
            _seed_display_baseline(states[0], bank)
            if stream:
                bank.flush_deltas()

    resp = {
        "session": session_id,
        "cycles": states,
        "cycle_start": start,
        "cycle_end": entry["cycle"],
        "console_events": console_events,
    }
    if entry["cache"] is not None:
        resp["cache_stats"] = _live_cache_stats(entry["cache"])
    if entry["bank"] is not None:
        resp["device_summary"] = entry["bank"].summary()
    return jsonify(resp)


@app.route("/live/event", methods=["POST"])
def live_event():
    """Queue device input on a running live session.

    A live trace cannot be replayed, so input is scheduled for the session's
    next cycle instead of restarting it. Bodies are the same payloads the
    /simulate device script accepts, minus the trigger (the server stamps the
    absolute cycle).
    """
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "JSON body must be an object"}), 400
    session_id = body.get("session")
    if not isinstance(session_id, str):
        return jsonify({"error": "'session' must be a string"}), 400
    with _LIVE_LOCK:
        entry = _LIVE_SESSIONS.get(session_id)
    if entry is None:
        return jsonify({"error": "unknown or expired session"}), 400
    if entry["bank"] is None:
        return jsonify({"error": "devices are not enabled for this run"}), 400
    try:
        events = _normalize_live_events(body.get("events"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    with entry["lock"]:
        if _LIVE_SESSIONS.get(session_id) is not entry:
            return jsonify({"error": "session was stopped"}), 400
        at_cycle = entry["cycle"]
        entry["bank"].add_events(
            [{"at": {"cycle": at_cycle}, **payload} for payload in events])
        entry["last_used"] = time.time()
    return jsonify({
        "session": session_id,
        "queued": len(events),
        "at_cycle": at_cycle,
    })


@app.route("/live/stop", methods=["POST"])
def live_stop():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "JSON body must be an object"}), 400
    session_id = body.get("session")
    if not isinstance(session_id, str):
        return jsonify({"error": "'session' must be a string"}), 400
    with _LIVE_LOCK:
        entry = _LIVE_SESSIONS.pop(session_id, None)
    return jsonify({"stopped": entry is not None})


@app.route("/compare", methods=["POST"])
def compare():
    """Cycles-to-completion comparison across ISAs x execution models.

    Body: {"source": <Core-C>} for a cross-ISA comparison, or
          {"asm_text": ..., "isa": ...} for a single-ISA (cross-model) one.
    Optional: "models" (default: all five), "num_lanes".

    Each target runs with settle detection (like run_to_completion) but only
    the CYCLE COUNT is returned — no per-cycle states — so a full 3x5 grid
    stays cheap. 'cycles' is the settle point (the cycle the architectural
    state last changed), 'completed' False means the cap was hit. Targets
    that cannot compile/assemble return an 'error' cell instead of failing
    the whole request — the grid itself documents which programs are
    portable to which backends.
    """
    from sim.runner_v2 import STABLE_WINDOW

    body = request.get_json(force=True, silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "JSON body must be an object"}), 400

    source = body.get("source", "")
    asm_text = body.get("asm_text", "")
    if not isinstance(source, str) or not isinstance(asm_text, str):
        return jsonify({"error": "'source'/'asm_text' must be strings"}), 400
    if bool(source.strip()) == bool(asm_text.strip()):
        return jsonify({"error": "Provide exactly one of 'source' (Core-C) "
                                 "or 'asm_text' (assembly)"}), 400

    all_models = sorted({p["model"] for p in PRESETS.values()})
    models = body.get("models", all_models)
    # Every element must be hashable before set() touches it — a list of dicts
    # would raise TypeError here and escape as a raw 500.
    if not isinstance(models, list) or not all(isinstance(m, str) for m in models):
        return jsonify({"error": f"'models' must be a subset of {all_models}"}), 400
    if not set(models) <= set(all_models):
        return jsonify({"error": f"'models' must be a subset of {all_models}"}), 400

    if source.strip():
        isas = sorted(ISA_CONFIGS)          # Core-C: compare across all ISAs
    else:
        isa_name = body.get("isa", "riscv")
        if not isinstance(isa_name, str):
            return jsonify({"error": "'isa' must be a string"}), 400
        if isa_name not in ISA_CONFIGS:
            return jsonify({"error": f"Unknown ISA '{isa_name}'"}), 400
        isas = [isa_name]                   # asm is inherently single-ISA

    num_lanes = _coerce_int(body.get("num_lanes", 2), 2)
    if num_lanes is None:
        return jsonify({"error": "'num_lanes' must be an integer"}), 400
    num_lanes = max(1, min(num_lanes, MAX_LANES))
    try:
        initial_input = parse_initial_input(body.get("initial_input"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    # Per-instruction-class cycle budgets for the "configurable" model. The
    # grid's editable "Custom" column runs configurable with these costs; every
    # other model ignores them. Absent knobs default to DEFAULT_COSTS (all 1 ==
    # single-cycle). Validated/clamped exactly like /simulate.
    raw_costs = body.get("cycle_costs") or {}
    if not isinstance(raw_costs, dict):
        return jsonify({"error": "'cycle_costs' must be an object"}), 400
    cycle_costs = {}
    for k in _CYCLE_CLASSES:
        v = _coerce_int(raw_costs.get(k, _DEFAULT_COSTS[k]), _DEFAULT_COSTS[k])
        if v is None:
            return jsonify({"error": f"cycle_costs['{k}'] must be an integer"}), 400
        cycle_costs[k] = max(1, min(v, 64))   # clamp to 1..64 cycles

    def _final_arch(states):
        """(registers, nonzero-dmem) of the final cycle, for parity checks."""
        last = states[-1]
        regs, mem = None, None
        for name, comp in last.items():
            if not isinstance(comp, dict):
                continue
            if "registers" in comp:
                regs = tuple(comp["registers"])
            if "memory" in comp and "imem" not in name.lower():
                # Full non-zero memory = dense window + sparse high map (the
                # compiled software stack lives high, in memory_hi).
                dense = [(i, v) for i, v in enumerate(comp["memory"]) if v]
                hi = [(int(k), v) for k, v in (comp.get("memory_hi") or {}).items() if v]
                mem = tuple(sorted(dense + hi))
        return regs, mem

    def _run_target(preset_name, program):
        model = PRESETS[preset_name]["model"]
        if model == "superscalar":
            cpu = PRESETS[preset_name]["build"](program, num_lanes=num_lanes)
        elif model == "configurable":
            cpu = PRESETS[preset_name]["build"](program, cycle_costs=cycle_costs)
        else:
            cpu = PRESETS[preset_name]["build"](program)
        seed_initial_input(cpu, initial_input)
        return run_simulation(cpu, num_cycles=MAX_AUTO_CYCLES,
                              include_reset=True, until_stable=True)

    results = []
    for isa in isas:
        # One compile/assemble per ISA, shared by its model rows.
        program, front_err = None, None
        try:
            if source.strip():
                program = assemble(isa, compile_c(source, isa).asm)
            else:
                program = assemble(isa, asm_text)
        except Exception as exc:
            front_err = str(exc)

        # Reference run: cycle counts are only comparable between runs that
        # compute the SAME final state, so every model is parity-checked
        # against this ISA's single_cycle result (the trusted oracle).
        reference = None
        if front_err is None:
            try:
                ref_cpu = PRESETS[f"{isa}/single_cycle"]["build"](program)
                seed_initial_input(ref_cpu, initial_input)
                ref_states = run_simulation(
                    ref_cpu, num_cycles=MAX_AUTO_CYCLES, include_reset=True,
                    until_stable=True)
                if len(ref_states) < MAX_AUTO_CYCLES + 1:
                    reference = _final_arch(ref_states)
            except Exception:
                reference = None

        for model in models:
            preset_name = f"{isa}/{model}"
            entry = {"isa": isa, "model": model, "preset": preset_name}
            if preset_name not in PRESETS:
                entry["error"] = "preset not available"
                results.append(entry)
                continue
            if front_err is not None:
                entry["error"] = front_err
                results.append(entry)
                continue
            if preset_name == "x86/superscalar":
                entry["error"] = ("illustrative-only preset (reuses the "
                                  "RISC-V decoder) — excluded from comparisons")
                results.append(entry)
                continue
            try:
                states = _run_target(preset_name, program)
            except Exception as exc:
                entry["error"] = str(exc)
                results.append(entry)
                continue
            completed = len(states) < MAX_AUTO_CYCLES + 1
            if (completed and reference is not None
                    and _final_arch(states) != reference):
                entry["error"] = ("result diverges from single_cycle — "
                                  "outside this model's verified scope; "
                                  "cycle count would be meaningless")
                results.append(entry)
                continue
            entry["completed"] = completed
            # Settle point = total run minus the quiet detection window.
            entry["cycles"] = (max(0, len(states) - 1 - STABLE_WINDOW)
                               if completed else MAX_AUTO_CYCLES)
            entry["program_len"] = len(program)
            if model == "configurable" and completed:
                # cycles != time: the busiest class sets the clock period, so
                # a config with fewer cycles can still cost more total time.
                period = _clock_period(cycle_costs)
                entry["clock_period"] = period
                entry["total_time"] = entry["cycles"] * period
            results.append(entry)

    return jsonify({"results": results, "models": models, "isas": isas,
                    "cap": MAX_AUTO_CYCLES, "cycle_costs": cycle_costs,
                    "cost_classes": list(_CYCLE_CLASSES)})


@app.route("/assemble", methods=["POST"])
def assemble_endpoint():
    """Assemble text to hex program."""
    body = request.get_json(force=True, silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "JSON body must be an object"}), 400
    isa_name = body.get("isa", "riscv")
    text = body.get("text", "")

    if not isinstance(text, str):
        return jsonify({"error": "'text' must be a string"}), 400
    if not text.strip():
        return jsonify({"error": "Empty assembly text"}), 400

    try:
        program = assemble(isa_name, text)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify({
        "isa": isa_name,
        "program": program,
    })


@app.route("/compile", methods=["POST"])
def compile_endpoint():
    """Compile Core-C source to the selected ISA's assembly (+ pipeline stages).

    Client source is untrusted, so — like /assemble — any compile/assembly
    failure is a 400 with {error}, never a raw 500.
    """
    body = request.get_json(force=True, silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "JSON body must be an object"}), 400

    source = body.get("source", "")
    isa_name = body.get("isa", "riscv")

    if not isinstance(source, str):
        return jsonify({"error": "'source' must be a string"}), 400
    if not source.strip():
        return jsonify({"error": "Empty source"}), 400
    if not isinstance(isa_name, str):
        return jsonify({"error": "'isa' must be a string"}), 400
    if isa_name not in ISA_CONFIGS:
        return jsonify({"error": f"Unknown ISA '{isa_name}'"}), 400

    try:
        result = compile_c(source, isa_name)
    except CompilerError as exc:
        return jsonify({"error": f"Compile error: {exc}"}), 400
    except Exception as exc:  # defensive: untrusted source must never raw-500
        return jsonify({"error": f"Compile error: {exc}"}), 400

    # Assemble the generated asm too, so the UI can hand the program straight to
    # /simulate and so bad codegen surfaces as a 400 rather than downstream.
    try:
        program = assemble(isa_name, result.asm)
    except Exception as exc:
        return jsonify({"error": f"Assembly error: {exc}"}), 400

    return jsonify({
        "isa": isa_name,
        "backend": result.backend,
        "asm": result.asm,
        "stages": {
            "source": source,
            "tokens": result.tokens,
            "ast": result.ast,
            "asm": result.asm,
        },
        "source_map": result.source_map,
        "symbols": result.symbols,
        "program": program,
    })


# ── Core-C example programs (programs/c/*.c) ─────────────────────
C_EXAMPLES_DIR = os.path.join(PROGRAMS_DIR, "c")
_C_NAME_RE = re.compile(r"^[a-z0-9_]+$")


def _c_example_meta(fpath):
    """Parse the header convention of a Core-C sample:
    line 1: '// <name>: <description>'; later: '// Targets: isa, isa (...)'."""
    description, targets = "", []
    try:
        with open(fpath) as f:
            for line in f:
                line = line.strip()
                if not line.startswith("//"):
                    break
                text = line[2:].strip()
                m = re.match(r"^Targets:\s*([^(]+)", text, re.IGNORECASE)
                if m:
                    targets = [t.strip() for t in m.group(1).split(",") if t.strip()]
                    continue
                m = re.match(r"^[\w.]+:\s*(.+)$", text)
                if m and not description:
                    description = m.group(1)
    except OSError:
        pass
    return description, targets


@app.route("/compiler/examples")
def list_c_examples():
    """Catalog of Core-C sample programs for the compiler tab."""
    items = []
    if os.path.isdir(C_EXAMPLES_DIR):
        for fname in sorted(os.listdir(C_EXAMPLES_DIR)):
            if not fname.endswith(".c"):
                continue
            name = os.path.splitext(fname)[0]
            description, targets = _c_example_meta(
                os.path.join(C_EXAMPLES_DIR, fname))
            items.append({
                "name": name,
                "label": name.replace("_", " ").title(),
                "file": fname,
                "description": description,
                "targets": targets,
            })
    return jsonify({"items": items})


@app.route("/compiler/examples/<name>")
def get_c_example(name):
    """Content of a single Core-C sample (name without the .c extension)."""
    if not _C_NAME_RE.match(name):
        return jsonify({"error": "Invalid example name"}), 400
    fpath = os.path.join(C_EXAMPLES_DIR, name + ".c")
    real = os.path.realpath(fpath)
    if not real.startswith(os.path.realpath(C_EXAMPLES_DIR) + os.sep):
        return jsonify({"error": "Invalid example name"}), 400
    if not os.path.isfile(real):
        return jsonify({"error": "Example not found"}), 404
    with open(real) as f:
        return jsonify({"name": name, "content": f.read()})


@app.route("/cheatsheet/<isa_name>")
def cheatsheet(isa_name: str):
    """Instruction help for an ISA, localized via ``?lang=<code>``.

    Unknown ISAs are 404; malformed or not-installed language codes are 400.
    """
    lang = request.args.get("lang")
    try:
        data = get_help(isa_name, lang)
    except UnknownLanguageError as exc:
        return jsonify({"error": str(exc)}), 400
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404
    return jsonify(data)


@app.route("/program-help")
def program_help():
    """Generic simulator usage help, localized via ``?lang=<code>``.

    Malformed or not-installed language codes are 400; English is the default
    and the per-field fallback.
    """
    try:
        data = get_program_help(request.args.get("lang"))
    except UnknownLanguageError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(data)


@app.route("/component-help")
def component_help():
    """Per-component descriptions for the datapath detail panel.

    Localized via ``?lang=<code>``; unknown or malformed codes are 400. Inputs
    and outputs are not part of this payload -- the UI reads them from
    ``/topology`` so they stay accurate for every model.
    """
    try:
        data = get_component_help(request.args.get("lang"))
    except UnknownLanguageError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(data)


# ── Example programs ─────────────────────────────────────────────
_VALID_ISAS = {"riscv", "rv32e", "rv32im", "rv32em", "arm", "x86"}
_CATEGORY_LABELS = {
    "instructions": "Instructions",
    "hazards": "Pipeline Hazards",
    "branch_prediction": "Branch Prediction",
    "cycle_efficiency": "Cycle Efficiency (compare models)",
    "algorithms": "Algorithms",
    "devices": "Memory-Mapped Devices",
}
_CATEGORY_ORDER = ["instructions", "hazards", "branch_prediction", "cycle_efficiency", "devices", "algorithms"]


def _extract_title(filepath):
    """Extract title from first comment line: '; === Title ===' -> 'Title'."""
    try:
        with open(filepath, "r") as f:
            for line in f:
                line = line.strip()
                if line.startswith(";"):
                    m = re.match(r";\s*===\s*(.+?)\s*===", line)
                    if m:
                        return m.group(1)
    except OSError:
        pass
    # Fallback: derive from filename
    name = os.path.splitext(os.path.basename(filepath))[0]
    return name.replace("_", " ").title()


@app.route("/examples")
def list_examples():
    """Return catalog of example programs grouped by ISA and category."""
    catalog = {}
    if not os.path.isdir(PROGRAMS_DIR):
        return jsonify(catalog)

    for isa in sorted(os.listdir(PROGRAMS_DIR)):
        isa_dir = os.path.join(PROGRAMS_DIR, isa)
        if isa not in _VALID_ISAS or not os.path.isdir(isa_dir):
            continue
        isa_cat = {}
        for cat in _CATEGORY_ORDER:
            cat_dir = os.path.join(isa_dir, cat)
            if not os.path.isdir(cat_dir):
                continue
            items = []
            for fname in sorted(os.listdir(cat_dir)):
                if not fname.endswith(".asm"):
                    continue
                fpath = os.path.join(cat_dir, fname)
                name = os.path.splitext(fname)[0]
                label = _extract_title(fpath)
                items.append({
                    "name": name,
                    "label": label,
                    "file": f"{isa}/{cat}/{fname}",
                })
            if items:
                isa_cat[cat] = {
                    "label": _CATEGORY_LABELS.get(cat, cat),
                    "items": items,
                }
        if isa_cat:
            catalog[isa] = isa_cat
    return jsonify(catalog)


@app.route("/examples/<path:filepath>")
def get_example(filepath):
    """Return the content of a single example program file."""
    parts = filepath.split("/")
    if len(parts) != 3:
        return jsonify({"error": "Invalid path"}), 400
    isa, category, filename = parts

    # Validate components
    if isa not in _VALID_ISAS:
        return jsonify({"error": f"Unknown ISA '{isa}'"}), 400
    # An embedded NUL must be rejected HERE: it survives the ".." and
    # basename checks, and os.path.realpath() below raises ValueError on it
    # ("embedded null character in path") -> raw 500 instead of a JSON 400.
    if "\x00" in filepath:
        return jsonify({"error": "Invalid path"}), 400
    if ".." in filepath or filename != os.path.basename(filename):
        return jsonify({"error": "Invalid path"}), 400
    if not filename.endswith(".asm"):
        return jsonify({"error": "Invalid file type"}), 400

    fpath = os.path.join(PROGRAMS_DIR, isa, category, filename)

    # Containment guard: resolve symlinks / "." segments and confirm the
    # real path stays inside PROGRAMS_DIR before opening.
    real = os.path.realpath(fpath)
    if not real.startswith(os.path.realpath(PROGRAMS_DIR) + os.sep):
        return jsonify({"error": "Invalid path"}), 400
    if not os.path.isfile(real):
        return jsonify({"error": "File not found"}), 404

    with open(real, "r") as f:
        content = f.read()

    return jsonify({"file": filepath, "content": content})


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "").lower() in ("1", "true", "yes")
    app.run(debug=debug, port=5051)
