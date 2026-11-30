"""Core-C input() seeding and simulator console regression tests."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from api.app import app
from sim.compiler import compile_c
from sim.compiler.errors import CompilerError
from sim.components.memory.cache import CacheConfig, CachedMultiPortDataMemory
from sim.components.memory.dmem import INPUT_ADDR, PRINT_ADDR
from sim.harness import (
    PRESETS, assemble, build_cpu, compile_and_simulate, parse_initial_input,
    seed_initial_input,
)
from sim.runner_v2 import capture_console_events, run_simulation

ISAS = ("riscv", "rv32e", "rv32im", "rv32em", "arm", "x86")
INPUT_SOURCE = "int main() { int x = input(); print(x + 2); return x; }"
PRINT_ASM = """
ADDI t0, x0, 2040
ADDI t1, x0, -1
SW   t1, 0(t0)
ADDI t1, x0, 7
SW   t1, 0(t0)
loop:
BEQ  x0, x0, loop
"""
EXPECTED_PRINTS = [{"cycle": 3, "value": -1}, {"cycle": 5, "value": 7}]


@pytest.fixture
def client():
    app.config["TESTING"] = True
    return app.test_client()


@pytest.mark.parametrize("isa", ISAS)
@pytest.mark.parametrize("raw,expected", [
    ("42", 42),
    ("0x2A", 42),
    ("-1", 0xFFFFFFFF),
    ("0xFFFFFFFF", 0xFFFFFFFF),
])
def test_input_builtin_reads_seeded_word_on_every_isa(isa, raw, expected):
    result = compile_and_simulate(
        isa, "single_cycle", INPUT_SOURCE, cycles=80, initial_input=raw)
    signed = expected - 0x1_0000_0000 if expected & 0x8000_0000 else expected
    assert result.mem_at(INPUT_ADDR) == expected
    assert result.mem_at(PRINT_ADDR) == (signed + 2) & 0xFFFFFFFF


@pytest.mark.parametrize("isa", ISAS)
def test_input_builtin_rejects_arguments(isa):
    with pytest.raises(CompilerError, match=r"input\(\) takes no arguments"):
        compile_c("int main() { input(1); return 0; }", isa)


def test_user_function_named_input_shadows_the_builtin():
    source = """
int input() { return 7; }
int main() { print(input()); return input(); }
"""
    result = compile_and_simulate(
        "riscv", "single_cycle", source, cycles=80, initial_input=99)
    assert result.mem_at(INPUT_ADDR) == 99
    assert result.mem_at(PRINT_ADDR) == 7


@pytest.mark.parametrize("raw,expected", [
    (None, None),
    (0, 0),
    (-0x8000_0000, 0x8000_0000),
    (0xFFFF_FFFF, 0xFFFF_FFFF),
    (" +42 ", 42),
    ("-0x2A", 0xFFFF_FFD6),
    ("0XFFFFFFFF", 0xFFFF_FFFF),
])
def test_parse_initial_input_accepts_decimal_and_hex(raw, expected):
    assert parse_initial_input(raw) == expected


@pytest.mark.parametrize("raw", [
    True, False, 1.5, [], {}, "", "0x", "--1", "1.0", "0b10",
    -0x8000_0001, 0x1_0000_0000,
])
def test_parse_initial_input_rejects_invalid_values(raw):
    with pytest.raises(ValueError, match="initial_input"):
        parse_initial_input(raw)


@pytest.mark.parametrize("preset,extra", [
    ("riscv/single_cycle", {}),
    ("riscv/single_cycle", {"cache": True}),
    ("riscv/single_cycle", {"cache": {"timing_enabled": True}}),
    ("riscv/single_cycle", {"devices": True}),
    ("riscv/single_cycle", {"cache": True, "devices": True}),
    ("riscv/superscalar", {"cache": True}),
    ("riscv/superscalar", {"devices": True}),
    ("riscv/superscalar", {"cache": True, "devices": True}),
])
def test_api_seeds_plain_cached_device_and_multiport_memory(client, preset, extra):
    response = client.post("/simulate", json={
        "preset": preset,
        "input_mode": "asm",
        "asm_text": "ADDI x1, x0, 0",
        "cycles": 0,
        "initial_input": "0xFFFFFFFF",
        **extra,
    })
    assert response.status_code == 200, response.get_data(as_text=True)
    reset = response.get_json()["cycles"][0]
    assert reset["dmem"]["memory"][INPUT_ADDR >> 2] == 0xFFFFFFFF


@pytest.mark.parametrize("endpoint", ["/simulate", "/compare", "/live/start"])
@pytest.mark.parametrize("bad", ["0x", True, 1.5, [], 0x1_0000_0000])
def test_api_rejects_invalid_initial_input(client, endpoint, bad):
    body = {"initial_input": bad}
    if endpoint == "/simulate":
        body.update({"preset": "riscv/single_cycle", "cycles": 0,
                     "input_mode": "asm", "asm_text": "ADDI x1, x0, 0"})
    elif endpoint == "/compare":
        body.update({"source": "int main() { return input(); }",
                     "models": ["single_cycle"]})
    else:
        body.update({"preset": "riscv/single_cycle", "input_mode": "asm",
                     "asm_text": "ADDI x1, x0, 0"})
    response = client.post(endpoint, json=body)
    assert response.status_code == 400, response.get_data(as_text=True)
    assert "initial_input" in response.get_json()["error"]


def test_compare_accepts_initial_input_for_every_isa(client):
    response = client.post("/compare", json={
        "source": "int main() { return input() + 1; }",
        "models": ["single_cycle"],
        "initial_input": "0x2A",
    })
    assert response.status_code == 200, response.get_data(as_text=True)
    results = response.get_json()["results"]
    assert {row["isa"] for row in results} == set(ISAS)
    assert all(row.get("completed") and "error" not in row for row in results)


def test_finite_console_events_match_committed_print_stores(client):
    response = client.post("/simulate", json={
        "preset": "riscv/single_cycle", "input_mode": "asm",
        "asm_text": PRINT_ASM, "cycles": 10,
    })
    assert response.status_code == 200, response.get_data(as_text=True)
    data = response.get_json()
    assert data["console_events"] == EXPECTED_PRINTS
    for event in EXPECTED_PRINTS:
        dmem = data["cycles"][event["cycle"]]["dmem"]
        assert dmem["wen"] == 1
        assert dmem["write_addr"] == PRINT_ADDR
        assert dmem["wdata"] & 0xFFFFFFFF == event["value"] & 0xFFFFFFFF


def test_run_to_completion_preserves_console_events(client):
    response = client.post("/simulate", json={
        "preset": "riscv/single_cycle", "input_mode": "asm",
        "asm_text": PRINT_ASM, "run_to_completion": True,
    })
    assert response.status_code == 200, response.get_data(as_text=True)
    data = response.get_json()
    assert data["completed"] is True
    assert data["console_events"] == EXPECTED_PRINTS


def _start_live(client, asm=PRINT_ASM, initial_input=None):
    response = client.post("/live/start", json={
        "preset": "riscv/single_cycle", "input_mode": "asm",
        "asm_text": asm, "initial_input": initial_input,
    })
    assert response.status_code == 200, response.get_data(as_text=True)
    return response.get_json()


def _tick_live(client, sid, cycles, snapshot="cycle"):
    response = client.post("/live/tick", json={
        "session": sid, "cycles": cycles, "snapshot": snapshot,
    })
    assert response.status_code == 200, response.get_data(as_text=True)
    return response.get_json()


def test_live_full_and_stream_modes_report_the_same_print_events(client):
    full = _start_live(client)
    stream = _start_live(client)
    try:
        assert full["console_events"] == []
        assert stream["console_events"] == []
        full_events = _tick_live(client, full["session"], 20)["console_events"]
        stream_events = []
        for _ in range(2):
            chunk = _tick_live(client, stream["session"], 10, snapshot="tick")
            assert len(chunk["cycles"]) == 1
            stream_events.extend(chunk["console_events"])
        assert full_events == EXPECTED_PRINTS
        assert stream_events == EXPECTED_PRINTS
    finally:
        client.post("/live/stop", json={"session": full["session"]})
        client.post("/live/stop", json={"session": stream["session"]})


def test_live_ticks_do_not_reseed_input_after_a_program_write(client):
    asm = """
ADDI t0, x0, 2036
ADDI t1, x0, 7
SW   t1, 0(t0)
loop:
BEQ  x0, x0, loop
"""
    started = _start_live(client, asm=asm, initial_input=42)
    sid = started["session"]
    try:
        assert started["cycles"][0]["dmem"]["memory"][INPUT_ADDR >> 2] == 42
        first = _tick_live(client, sid, 10, snapshot="tick")["cycles"][-1]
        second = _tick_live(client, sid, 10, snapshot="tick")["cycles"][-1]
        assert first["dmem"]["memory"][INPUT_ADDR >> 2] == 7
        assert second["dmem"]["memory"][INPUT_ADDR >> 2] == 7
    finally:
        client.post("/live/stop", json={"session": sid})


@pytest.mark.parametrize("preset", [p for p in PRESETS if p != "x86/superscalar"])
def test_console_events_align_with_print_memory_commits_across_models(preset):
    source = """
    int main() {
        int x = input();
        print(x + 1);
        print(x + 2);
        return x;
    }
    """
    isa = PRESETS[preset]["isa"]
    cpu = build_cpu(preset, assemble(isa, compile_c(source, isa).asm))
    seed_initial_input(cpu, 7)
    events = []
    previous_writes = None

    def observe_console(cpu, cycle):
        nonlocal previous_writes
        found, previous_writes = capture_console_events(cpu, cycle, previous_writes)
        events.extend(found)

    states = run_simulation(cpu, num_cycles=120, include_reset=True,
                            after_tick=observe_console)
    values = [event["value"] for event in events]
    assert values[:2] == [8, 9], preset
    assert set(values) <= {8, 9}, preset
    assert [event["cycle"] for event in events] == sorted(
        event["cycle"] for event in events), preset

    print_word = PRINT_ADDR >> 2
    for cycle in range(1, len(states)):
        before = states[cycle - 1]["dmem"]["memory"][print_word]
        after = states[cycle]["dmem"]["memory"][print_word]
        if before != after:
            committed = [event for event in events if event["cycle"] == cycle]
            assert committed, (preset, cycle, before, after)
            assert committed[-1]["value"] == after, (preset, cycle, committed, after)


@pytest.mark.parametrize("model", [
    "single_cycle", "configurable", "multicycle", "pipeline", "ooo", "superscalar",
])
def test_console_capture_keeps_consecutive_identical_print_stores(model):
    asm = """
ADDI t0, x0, 2040
ADDI t1, x0, 7
SW   t1, 0(t0)
SW   t1, 0(t0)
loop:
BEQ  x0, x0, loop
"""
    preset = f"riscv/{model}"
    cpu = build_cpu(preset, assemble("riscv", asm))
    events = []
    previous = None

    def observe_console(cpu, cycle):
        nonlocal previous
        found, previous = capture_console_events(cpu, cycle, previous)
        events.extend(found)

    run_simulation(cpu, num_cycles=80, include_reset=True,
                   after_tick=observe_console)
    assert [event["value"] for event in events[:2]] == [7, 7], preset


def test_console_capture_keeps_consecutive_identical_compiled_prints():
    preset = "riscv/superscalar"
    cpu = build_cpu(preset, assemble(
        "riscv", compile_c("int main() { print(7); print(7); return 0; }", "riscv").asm))
    events = []
    previous = None

    def observe_console(cpu, cycle):
        nonlocal previous
        found, previous = capture_console_events(cpu, cycle, previous)
        events.extend(found)

    run_simulation(cpu, num_cycles=40, include_reset=True,
                   after_tick=observe_console)
    assert [event["value"] for event in events[:2]] == [7, 7]


def test_console_capture_deduplicates_held_single_port_signals():
    cpu = build_cpu("riscv/single_cycle", [0])
    dmem = cpu.components["dmem"]
    dmem["wen"] = 1
    dmem["waddr_valid"] = 1
    dmem["waddr"] = PRINT_ADDR
    dmem["wdata"] = 0xFFFFFFFF

    events, previous = capture_console_events(cpu, 5)
    assert events == [{"cycle": 5, "value": -1}]
    events, previous = capture_console_events(cpu, 6, previous)
    assert events == []
    dmem["wen"] = 0
    events, previous = capture_console_events(cpu, 7, previous)
    assert events == []
    dmem["wen"] = 1
    events, previous = capture_console_events(cpu, 8, previous)
    assert events == [{"cycle": 8, "value": -1}]


def test_console_capture_reports_each_multiport_print_in_lane_order():
    cpu = build_cpu("riscv/superscalar", [0], num_lanes=2)
    dmem = cpu.components["dmem"]
    dmem["mem_write_0"] = 1
    dmem["addr_0"] = PRINT_ADDR
    dmem["wdata_0"] = 11
    dmem["mem_write_1"] = 1
    dmem["addr_1"] = PRINT_ADDR
    dmem["wdata_1"] = 22
    events, previous = capture_console_events(cpu, 9)
    assert events == [{"cycle": 9, "value": 11}, {"cycle": 9, "value": 22}]
    events, previous = capture_console_events(cpu, 10, previous)
    assert events == []


def test_console_capture_waits_for_timed_multiport_cache_commit():
    dmem = CachedMultiPortDataMemory(
        num_lanes=2, config=CacheConfig(miss_penalty=2), timing_enabled=True)
    cpu = build_cpu("riscv/superscalar", [0], num_lanes=2, dmem=dmem)
    dmem["mem_write_0"] = 1
    dmem["addr_0"] = PRINT_ADDR
    dmem["wdata_0"] = 33
    previous = None

    for cycle in (1, 2):
        dmem.rising_edge()
        events, previous = capture_console_events(cpu, cycle, previous)
        assert events == []
    dmem.rising_edge()
    events, previous = capture_console_events(cpu, 3, previous)
    assert events == [{"cycle": 3, "value": 33}]
    assert dmem._mem[PRINT_ADDR >> 2] == 33


def test_ui_exposes_input_and_console_contracts():
    root = os.path.join(os.path.dirname(__file__), "..")
    with open(os.path.join(root, "ui", "templates", "cpu_simulator.html")) as f:
        simulator_html = f.read()
    with open(os.path.join(root, "ui", "templates", "program_lab.html")) as f:
        lab_html = f.read()
    with open(os.path.join(root, "ui", "static", "js", "cpu_simulator.js")) as f:
        simulator_js = f.read()
    with open(os.path.join(root, "ui", "static", "js", "program_lab.js")) as f:
        lab_js = f.read()

    for element_id in ("initial-input", "btn-console", "console-window",
                       "console-output", "console-status", "btn-console-clear",
                       "btn-console-close"):
        assert f'id="{element_id}"' in simulator_html
    assert 'id="initial-input"' in lab_html
    for token in ("initial_input: initialInput", "body.initial_input = initialInput",
                  "resetConsole(data.console_events", "appendConsoleEvents(data.console_events",
                  "renderConsole();", "window.__labHandoffInput"):
        assert token in simulator_js
    for token in ("initial_input: initialInput", "input: initialInputIn.value.trim()",
                  "setCustomValidity", "0[xX][0-9a-fA-F]", "sim.console_events",
                  "console_events: data.console_events"):
        assert token in lab_js
