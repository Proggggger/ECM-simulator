"""
Simulation runner for the component-based CPU.

Drives a CPU object for N clock cycles and returns a list of
per-cycle state snapshots as plain Python dicts, ready for JSON.

``until_stable=True`` turns ``num_cycles`` into a CAP and stops early once the
program has run to completion: the architectural state (register files + data
memories) has been unchanged for ``stable_window`` consecutive cycles. The
window must exceed the longest architecturally-quiet stretch a *live* program
can produce, and the slow case is the multicycle model (~3-5 cycles/instruction)
running a software multiply/divide: the quiet gap between two result updates is
one loop-body iteration (measured max 39 cycles across the sample programs — and
bounded by the loop-body length, NOT the operand magnitude, since every
iteration updates the accumulator), so 64 gives a comfortable margin. A window
that was too short (the old 32) FALSELY settled mid-multiply and returned a
wrong "completed" result; 64 fixes that. PC is deliberately NOT part of the
signature: a finished program may sit in a state-preserving loop (compiled code
returns into an idle spin) or run off into forward NOPs — both freeze committed
state, which is exactly what this detects.
"""
from __future__ import annotations
from sim.component.wire import CPU
from sim.components.memory.dmem import PRINT_ADDR

# Consecutive architecturally-quiet cycles => the program has completed. Sized
# to exceed the longest quiet stretch a live multicycle software-multiply loop
# can produce (max observed 39; see module docstring).
STABLE_WINDOW = 64


def _arch_signature(state: dict) -> tuple:
    """Hashable snapshot of architectural state: every component's register
    file plus every data memory (instruction memories excluded). Device state
    participates through the bus's ``device_sig`` so a program waiting on a
    key is not mistaken for a finished one."""
    sig = []
    for name in sorted(state):
        comp = state[name]
        if not isinstance(comp, dict):
            continue
        if "registers" in comp:
            sig.append((name, "r", tuple(comp["registers"])))
        if "memory" in comp and "imem" not in name.lower():
            # Full memory = dense low window + sparse high map (the software
            # stack lives high, so hashing only the window would miss stack
            # churn and settle prematurely).
            words = list(enumerate(comp["memory"]))
            hi = comp.get("memory_hi") or {}
            words.extend(sorted((int(k), v) for k, v in hi.items()))
            sig.append((name, "m", tuple(words)))
        if "device_sig" in comp:
            sig.append((name, "d", comp["device_sig"]))
    return tuple(sig)


def _retired_this_cycle(cpu) -> bool:
    """True if a register or data write committed on the tick just executed."""
    rf = cpu.components.get("regfile")
    if rf is not None:
        if "wen" in rf.ports_spec and rf["wen"]:
            return True
        for name in rf.ports_spec:
            if name.startswith("wen_") and rf[name]:
                return True
    dm = cpu.components.get("dmem")
    if dm is not None:
        if "wen" in dm.ports_spec and dm["wen"]:
            return True
        for name in dm.ports_spec:
            if name.startswith("mem_write_") and dm[name]:
                return True
    return False


def _fetch_window(cpu):
    """(pc, pc_end) of the group the fetch unit is about to issue."""
    fetch = cpu.components.get("fetch")
    if fetch is None:
        return None, None
    pc = int(fetch["pc_out"])
    if "pc_next_group" in fetch.ports_spec:
        return pc, int(fetch["pc_next_group"])
    return pc, pc + 4


def capture_console_events(cpu: CPU, cycle: int, previous_writes=None):
    """Return print stores committed by the last tick and their signatures.

    Ports are inspected directly so callers can keep stream mode fast. The
    instruction identity distinguishes consecutive equal stores from one store
    held across stall cycles.
    """
    dmem = cpu.components.get("dmem")
    if dmem is None:
        return [], previous_writes
    rob = cpu.components.get("rob")
    fetch = cpu.components.get("fetch")
    if rob is not None and "commit_tag" in rob.ports_spec:
        origin = ("rob", int(rob["commit_tag"]))
    elif fetch is not None and "pc_out" in fetch.ports_spec:
        origin = ("fetch", int(fetch["pc_out"]))
    else:
        origin = None
    if "wen" in dmem.ports_spec:
        addr = int(dmem["waddr"] if dmem["waddr_valid"] else dmem["addr"])
        writes = ((addr, int(dmem["wdata"]), origin) if dmem["wen"] else None,)
    else:
        writes = tuple(
            (int(dmem[f"addr_{i}"]), int(dmem[f"wdata_{i}"]), origin)
            if dmem[f"mem_write_{i}"] else None
            for i in range(dmem.num_lanes))
    if previous_writes is None:
        previous_writes = (None,) * len(writes)

    backend = dmem
    while hasattr(backend, "_backend"):
        backend = backend._backend
    if getattr(backend, "timing_enabled", False) and getattr(backend, "_busy", 0) > 0:
        return [], previous_writes

    events = []
    print_word = (PRINT_ADDR >> 2) % len(dmem._mem)
    for write, previous in zip(writes, previous_writes):
        if write is None or write == previous:
            continue
        addr, value, _ = write
        if (addr >> 2) % len(dmem._mem) == print_word:
            signed = value - 0x1_0000_0000 if value & 0x8000_0000 else value
            events.append({"cycle": cycle, "value": signed})
    return events, writes


def step_simulation(cpu: CPU, num_cycles: int, start_cycle: int = 0,
                    commits: int = 0, device_bank=None,
                    snapshot_each: bool = True, after_tick=None):
    """Advance a live CPU by ``num_cycles``, returning ``(states, commits)``.

    Unlike :func:`run_simulation` this keeps no history: each state's ``_cycle``
    is its absolute cycle number, so a caller can retain only a sliding window.

    ``snapshot_each=False`` builds only the chunk's final state. Building a
    snapshot is several times a tick (the dense memory window dominates), so a
    stream client that does not scrub cycle-by-cycle history runs much faster.
    Device deltas are kept by the caller holding them across the chunk (see
    :meth:`DeviceBank.set_hold_deltas`). ``after_tick(cpu, absolute_cycle)``
    observes every clock edge even when snapshots are sparse.
    """
    states = []
    for i in range(num_cycles):
        cycle = start_cycle + i
        if device_bank is not None:
            pc, pc_end = _fetch_window(cpu)
            device_bank.apply_due(cycle, commits, pc, pc_end)
        cpu.tick()
        if after_tick is not None:
            after_tick(cpu, cycle + 1)
        if snapshot_each or i == num_cycles - 1:
            state = cpu.get_cycle_state()
            state["_cycle"] = cycle + 1
            states.append(state)
        if device_bank is not None:
            retired = 1 if _retired_this_cycle(cpu) else 0
            commits += retired
            device_bank.note_commits(retired)
    return states, commits


def run_simulation(cpu: CPU, num_cycles: int = 50, include_reset: bool = False,
                   until_stable: bool = False,
                   stable_window: int = STABLE_WINDOW,
                   device_bank=None, after_tick=None) -> list[dict]:
    states = []
    commits = 0
    if include_reset:
        # Cycle 0: initial reset state before any tick (empty pipeline)
        state = cpu.get_cycle_state()
        state["_cycle"] = 0
        states.append(state)

    prev_sig = None
    streak = 0
    for cycle in range(num_cycles):
        if device_bank is not None:
            # Inputs land at a clock boundary, before any combinational work.
            pc, pc_end = _fetch_window(cpu)
            device_bank.apply_due(cycle, commits, pc, pc_end)
        cpu.tick()
        if after_tick is not None:
            after_tick(cpu, cycle + 1)
        state = cpu.get_cycle_state()
        state["_cycle"] = len(states)
        states.append(state)
        if device_bank is not None:
            retired = 1 if _retired_this_cycle(cpu) else 0
            commits += retired
            device_bank.note_commits(retired)   # timer clock in "commits" mode
        if until_stable:
            sig = _arch_signature(state)
            streak = streak + 1 if sig == prev_sig else 0
            prev_sig = sig
            # Scheduled input means the program is waiting, not done.
            if device_bank is not None and device_bank.has_pending():
                streak = 0
            if streak >= stable_window:
                break
    return states
