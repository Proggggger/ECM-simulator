"""Interrupt wiring between the device bus and the fetch unit.

The single-cycle family (``single_cycle`` and ``configurable``) takes the
interrupt at the fetch PC: the instruction in flight commits, then the PC is
redirected to the handler and the next sequential PC becomes ``SAVED_PC``.
That is exact for those models, so this is where v1 enables interrupts.

Other execution models need front-end drain (pipeline/OoO/superscalar) or an
IR flush (multicycle); their model-specific take point is documented as a
limitation in ``DEVICES.md`` and they keep polling access unchanged.

The helper appends wires to an already-built CPU, so presets need no changes
and unwired fetch ports keep their zero defaults.
"""
from __future__ import annotations

from sim.component.wire import Wire

INTERRUPT_MODELS = ("single_cycle", "configurable")


def supports_interrupts(model: str) -> bool:
    return model in INTERRUPT_MODELS


def wire_interrupts(cpu, bus_name: str = "dmem", fetch_name: str = "fetch") -> None:
    """Connect the bus's interrupt interface to the fetch unit.

    Call only for a model in :data:`INTERRUPT_MODELS`; other models must not
    take interrupts at the fetch PC (they would be imprecise).
    """
    # The branch/stall signals that outrank an interrupt are resolved later in
    # the evaluation order than fetch, which is why the fetch unit makes the
    # decision at its clock edge and the bus reads the settled result.
    cpu.wires.extend([
        Wire(bus_name, "irq_req", fetch_name, "irq_req"),
        Wire(bus_name, "irq_vector", fetch_name, "irq_vector"),
        Wire(bus_name, "ret_req", fetch_name, "ret_req"),
        Wire(bus_name, "saved_pc", fetch_name, "ret_pc"),
        Wire(fetch_name, "irq_taken", bus_name, "irq_ack"),
        Wire(fetch_name, "pc4_out", bus_name, "irq_pc"),
    ])
    # Direct reference: the take decision (and the PC it abandons) is only
    # final after fetch.rising_edge, which runs before the bus in every eval
    # order. Reading the port through the wire would re-introduce the stale
    # phase-2 value.
    cpu.components[bus_name]._fetch = cpu.components[fetch_name]
