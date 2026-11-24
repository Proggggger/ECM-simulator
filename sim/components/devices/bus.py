"""Memory-mapped-I/O bus in front of the data-memory backend.

``DeviceBus`` masks ``DataMemory``'s exact port surface and composes a RAM
backend (plain, cached, or multi-port). Addresses inside the MMIO window are
decoded here, *before* the backend's ``(addr >> 2) % size`` wrap, so an MMIO
address never aliases RAM and existing programs are bit-identical.

Device accesses bypass the cache by construction: when an access is MMIO the
bus drives the backend with a zero address and no write/read enable, so the
cache never observes (or stalls on) device traffic.
"""
from __future__ import annotations

from sim.component.base import ComponentBase, Port
from sim.components.memory.dmem import (
    DEFAULT_MEM_WORDS, STATE_WINDOW, memory_snapshot,
)

from .bank import DeviceBank


class DeviceBus(ComponentBase):
    """Single-port data memory fronted by the device bank."""
    name = "device_bus"
    ui_label = "Data Memory + Devices"
    ui_category = "memory"
    ports_spec = {
        "addr":  Port(32, "in",  "Read address (byte)"),
        "waddr": Port(32, "in",  "Write address (byte)"),
        "waddr_valid": Port(1, "in", "1 = use waddr (else fall back to addr)"),
        "wdata": Port(32, "in",  "Write data"),
        "wen":   Port(1,  "in",  "Write enable"),
        "rdata": Port(32, "out", "Read data"),
        "mem_read": Port(1, "in", "1 = this cycle is a genuine load (optional)"),
        "stall": Port(1, "out", "1 while a backend miss is being serviced"),
        "ready": Port(1, "out", "1 on the cycle the access completes"),
        # Interrupt interface (wired by attach_devices when supported).
        "irq_ack": Port(1, "in", "fetch proposed taking the interrupt"),
        "irq_block_b": Port(1, "in", "branch redirect wins this cycle"),
        "irq_block_s": Port(1, "in", "front-end stall: not ready to take"),
        "irq_pc":  Port(32, "in", "PC the handler will return to"),
        "irq_req": Port(1, "out", "an enabled interrupt is pending"),
        "irq_vector": Port(32, "out", "handler address for the selected source"),
        "ret_req": Port(1, "out", "1 on the cycle a store returns from the handler"),
        "saved_pc": Port(32, "out", "read-only SAVED_PC mirror"),
    }

    def __init__(self, backend=None, bank: DeviceBank | None = None, **kw):
        super().__init__(**kw)
        if backend is None:
            from sim.components.memory.dmem import DataMemory
            backend = DataMemory()
        self._backend = backend
        self.bank = bank or DeviceBank()
        self._mmio_read = False

    # ── delegated backend attributes ─────────────────────────────────
    @property
    def _mem(self):
        return self._backend._mem

    @property
    def _size(self):
        return self._backend._size

    @property
    def timing_enabled(self):
        return bool(getattr(self._backend, "timing_enabled", False))

    @timing_enabled.setter
    def timing_enabled(self, value):
        if hasattr(self._backend, "timing_enabled"):
            self._backend.timing_enabled = bool(value)

    @property
    def use_mem_read_port(self):
        return bool(getattr(self._backend, "use_mem_read_port", False))

    @use_mem_read_port.setter
    def use_mem_read_port(self, value):
        if hasattr(self._backend, "use_mem_read_port"):
            self._backend.use_mem_read_port = bool(value)

    @property
    def cache(self):
        return getattr(self._backend, "cache", None)

    # ── helpers ──────────────────────────────────────────────────────
    def effective_addr(self) -> int:
        return int(self["waddr"] if self["waddr_valid"] else self["addr"])

    def _drive_backend(self, read_mmio: bool, write_mmio: bool):
        b = self._backend
        b["addr"] = 0 if read_mmio else self["addr"]
        b["wdata"] = self["wdata"]
        b["waddr"] = self["waddr"]
        b["waddr_valid"] = self["waddr_valid"]
        b["wen"] = 0 if write_mmio else self["wen"]
        if "mem_read" in b.ports_spec:
            b["mem_read"] = 0 if read_mmio else self["mem_read"]

    def _backend_stall(self) -> tuple[int, int]:
        if self.timing_enabled and self._backend["stall"]:
            return 1, 0
        return 0, 1

    # ── combinational ────────────────────────────────────────────────
    def evaluate(self):
        self._mmio_read = self.bank.contains(self["addr"])
        # A store may commit in the same cycle as an unrelated in-flight load
        # (OoO drives `addr` from the executing instruction, not the store).
        # Mask the backend write on the *write* address separately, or the
        # store aliases RAM at (mmio_addr >> 2) % size.
        eff = self.effective_addr()
        write_mmio = bool(self["wen"] and self.bank.contains(eff))
        self._drive_backend(self._mmio_read, write_mmio)
        self._backend.evaluate()
        if self._mmio_read:
            self["rdata"] = self.bank.read(self["addr"])
        else:
            self["rdata"] = self._backend["rdata"]
        if self.timing_enabled:
            # A miss already in flight freezes the machine even across an
            # MMIO access; the cache exposes that through `stall`.
            self["stall"], self["ready"] = self._backend_stall()
        else:
            self["stall"], self["ready"] = 0, 1

        # Interrupt request/vector are combinational from device state.
        self.bank._update_pending()
        req = self.bank.irq_request()
        self["irq_req"] = 1 if req else 0
        self["irq_vector"] = self.bank.irq_vector() if req else 0
        self["saved_pc"] = self.bank.irq.saved_pc
        self["ret_req"] = 1 if (write_mmio
                                 and (eff - 0x0010_0000) == 0x14) else 0

    # ── clocked ──────────────────────────────────────────────────────
    def rising_edge(self):
        # Clear the previous cycle's dirty deltas first, so the snapshot taken
        # after this edge reports exactly the stores committed during it.
        self.bank.begin_cycle()
        eff = self.effective_addr()
        write_mmio = bool(self["wen"] and self.bank.contains(eff))
        if write_mmio:
            self.bank.write(eff, self["wdata"])
        # The commit gates (gate_mem_wen) come AFTER dmem in the eval order,
        # so the port copy taken during evaluate() can be one settle behind.
        # A plain backend reads its own ports at this edge and would otherwise
        # commit a stale `wen`/`wdata` — silently dropping RAM stores on the
        # configurable model. Hand it the final values now.
        self._drive_backend(self.bank.contains(self["addr"]), write_mmio)
        # The fetch unit decides at the clock edge (branch/stall precedence),
        # so ask it directly rather than trusting its phase-1 combinational
        # output. `pc4_out` still holds the abandoned sequential PC because
        # fetch.rising_edge updates the internal PC only. Likewise recompute
        # the RET decode from the settled inputs, not the stale port.
        fetch = getattr(self, "_fetch", None)
        take = bool(fetch["irq_taken"]) if fetch is not None else bool(self["irq_ack"])
        ret_req = write_mmio and (eff - 0x0010_0000) == 0x14
        if take and not ret_req:
            pc = int(fetch["pc4_out"]) if fetch is not None else int(self["irq_pc"])
            self.bank.take_irq(pc)
        # The RAM backend still needs its clock (and the cache its statistics);
        # its ports were driven with the MMIO lane masked out above.
        self._backend.rising_edge()
        self.bank.step()

    # ── snapshot ─────────────────────────────────────────────────────
    def _merge(self, state: dict) -> dict:
        state = dict(state)
        state.update({
            "addr": f"0x{int(self['addr']):08x}",
            "rdata": self["rdata"],
            "wdata": self["wdata"],
            "wen": self["wen"],
            "write_addr": self.effective_addr(),
            "mmio": bool(self._mmio_read or (self["wen"] and self.bank.contains(self.effective_addr()))),
            "devices": self.bank.snapshot(),
            "device_sig": self.bank.signature(),
        })
        return state

    def get_state(self):
        return self._merge(self._backend.get_state())


class MultiPortDeviceBus(ComponentBase):
    """N-lane data memory fronted by the device bank (superscalar).

    Reads are combinational and side-effect free. Writes apply in lane order;
    two lanes writing the same MMIO word in one cycle is flagged in
    ``devices_conflicts`` (device programs are expected to keep MMIO stores on
    lane 0, which the parity suite pins).
    """
    name = "multiport_device_bus"
    ui_label = "Data Memory + Devices (multi-port)"
    ui_category = "memory"

    def __init__(self, num_lanes: int = 2, backend=None,
                 bank: DeviceBank | None = None, **kw):
        self.num_lanes = num_lanes
        self.ports_spec = {}
        for i in range(num_lanes):
            self.ports_spec[f"addr_{i}"] = Port(32, "in", f"Lane {i} byte address")
            self.ports_spec[f"wdata_{i}"] = Port(32, "in", f"Lane {i} write data")
            self.ports_spec[f"mem_read_{i}"] = Port(1, "in", f"Lane {i} is a load")
            self.ports_spec[f"mem_write_{i}"] = Port(1, "in", f"Lane {i} is a store")
            self.ports_spec[f"rdata_{i}"] = Port(32, "out", f"Lane {i} read data")
        self.ports_spec["stall"] = Port(1, "out", "1 while a backend miss is serviced")
        self.ports_spec["ready"] = Port(1, "out", "1 on the cycle the group completes")
        super().__init__(**kw)
        if backend is None:
            from sim.components.memory.dmem import MultiPortDataMemory
            backend = MultiPortDataMemory(num_lanes=num_lanes)
        self._backend = backend
        self.bank = bank or DeviceBank()
        self._mmio_read = [False] * num_lanes
        self._conflicts = 0

    # ── delegated backend attributes ─────────────────────────────────
    @property
    def _mem(self):
        return self._backend._mem

    @property
    def _size(self):
        return self._backend._size

    @property
    def timing_enabled(self):
        return bool(getattr(self._backend, "timing_enabled", False))

    @property
    def use_mem_read_port(self):
        return bool(getattr(self._backend, "use_mem_read_port", False))

    @property
    def cache(self):
        return getattr(self._backend, "cache", None)

    # ── combinational ────────────────────────────────────────────────
    def evaluate(self):
        b = self._backend
        self._mmio_read = [self.bank.contains(self[f"addr_{i}"])
                           for i in range(self.num_lanes)]
        for i in range(self.num_lanes):
            mmio = self._mmio_read[i]
            b[f"addr_{i}"] = 0 if mmio else self[f"addr_{i}"]
            b[f"wdata_{i}"] = self[f"wdata_{i}"]
            b[f"mem_read_{i}"] = 0 if mmio else self[f"mem_read_{i}"]
            b[f"mem_write_{i}"] = 0 if mmio else self[f"mem_write_{i}"]
        b.evaluate()
        for i in range(self.num_lanes):
            if self._mmio_read[i]:
                val = self.bank.read(self[f"addr_{i}"])
                # Same-group store->load forwarding for a device register:
                # the memory backend does this for RAM, so mmio must match or
                # a load of a word stored by an older lane sees stale data.
                for j in range(i):
                    if (self[f"mem_write_{j}"]
                            and int(self[f"addr_{j}"]) == int(self[f"addr_{i}"])):
                        val = self[f"wdata_{j}"]
                self[f"rdata_{i}"] = val
            else:
                self[f"rdata_{i}"] = b[f"rdata_{i}"]
        self["stall"] = b["stall"] if self.timing_enabled else 0
        self["ready"] = b["ready"] if self.timing_enabled else 1

    # ── clocked ──────────────────────────────────────────────────────
    def rising_edge(self):
        self.bank.begin_cycle()
        b = self._backend
        seen = None
        for i in range(self.num_lanes):
            addr = int(self[f"addr_{i}"])
            mmio = self.bank.contains(addr)
            write_mmio = bool(self[f"mem_write_{i}"]) and mmio
            if write_mmio:
                if seen is not None:
                    self._conflicts += 1
                seen = addr
                self.bank.write(addr, self[f"wdata_{i}"])
            # See DeviceBus.rising_edge: lane ports can settle after this bus
            # in phase 1, so re-drive the backend with the final values.
            b[f"addr_{i}"] = 0 if mmio else addr
            b[f"wdata_{i}"] = self[f"wdata_{i}"]
            b[f"mem_read_{i}"] = 0 if mmio else self[f"mem_read_{i}"]
            b[f"mem_write_{i}"] = 0 if write_mmio else self[f"mem_write_{i}"]
        b.rising_edge()
        self.bank.step()

    # ── snapshot ─────────────────────────────────────────────────────
    def get_state(self):
        state = dict(self._backend.get_state())
        active = next((i for i in range(self.num_lanes)
                       if self[f"mem_read_{i}"] or self[f"mem_write_{i}"]
                       or self._mmio_read[i]), -1)
        state.update({
            "addr": f"0x{(self[f'addr_{active}'] if active >= 0 else 0):08x}",
            "rdata": self[f"rdata_{active}"] if active >= 0 else 0,
            "wdata": self[f"wdata_{active}"] if active >= 0 else 0,
            "wen": 1 if any(self[f"mem_write_{i}"] for i in range(self.num_lanes)) else 0,
            "write_addr": next((int(self[f"addr_{i}"]) for i in range(self.num_lanes - 1, -1, -1)
                                if self[f"mem_write_{i}"]), 0),
            "active_lanes": [i for i in range(self.num_lanes)
                             if self[f"mem_read_{i}"] or self[f"mem_write_{i}"]],
            "devices": self.bank.snapshot(),
            "device_sig": self.bank.signature(),
            "devices_conflicts": self._conflicts,
        })
        return state
