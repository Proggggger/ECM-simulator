from sim.component.base import ComponentBase, Port


class SimpleFetch(ComponentBase):
    """
    Fetch unit — manages the program counter.
    Outputs current PC and PC+4.

    In single-cycle mode: next_pc is always provided by branch resolution.
    In pipeline mode: defaults to PC+4, overridden by branch_taken + next_pc.
    Supports stall (hold PC) for hazard detection.
    """
    name = "simple_fetch"
    ui_label = "Fetch Unit"
    ui_category = "fetch"
    ports_spec = {
        "next_pc":        Port(32, "in",  "Next PC from branch resolution"),
        "branch_taken":   Port(1,  "in",  "Override PC with next_pc"),
        "predict_taken":  Port(1,  "in",  "Branch predictor says taken"),
        "predict_target": Port(32, "in",  "Predicted branch target PC"),
        "stall":          Port(1,  "in",  "Hold current PC (hazard stall)"),
        # ── interrupts (unwired by default; see devices.wiring) ──
        "irq_req":        Port(1,  "in",  "an enabled interrupt is pending"),
        "irq_vector":     Port(32, "in",  "handler address for the source"),
        "irq_block":      Port(1,  "in",  "1 = do not take now (not ready)"),
        "ret_req":        Port(1,  "in",  "interrupt return: jump to ret_pc"),
        "ret_pc":         Port(32, "in",  "saved PC to return to"),
        "irq_taken":      Port(1,  "out", "1 on the cycle the interrupt is taken"),
        "pc_out":         Port(32, "out", "Current PC"),
        "pc4_out":        Port(32, "out", "PC + 4"),
    }

    def __init__(self, pc_reset: int = 0, **kw):
        super().__init__(**kw)
        self._pc = pc_reset

    def evaluate(self):
        self["pc_out"] = self._pc
        self["pc4_out"] = (self._pc + 4) & 0xFFFF_FFFF
        # The take decision is made at the clock edge, where branch_taken and
        # stall are the *current* instruction's signals; in phase 1 they are
        # one instruction stale (the branch unit evaluates after fetch).
        self["irq_taken"] = 0

    def rising_edge(self):
        # Precedence: a resolved branch redirect wins (the multi-cycle
        # controller asserts stall to hold the PC across F/D/E phases yet
        # still redirects on a taken branch). A load-use stall must outrank
        # branch *prediction*, though: when a hazard is detected the
        # dependent instruction has not read its operand, so predicting a
        # redirect this cycle would drop the held instruction.
        take_irq = (self["irq_req"] and not self["irq_block"]
                    and not self["branch_taken"] and not self["stall"]
                    and not self["ret_req"])
        self["irq_taken"] = 1 if take_irq else 0
        if self["branch_taken"]:
            self._pc = self["next_pc"]
        elif self["stall"]:
            return
        elif self["ret_req"]:
            self._pc = self["ret_pc"]
        elif take_irq:
            self._pc = self["irq_vector"]
        elif self["predict_taken"]:
            self._pc = self["predict_target"]
        else:
            self._pc = (self._pc + 4) & 0xFFFF_FFFF

    def get_state(self):
        return {
            "pc": f"0x{self['pc_out']:08x}",
            "pc4": f"0x{self['pc4_out']:08x}",
            "irq_taken": self["irq_taken"],
        }
