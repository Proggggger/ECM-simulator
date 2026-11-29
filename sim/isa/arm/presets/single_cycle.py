"""
ARM AArch64 single-cycle preset.

Same shared components as RISC-V, swapping in the ARM decoder
and configuring the register file for 32 regs with zero register at index 31.

ARM uses a FlagsRegister (like x86) so that B.cond can read flags
set by a prior SUBS/CMP instruction rather than the current ALU output.
"""
from sim.component.wire import CPUBuilder
from sim.components.fetch.simple import SimpleFetch
from sim.components.memory.imem import InstructionMemory
from sim.components.memory.dmem import DataMemory
from sim.components.regfile.standard import StandardRegisterFile
from sim.components.alu.standard import StandardALU
from sim.components.alu.input_mux import AluInputMux
from sim.components.alu.flags_register import FlagsRegister
from sim.components.branch.unit import BranchResolutionUnit
from sim.components.ooo.branch_flag_mux import BranchFlagMux
from sim.components.branch.predictors.no_predict import NoPrediction
from sim.components.writeback.standard import WritebackUnit
from sim.components.multicycle.budget_controller import CycleBudgetController
from sim.components.multicycle.gate import GatedSignal
from sim.isa.arm.decoder_component import ARMDecoder


def build(
    program: list[int],
    branch_predictor=None,
    dmem=None,
    alu=None,
    cycle_costs=None,
):
    if branch_predictor is None:
        branch_predictor = NoPrediction()
    if dmem is None:
        dmem = DataMemory()
    if alu is None:
        alu = StandardALU()

    configurable = cycle_costs is not None
    b = CPUBuilder()

    # ── Add components ────────────────────────────────────────────
    b.add("fetch",     SimpleFetch(pc_reset=0))
    b.add("imem",      InstructionMemory(program))
    b.add("decode",    ARMDecoder())
    b.add("regfile",   StandardRegisterFile(num_regs=32, zero_reg=True, zero_reg_index=31))
    b.add("alu_mux",   AluInputMux())
    b.add("alu",       alu)
    b.add("flags_reg", FlagsRegister())
    b.add("flag_mux",  BranchFlagMux())
    b.add("branch",    BranchResolutionUnit(compare_mode="sub"))
    b.add("bpred",     branch_predictor)
    b.add("dmem",      dmem)
    b.add("wb",        WritebackUnit())
    if configurable:
        b.add("cyc_ctrl",     CycleBudgetController(costs=cycle_costs))
        b.add("gate_reg_wen", GatedSignal(ui_label="Gate RegW"))
        b.add("gate_mem_wen", GatedSignal(ui_label="Gate MemW"))
        b.add("gate_branch",  GatedSignal(ui_label="Gate Branch"))

    # ── Evaluation order ──────────────────────────────────────────
    order = ["fetch", "imem", "decode"]
    if configurable:
        order.append("cyc_ctrl")
    order += ["regfile", "alu_mux", "alu", "flags_reg", "flag_mux", "dmem", "wb", "branch"]
    if configurable:
        order += ["gate_reg_wen", "gate_mem_wen", "gate_branch"]
    order.append("bpred")
    b.set_eval_order(order)

    # ── Fetch → Instruction Memory ────────────────────────────────
    b.wire("fetch.pc_out",      "imem.addr")

    # ── Instruction Memory → Decoder ──────────────────────────────
    b.wire("imem.data",         "decode.instr_in")

    # ── Decoder → Register File ───────────────────────────────────
    b.wire("decode.rs1",        "regfile.rs1_addr")
    b.wire("decode.rs2",        "regfile.rs2_addr")

    # ── ALU Input Mux ─────────────────────────────────────────────
    b.wire("regfile.rs1_data",  "alu_mux.rs1_data")
    b.wire("regfile.rs2_data",  "alu_mux.rs2_data")
    b.wire("fetch.pc_out",      "alu_mux.pc")
    b.wire("decode.imm",        "alu_mux.imm")
    b.wire("decode.use_pc",     "alu_mux.use_pc")
    b.wire("decode.alu_src",    "alu_mux.alu_src")

    # ── ALU ───────────────────────────────────────────────────────
    b.wire("alu_mux.alu_a",     "alu.a")
    b.wire("alu_mux.alu_b",     "alu.b")
    b.wire("decode.alu_op",     "alu.op")

    # ── Flags Register (ARM condition codes) ──────────────────────
    # SUBS/CMP sets flags; B.cond reads latched flags
    b.wire("alu.zero",          "flags_reg.alu_zero_in")
    b.wire("alu.result",        "flags_reg.alu_result_in")
    b.wire("alu.overflow",      "flags_reg.alu_overflow_in")
    b.wire("decode.sets_flags", "flags_reg.write_flags")

    # ── Data Memory ───────────────────────────────────────────────
    b.wire("alu.result",        "dmem.addr")
    # A cache-modelling dmem (CachedDataMemory) exposes an optional read-enable
    # so it can tell a genuine load from an ALU result on the shared address
    # bus. Plain DataMemory has no such port, so wire it only when present.
    if "mem_read" in dmem.ports_spec:
        b.wire("decode.mem_read", "dmem.mem_read")
        # The preset KNOWS it wired the port, so switch the cache off its
        # address-change heuristic and onto exact load accounting.
        dmem.use_mem_read_port = True
    b.wire("regfile.rs2_data",  "dmem.wdata")

    # ── Writeback Mux ─────────────────────────────────────────────
    b.wire("alu.result",        "wb.alu_in")
    b.wire("dmem.rdata",        "wb.mem_in")
    b.wire("fetch.pc4_out",     "wb.pc4_in")
    b.wire("decode.wb_sel",     "wb.sel")

    # ── Writeback → Register File ─────────────────────────────────
    b.wire("decode.rd",         "regfile.rd_addr")
    b.wire("wb.data_out",       "regfile.rd_data")

    # ── Branch Resolution (reads from flags register, not ALU) ────
    b.wire("fetch.pc_out",          "branch.pc")
    b.wire("fetch.pc4_out",         "branch.pc4")
    b.wire("decode.imm",            "branch.imm")
    b.wire("regfile.rs1_data",      "branch.rs1_data")
    b.wire("decode.branch",         "branch.branch")
    b.wire("decode.branch_cond",    "branch.branch_cond")
    b.wire("decode.jal",            "branch.jal")
    b.wire("decode.jalr",           "branch.jalr")
    b.wire("decode.branch_compare",  "flag_mux.select")
    b.wire("alu.zero",               "flag_mux.a_zero")
    b.wire("alu.result",             "flag_mux.a_result")
    b.wire("alu.overflow",           "flag_mux.a_overflow")
    b.wire("flags_reg.zero_out",     "flag_mux.b_zero")
    b.wire("flags_reg.result_out",   "flag_mux.b_result")
    b.wire("flags_reg.overflow_out", "flag_mux.b_overflow")
    b.wire("flag_mux.zero_out",      "branch.alu_zero")
    b.wire("flag_mux.result_out",    "branch.alu_result")
    b.wire("flag_mux.overflow_out",  "branch.alu_overflow")
    b.wire("branch.next_pc",        "fetch.next_pc")

    if not configurable:
        b.wire("decode.mem_write",     "dmem.wen")
        b.wire("decode.reg_write",     "regfile.wen")
        b.wire("branch.branch_taken",  "fetch.branch_taken")
    else:
        # Hold each instruction for its per-class budget; commit only on the
        # final cycle. (The flags register writes the same stable value each
        # held cycle, so it needs no gating.)
        b.wire("decode.mem_read",   "cyc_ctrl.mem_read")
        b.wire("decode.mem_write",  "cyc_ctrl.mem_write")
        b.wire("decode.branch",     "cyc_ctrl.branch")
        b.wire("decode.jal",        "cyc_ctrl.jal")
        b.wire("decode.jalr",       "cyc_ctrl.jalr")
        b.wire("cyc_ctrl.stall",    "fetch.stall")
        b.wire("decode.mem_write",  "gate_mem_wen.a")
        b.wire("cyc_ctrl.commit",   "gate_mem_wen.b")
        b.wire("gate_mem_wen.out",  "dmem.wen")
        b.wire("decode.reg_write",  "gate_reg_wen.a")
        b.wire("cyc_ctrl.commit",   "gate_reg_wen.b")
        b.wire("gate_reg_wen.out",  "regfile.wen")
        b.wire("branch.branch_taken", "gate_branch.a")
        b.wire("cyc_ctrl.commit",     "gate_branch.b")
        b.wire("gate_branch.out",     "fetch.branch_taken")

    # ── Branch Predictor ──────────────────────────────────────────
    b.wire("fetch.pc_out",         "bpred.pc")
    b.wire("decode.branch",        "bpred.is_branch")
    b.wire("decode.branch",        "bpred.update_en")
    b.wire("branch.branch_taken",  "bpred.actual")

    return b.build()
