"""ARM AArch64 5-stage pipeline preset.

Uses FlagsRegister for ARM condition-code branches (B.cond reads latched
flags from a prior SUBS/CMP, not the current ALU output).
"""
from sim.component.wire import CPUBuilder
from sim.components.fetch.simple import SimpleFetch
from sim.components.memory.imem import InstructionMemory
from sim.components.memory.dmem import DataMemory
from sim.components.regfile.standard import StandardRegisterFile
from sim.components.alu.standard import StandardALU
from sim.components.alu.input_mux import AluInputMux
from sim.components.alu.flags_register import FlagsRegister
from sim.components.ooo.branch_flag_mux import BranchFlagMux
from sim.components.branch.unit import BranchResolutionUnit
from sim.components.branch.predictors.no_predict import NoPrediction
from sim.components.writeback.standard import WritebackUnit
from sim.components.pipeline.registers import IF_ID, ID_EX, EX_MEM, MEM_WB
from sim.components.pipeline.hazard_detector import HazardDetector
from sim.components.pipeline.forwarding_unit import ForwardingUnit
from sim.isa.arm.decoder_component import ARMDecoder


def build(program: list[int], branch_predictor=None, dmem=None, alu=None):
    if branch_predictor is None:
        branch_predictor = NoPrediction()
    if dmem is None:
        dmem = DataMemory()
    if alu is None:
        alu = StandardALU()

    b = CPUBuilder()

    b.add("fetch",       SimpleFetch(pc_reset=0))
    b.add("imem",        InstructionMemory(program))
    b.add("if_id",       IF_ID(nop_encoding=0xD503201F))  # ARM NOP
    b.add("decode",      ARMDecoder())
    b.add("regfile",     StandardRegisterFile(num_regs=32, zero_reg=True, zero_reg_index=31, write_through=True))
    b.add("hazard_det",  HazardDetector(zero_reg_index=31))   # XZR, not 0
    b.add("id_ex",       ID_EX())
    b.add("forwarding",  ForwardingUnit(zero_reg_index=31))  # ARM zero reg is XZR (31), not 0
    b.add("alu_mux",     AluInputMux())
    b.add("alu",         alu)
    b.add("flags_reg",   FlagsRegister())
    b.add("flag_mux",    BranchFlagMux())
    b.add("ex_mem",      EX_MEM())
    b.add("branch",      BranchResolutionUnit(compare_mode="sub"))
    b.add("dmem",        dmem)
    b.add("mem_wb",      MEM_WB())
    b.add("wb",          WritebackUnit())
    b.add("bpred",       branch_predictor)

    b.set_eval_order([
        "if_id", "id_ex", "ex_mem", "mem_wb", "wb",
        "fetch", "imem",
        "decode", "regfile", "hazard_det",
        "forwarding", "alu_mux", "alu", "flags_reg", "flag_mux",
        "branch", "dmem", "bpred",
    ])

    # Wiring is identical to RISC-V pipeline — only the decoder differs
    b.wire("fetch.pc_out",          "imem.addr")
    b.wire("fetch.pc_out",          "if_id.pc_in")
    b.wire("fetch.pc4_out",         "if_id.pc4_in")
    b.wire("imem.data",             "if_id.instr_in")
    b.wire("hazard_det.stall",      "if_id.stall")
    b.wire("if_id.instr_out",       "decode.instr_in")
    b.wire("decode.rs1",            "regfile.rs1_addr")
    b.wire("decode.rs2",            "regfile.rs2_addr")
    b.wire("id_ex.mem_read_out",    "hazard_det.id_ex_mem_read")
    b.wire("id_ex.rd_out",          "hazard_det.id_ex_rd")
    b.wire("decode.rs1",            "hazard_det.if_id_rs1")
    b.wire("decode.rs2",            "hazard_det.if_id_rs2")
    b.wire("if_id.pc_out",          "id_ex.pc_in")
    b.wire("if_id.pc4_out",         "id_ex.pc4_in")
    b.wire("regfile.rs1_data",      "id_ex.rs1_data_in")
    b.wire("regfile.rs2_data",      "id_ex.rs2_data_in")
    b.wire("decode.imm",            "id_ex.imm_in")
    b.wire("decode.rs1",            "id_ex.rs1_addr_in")
    b.wire("decode.rs2",            "id_ex.rs2_addr_in")
    b.wire("decode.rd",             "id_ex.rd_in")
    b.wire("decode.alu_op",         "id_ex.alu_op_in")
    b.wire("decode.alu_src",        "id_ex.alu_src_in")
    b.wire("decode.use_pc",         "id_ex.use_pc_in")
    b.wire("decode.mem_read",       "id_ex.mem_read_in")
    b.wire("decode.mem_write",      "id_ex.mem_write_in")
    b.wire("decode.reg_write",      "id_ex.reg_write_in")
    b.wire("decode.branch",         "id_ex.branch_in")
    b.wire("decode.branch_compare",  "id_ex.branch_compare_in")
    b.wire("decode.branch_cond",     "id_ex.branch_cond_in")
    b.wire("decode.jal",            "id_ex.jal_in")
    b.wire("decode.jalr",           "id_ex.jalr_in")
    b.wire("decode.wb_sel",         "id_ex.wb_sel_in")
    b.wire("decode.sets_flags",     "id_ex.write_flags_in")
    b.wire("hazard_det.stall",      "id_ex.stall")
    b.wire("id_ex.rs1_addr_out",    "forwarding.id_ex_rs1")
    b.wire("id_ex.rs2_addr_out",    "forwarding.id_ex_rs2")
    b.wire("ex_mem.rd_out",         "forwarding.ex_mem_rd")
    b.wire("ex_mem.reg_write_out",  "forwarding.ex_mem_reg_write")
    b.wire("ex_mem.alu_result_out", "forwarding.ex_mem_alu_result")
    b.wire("mem_wb.rd_out",         "forwarding.mem_wb_rd")
    b.wire("mem_wb.reg_write_out",  "forwarding.mem_wb_reg_write")
    b.wire("wb.data_out",           "forwarding.mem_wb_data")
    b.wire("id_ex.rs1_data_out",    "forwarding.rs1_data_in")
    b.wire("id_ex.rs2_data_out",    "forwarding.rs2_data_in")
    b.wire("forwarding.rs1_data_out","alu_mux.rs1_data")
    b.wire("forwarding.rs2_data_out","alu_mux.rs2_data")
    b.wire("id_ex.pc_out",          "alu_mux.pc")
    b.wire("id_ex.imm_out",         "alu_mux.imm")
    b.wire("id_ex.use_pc_out",      "alu_mux.use_pc")
    b.wire("id_ex.alu_src_out",     "alu_mux.alu_src")
    b.wire("alu_mux.alu_a",         "alu.a")
    b.wire("alu_mux.alu_b",         "alu.b")
    b.wire("id_ex.alu_op_out",      "alu.op")

    # Flags register (ARM condition codes for B.cond)
    b.wire("alu.zero",              "flags_reg.alu_zero_in")
    b.wire("alu.result",            "flags_reg.alu_result_in")
    b.wire("alu.overflow",          "flags_reg.alu_overflow_in")
    b.wire("id_ex.write_flags_out", "flags_reg.write_flags")

    b.wire("alu.result",            "ex_mem.alu_result_in")
    b.wire("alu.zero",              "ex_mem.alu_zero_in")
    b.wire("forwarding.rs2_data_out","ex_mem.rs2_data_in")
    b.wire("id_ex.rd_out",          "ex_mem.rd_in")
    b.wire("id_ex.pc_out",          "ex_mem.pc_in")
    b.wire("id_ex.pc4_out",         "ex_mem.pc4_in")
    b.wire("id_ex.imm_out",         "ex_mem.imm_in")
    b.wire("forwarding.rs1_data_out","ex_mem.rs1_data_in")
    b.wire("id_ex.mem_read_out",    "ex_mem.mem_read_in")
    b.wire("id_ex.mem_write_out",   "ex_mem.mem_write_in")
    b.wire("id_ex.reg_write_out",   "ex_mem.reg_write_in")
    b.wire("id_ex.branch_out",      "ex_mem.branch_in")
    b.wire("id_ex.branch_cond_out", "ex_mem.branch_cond_in")
    b.wire("id_ex.jal_out",         "ex_mem.jal_in")
    b.wire("id_ex.jalr_out",        "ex_mem.jalr_in")
    b.wire("id_ex.wb_sel_out",      "ex_mem.wb_sel_in")
    b.wire("ex_mem.pc_out",         "branch.pc")
    b.wire("ex_mem.pc4_out",        "branch.pc4")
    b.wire("ex_mem.imm_out",        "branch.imm")
    b.wire("ex_mem.rs1_data_out",   "branch.rs1_data")
    b.wire("ex_mem.branch_out",     "branch.branch")
    b.wire("ex_mem.branch_cond_out","branch.branch_cond")
    b.wire("ex_mem.jal_out",        "branch.jal")
    b.wire("ex_mem.jalr_out",       "branch.jalr")
    # Select the comparison in EX, then pipeline it with the branch so younger
    # flag writers cannot change a pending B.cond or clobber CBZ/CBNZ state.
    b.wire("id_ex.branch_compare_out", "flag_mux.select")
    b.wire("alu.zero",                 "flag_mux.a_zero")
    b.wire("alu.result",               "flag_mux.a_result")
    b.wire("alu.overflow",             "flag_mux.a_overflow")
    b.wire("flags_reg.zero_out",       "flag_mux.b_zero")
    b.wire("flags_reg.result_out",     "flag_mux.b_result")
    b.wire("flags_reg.overflow_out",   "flag_mux.b_overflow")
    b.wire("flag_mux.zero_out",        "ex_mem.flags_zero_in")
    b.wire("flag_mux.result_out",      "ex_mem.flags_result_in")
    b.wire("flag_mux.overflow_out",    "ex_mem.flags_overflow_in")
    b.wire("ex_mem.flags_zero_out",  "branch.alu_zero")
    b.wire("ex_mem.flags_result_out","branch.alu_result")
    b.wire("ex_mem.flags_overflow_out", "branch.alu_overflow")
    b.wire("branch.next_pc",        "fetch.next_pc")
    b.wire("branch.mispredict",     "fetch.branch_taken")
    b.wire("hazard_det.stall",      "fetch.stall")
    b.wire("branch.mispredict",     "if_id.flush")
    b.wire("branch.mispredict",     "id_ex.flush")
    b.wire("branch.mispredict",     "ex_mem.flush")
    b.wire("ex_mem.alu_result_out", "dmem.addr")
    # A cache-modelling dmem (CachedDataMemory) exposes an optional read-enable
    # so it can tell a genuine load from an ALU result on the shared address
    # bus. Plain DataMemory has no such port, so wire it only when present.
    if "mem_read" in dmem.ports_spec:
        b.wire("ex_mem.mem_read_out", "dmem.mem_read")
        # The preset KNOWS it wired the port, so switch the cache off its
        # address-change heuristic and onto exact load accounting.
        dmem.use_mem_read_port = True
    b.wire("ex_mem.rs2_data_out",   "dmem.wdata")
    b.wire("ex_mem.mem_write_out",  "dmem.wen")
    b.wire("ex_mem.alu_result_out", "mem_wb.alu_result_in")
    b.wire("dmem.rdata",            "mem_wb.mem_data_in")
    b.wire("ex_mem.rd_out",         "mem_wb.rd_in")
    b.wire("ex_mem.pc_out",          "mem_wb.pc_in")
    b.wire("ex_mem.pc4_out",        "mem_wb.pc4_in")
    b.wire("ex_mem.reg_write_out",  "mem_wb.reg_write_in")
    b.wire("ex_mem.wb_sel_out",     "mem_wb.wb_sel_in")

    # ── Valid chain (propagate valid bit through pipeline) ────────
    b.wire("if_id.valid",           "id_ex.valid_in")
    b.wire("id_ex.valid",           "ex_mem.valid_in")
    b.wire("ex_mem.valid",          "mem_wb.valid_in")

    b.wire("mem_wb.alu_result_out", "wb.alu_in")
    b.wire("mem_wb.mem_data_out",   "wb.mem_in")
    b.wire("mem_wb.pc4_out",        "wb.pc4_in")
    b.wire("mem_wb.wb_sel_out",     "wb.sel")
    b.wire("mem_wb.rd_out",         "regfile.rd_addr")
    b.wire("wb.data_out",           "regfile.rd_data")
    b.wire("mem_wb.reg_write_out",  "regfile.wen")
    # ── Branch predictor (conditional on prediction stage) ──────────
    if branch_predictor.prediction_stage == "if":
        # IF-stage: BTB reads fetch PC, no decoder signals, no predict_flush
        b.wire("fetch.pc_out",          "bpred.pc")
        b.wire("bpred.prediction",      "fetch.predict_taken")
        b.wire("bpred.predict_target",  "fetch.predict_target")
        b.wire("bpred.prediction",              "if_id.predicted_taken_in")
        b.wire("if_id.predicted_taken_out",     "id_ex.predicted_taken_in")
        b.wire("id_ex.predicted_taken_out",     "ex_mem.predicted_taken_in")
        b.wire("ex_mem.predicted_taken_out",    "branch.predicted_taken")
        b.wire("branch.is_control",     "bpred.update_en")
        b.wire("ex_mem.pc_out",         "bpred.update_pc")
        b.wire("branch.branch_taken",   "bpred.actual")
        b.wire("branch.next_pc",        "bpred.update_target")
    else:
        # ID-stage: reads decoder output, uses predict_flush (1-cycle penalty)
        b.wire("if_id.pc_out",          "bpred.pc")
        b.wire("decode.branch",         "bpred.is_branch")
        b.wire("decode.jal",            "bpred.is_jal")
        b.wire("decode.imm",            "bpred.imm")
        b.wire("bpred.prediction",      "fetch.predict_taken")
        b.wire("bpred.predict_target",  "fetch.predict_target")
        b.wire("bpred.prediction",      "if_id.predict_flush")
        b.wire("bpred.prediction",              "id_ex.predicted_taken_in")
        b.wire("id_ex.predicted_taken_out",     "ex_mem.predicted_taken_in")
        b.wire("ex_mem.predicted_taken_out",    "branch.predicted_taken")
        b.wire("ex_mem.branch_out",     "bpred.update_en")
        b.wire("ex_mem.pc_out",         "bpred.update_pc")
        b.wire("branch.branch_taken",   "bpred.actual")
        b.wire("branch.next_pc",        "bpred.update_target")

    return b.build()
