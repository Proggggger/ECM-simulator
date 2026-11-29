from sim.component.base import to_signed32
from sim.core.signals import AluOp, ALU_OP_NAMES
from .base import ALUBase


M32 = 0xFFFF_FFFF
INT_MIN = -0x8000_0000


def _trunc_div(a: int, b: int) -> int:
    """Signed division truncating toward zero (C semantics)."""
    q = abs(a) // abs(b)
    return -q if (a < 0) != (b < 0) else q


class StandardALU(ALUBase):
    """32-bit ALU: integer ops plus the RISC-V M extension."""

    name = "standard_alu"
    ui_label = "Standard ALU"

    def evaluate(self):
        a = self["a"]
        b = self["b"]
        op = self["op"]
        shamt = b & 0x1F

        if op == AluOp.ADD:
            r = a + b
        elif op == AluOp.SUB:
            r = a - b
        elif op == AluOp.AND:
            r = a & b
        elif op == AluOp.OR:
            r = a | b
        elif op == AluOp.XOR:
            r = a ^ b
        elif op == AluOp.SLT:
            r = 1 if to_signed32(a) < to_signed32(b) else 0
        elif op == AluOp.SLTU:
            r = 1 if a < b else 0
        elif op == AluOp.SLL:
            r = a << shamt
        elif op == AluOp.SRL:
            r = a >> shamt
        elif op == AluOp.SRA:
            r = (to_signed32(a) >> shamt) & M32
        elif op == AluOp.PASS:
            r = b
        elif op == AluOp.MUL:
            r = (a * b) & M32
        elif op == AluOp.MULH:
            r = (to_signed32(a) * to_signed32(b)) >> 32
        elif op == AluOp.MULHSU:
            r = (to_signed32(a) * b) >> 32
        elif op == AluOp.MULHU:
            r = (a * b) >> 32
        elif op == AluOp.DIV:
            if b == 0:
                r = M32                      # -1
            else:
                sa, sb = to_signed32(a), to_signed32(b)
                r = sa if (sa == INT_MIN and sb == -1) else _trunc_div(sa, sb)
        elif op == AluOp.DIVU:
            r = M32 if b == 0 else a // b
        elif op == AluOp.REM:
            if b == 0:
                r = a
            else:
                sa, sb = to_signed32(a), to_signed32(b)
                if sa == INT_MIN and sb == -1:
                    r = 0
                else:
                    q = _trunc_div(sa, sb)
                    r = sa - q * sb
        elif op == AluOp.REMU:
            r = a if b == 0 else a % b
        else:
            r = 0

        result = r & M32
        overflow = 0
        sign_a = (a >> 31) & 1
        sign_b = (b >> 31) & 1
        sign_r = (result >> 31) & 1
        if op == AluOp.ADD:
            overflow = 1 if sign_a == sign_b and sign_r != sign_a else 0
        elif op == AluOp.SUB:
            overflow = 1 if sign_a != sign_b and sign_r != sign_a else 0

        self["result"] = result
        self["zero"] = 1 if result == 0 else 0
        self["overflow"] = overflow

    def get_state(self):
        return {
            "a": self["a"],
            "b": self["b"],
            "op": ALU_OP_NAMES.get(self["op"], str(self["op"])),
            "result": self["result"],
            "zero": self["zero"],
            "overflow": self["overflow"],
        }
