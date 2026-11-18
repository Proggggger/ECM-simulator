; === Multiply / Divide (RV32EM: 16 registers + M extension) ===
; Exercise MUL, MULH, MULHSU, MULHU, DIV, DIVU, REM, REMU (x0-x15 only)
; Expected: x1=7, x2=-3 (0xFFFFFFFD), x3=-21 (0xFFFFFFEB), x4=6, x5=6, x6=-1 (0xFFFFFFFF), x7=-2 (0xFFFFFFFE), x8=1, x9=0, x10=7, x11=100, x12=0, x13=-1 (0xFFFFFFFF), x14=100, x15=7
; Models: single_cycle, multicycle, pipeline, ooo, superscalar
; Best viewed with: Any

; --- Signed / unsigned multiply ---
ADDI x1, x0, 7          ; x1 = 7
ADDI x2, x0, -3         ; x2 = 0xFFFFFFFD
MUL  x3, x1, x2         ; low 32 of 7 * -3 = -21
MULHSU x4, x1, x2       ; high 32 of (signed 7 * unsigned 0xFFFFFFFD) = 6
MULHU x5, x1, x2        ; high 32 of unsigned product = 6
MULH x6, x1, x2         ; high 32 of signed product (-21) = -1

; --- Signed / unsigned divide and remainder ---
DIV  x7, x1, x2         ; x7 = -2
REM  x8, x1, x2         ; x8 = 1 (dividend sign)
DIVU x9, x1, x2         ; x9 = 0
REMU x10, x1, x2        ; x10 = 7

; --- Division by zero (RISC-V defined results) ---
ADDI x11, x0, 100       ; x11 = 100
ADDI x12, x0, 0         ; x12 = 0
DIV  x13, x11, x12      ; x13 = -1
REM  x14, x11, x12      ; x14 = 100 (dividend returned)
ADDI x15, x0, 7
