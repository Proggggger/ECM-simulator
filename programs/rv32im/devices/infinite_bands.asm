; === Display: infinite random bands ===
; Profile: RV32IM - M extension available; this demo uses base instructions.
; Paints eight horizontal bands once - re-rolling each band's palette entry
; from an xorshift PRNG as it draws it - then keeps recolouring palette[1..8]
; forever. The framebuffer itself never changes; the animation is the palette.
; Best viewed with: Unlimited (live window); auto runs hit the 10,000-cycle cap.
; Expected: palette[1..8] rewritten ~every row (never settles); framebuffer
;           holds 8 bands of 384 words each

LUI  s1, 0x107
ADDI s1, s1, 0x100        ; 0x00107100 PALETTE base (index 1 at +4)
LUI  t2, 0x2545F
ADDI t2, t2, 0x491        ; xorshift state seed (nonzero)
ADDI s0, x0, 0x40
SLLI a5, s0, 8
OR   s0, s0, a5
SLLI a5, s0, 8
OR   s0, s0, a5           ; 0x00404040 brightness floor
LUI  t0, 0x110            ; FRAMEBUFFER 0
ADDI t1, x0, 1            ; band index 1..8
ADDI a0, x0, 8            ; eight bands
band:
SLLI a3, t1, 2
ADD  a3, s1, a3           ; &palette[band]
SLLI a4, t1, 8
OR   a4, a4, t1
SLLI a5, a4, 16
OR   a4, a5, a4           ; 0x0B0B0B0B band pixel word
ADDI a1, x0, 12           ; 12 rows per band
row:
SLLI a5, t2, 13
XOR  t2, t2, a5
SRLI a5, t2, 17
XOR  t2, t2, a5
SLLI a5, t2, 5
XOR  t2, t2, a5           ; xorshift32
SLLI a5, t2, 8
SRLI a5, a5, 8            ; keep the low 24 bits (RGB)
OR   a5, a5, s0           ; every channel >= 0x40, so no near-black bands
SW   a5, 0(a3)            ; PALETTE[band] = random colour
ADDI a2, x0, 32           ; 32 words = one 128-pixel row
word:
SW   a4, 0(t0)
ADDI t0, t0, 4
ADDI a2, a2, -1
BNE  a2, x0, word
ADDI a1, a1, -1
BNE  a1, x0, row
ADDI t1, t1, 1
ADDI a0, a0, -1
BNE  a0, x0, band
anim:
ADDI a3, s1, 4            ; palette[1]
ADDI a0, x0, 8            ; eight entries per frame
rec:
SLLI a5, t2, 13
XOR  t2, t2, a5
SRLI a5, t2, 17
XOR  t2, t2, a5
SLLI a5, t2, 5
XOR  t2, t2, a5
SLLI a5, t2, 8
SRLI a5, a5, 8
OR   a5, a5, s0
SW   a5, 0(a3)
ADDI a3, a3, 4
ADDI a0, a0, -1
BNE  a0, x0, rec
BEQ  x0, x0, anim
