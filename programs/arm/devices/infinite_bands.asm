; === Display: infinite drifting bands (AArch64) ===
; Paints eight horizontal bands once, then keeps recolouring palette[1..8]
; forever. The framebuffer itself never changes; the animation is the palette.
; AArch64 in this model has no shift or multiply, so instead of the RISC-V
; demo's xorshift PRNG it walks an additive colour ramp (base + i*step) and
; advances the base each row/frame, which never settles the same way.
; Best viewed with: Unlimited (live window); auto runs hit the cycle cap.
; Expected: palette[1..8] rewritten every frame (never settles); framebuffer
;           holds 8 bands of 384 words each, first word 0x01010101

MOVZ X20, 0x100000
MOVZ X1, 0x7000
ADD  X20, X20, X1
ADD  X20, X20, #0x104   ; 0x0010_7104 = PALETTE[1]
MOVZ X21, 0x110000      ; FRAMEBUFFER 0
MOVZ X22, 0x01000000
ADD  X22, X22, #0x010000
ADD  X22, X22, #0x100
ADD  X22, X22, #1       ; 0x01010101 band-index step
MOVZ X23, 0x00050000
ADD  X23, X23, #0x500
ADD  X23, X23, #5       ; 0x00050505 palette step
MOVZ X24, 0x00400000
ADD  X24, X24, #0x4000
ADD  X24, X24, #0x40    ; 0x00404040 base colour
MOVZ X25, 9             ; band limit
ADD  X26, X20, #0       ; pointer to palette[band]

MOVZ X1, 1              ; band index 1..8
band:
MOVZ X2, 0              ; band colour word = index * 0x01010101
ADD  X3, X1, #0
build:
ADD  X2, X2, X22
SUB  X3, X3, #1
CBNZ X3, build
MOVZ X4, 12             ; 12 rows per band
row:
STR  X24, [X26, #0]     ; palette[band] = current ramp colour
ADD  X24, X24, X23
MOVZ X5, 32             ; 32 words = one 128-pixel row
word:
STR  X2, [X21, #0]
ADD  X21, X21, #4
SUB  X5, X5, #1
CBNZ X5, word
SUB  X4, X4, #1
CBNZ X4, row
ADD  X26, X26, #4
ADD  X1, X1, #1
CMP  X1, X25
B.NE band

anim:
ADD  X2, X24, #0        ; start from the current base colour
ADD  X3, X20, #0        ; palette[1]
MOVZ X4, 8              ; eight entries per frame
rec:
STR  X2, [X3, #0]
ADD  X2, X2, X23
ADD  X3, X3, #4
SUB  X4, X4, #1
CBNZ X4, rec
ADD  X24, X24, X23      ; advance the ramp so the frame never repeats
B    anim