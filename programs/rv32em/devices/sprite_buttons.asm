; === Display: button-driven sprite ===
; Profile: RV32EM - 16 registers + M extension; this demo stays within them.
; Draws an 8x8 solid tile as OAM sprite 0 and moves it with BUTTONS 0..3
; (0 left, 1 right, 2 up, 3 down). Holding a button repeats the move once per
; poll; the delay loop keeps it controllable. Open the Buttons window and hold
; a pad (or the matching arrow key) to steer.
; Best viewed with: Unlimited (live window) or a 2,000-cycle explicit run
; Expected: OAM[0] = X, Y, tile 0, ATTR 8; X follows buttons 0/1 in 0..120,
;           Y follows buttons 2/3 in 0..88

LUI  t0, 0x107
ADDI t1, x0, 1
SW   t1, 0(t0)            ; CTRL: enable
LUI  t1, 0xFFE
ADDI t1, t1, 0x66
SW   t1, 260(t0)          ; PALETTE[1] = 0x00FFE066

LUI  t1, 0x108
ADDI t1, t1, -2048        ; 0x00107800 OAM base
ADDI s0, x0, 56           ; sprite X
ADDI s1, x0, 44           ; sprite Y
SW   s0, 0(t1)
SW   s1, 4(t1)
SW   x0, 8(t1)            ; TILE 0
ADDI a2, x0, 8
SW   a2, 12(t1)           ; ATTR: enabled

LUI  t2, 0x118            ; 0x00118000 PATTERN memory
LUI  a2, 0x11111
ADDI a2, a2, 0x111        ; 0x11111111 solid 8-pixel row
ADDI a0, x0, 8
pat:
SW   a2, 0(t2)
ADDI t2, t2, 4
ADDI a0, a0, -1
BNE  a0, x0, pat

LUI  t0, 0x104            ; 0x00104000 BUTTONS
loop:
LW   t2, 0(t0)            ; held mask
ANDI a2, t2, 1
BEQ  a2, x0, L1
ADDI s0, s0, -2
BGE  s0, x0, L1
ADDI s0, x0, 0
L1:
ANDI a2, t2, 2
BEQ  a2, x0, L2
ADDI s0, s0, 2
ADDI a2, x0, 120          ; 128 - 8
BGE  a2, s0, L2
ADDI s0, a2, 0
L2:
ANDI a2, t2, 4
BEQ  a2, x0, L3
ADDI s1, s1, -2
BGE  s1, x0, L3
ADDI s1, x0, 0
L3:
ANDI a2, t2, 8
BEQ  a2, x0, L4
ADDI s1, s1, 2
ADDI a2, x0, 88           ; 96 - 8
BGE  a2, s1, L4
ADDI s1, a2, 0
L4:
SW   s0, 0(t1)            ; OAM[0].X
SW   s1, 4(t1)            ; OAM[0].Y
ADDI a1, x0, 40           ; poll delay, so held buttons step instead of fly
delay:
ADDI a1, a1, -1
BNE  a1, x0, delay
BEQ  x0, x0, loop
