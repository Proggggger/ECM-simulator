; === Display: button-driven sprite (AArch64) ===
; Draws an 8x8 solid tile as OAM sprite 0 and moves it with BUTTONS 0..3
; (0 left, 1 right, 2 up, 3 down). Holding a button repeats the move once per
; poll; the delay loop keeps it controllable. Open the Buttons window and hold
; a pad (or the matching arrow key) to steer.
; Best viewed with: Unlimited (live window) or a 2,000-cycle explicit run
; Expected: OAM[0] = X, Y, tile 0, ATTR 8; X follows buttons 0/1 in 0..120,
;           Y follows buttons 2/3 in 0..88

MOVZ X1, 0x100000
ADD  X1, X1, #0x7000    ; 0x0010_7000 = DISPLAY
MOVZ X2, 1
STR  X2, [X1, #0]       ; CTRL: enable
MOVZ X2, 0x00FF0000
ADD  X2, X2, #0xE000
ADD  X2, X2, #0x66      ; 0x00FFE066
ADD  X3, X1, #0x104
STR  X2, [X3, #0]       ; PALETTE[1]
ADD  X1, X1, #0x800     ; 0x0010_7800 OAM base

MOVZ X2, 56
ADD  X20, X2, #0        ; sprite X
MOVZ X2, 44
ADD  X21, X2, #0        ; sprite Y
STR  X20, [X1, #0]      ; OAM[0].X
ADD  X5, X1, #4
STR  X21, [X5, #0]      ; OAM[0].Y
ADD  X5, X1, #8
STR  XZR, [X5, #0]      ; OAM[0].TILE = 0
MOVZ X2, 8
ADD  X5, X1, #12
STR  X2, [X5, #0]       ; OAM[0].ATTR: enabled

MOVZ X4, 0x110000
ADD  X4, X4, #0x8000    ; 0x0011_8000 PATTERN memory
MOVZ X6, 0x11000000
ADD  X6, X6, #0x110000
ADD  X6, X6, #0x1000
ADD  X6, X6, #0x100
ADD  X6, X6, #0x10
ADD  X6, X6, #1         ; 0x11111111 solid 8-pixel row
MOVZ X7, 8
pat:
STR  X6, [X4, #0]
ADD  X4, X4, #4
SUB  X7, X7, #1
CBNZ X7, pat

MOVZ X3, 0x100000
ADD  X3, X3, #0x4000    ; 0x0010_4000 BUTTONS
MOVZ X24, 120           ; 128 - 8
MOVZ X25, 88            ; 96 - 8

loop:
LDR  X22, [X3, #0]      ; held mask
MOVZ X23, 1
AND  X6, X22, X23
CBZ  X6, L1
SUB  X20, X20, #2
CMP  X20, XZR
B.GE L1
MOVZ X20, 0
L1:
MOVZ X23, 2
AND  X6, X22, X23
CBZ  X6, L2
ADD  X20, X20, #2
CMP  X24, X20
B.GE L2
ADD  X20, X24, #0
L2:
MOVZ X23, 4
AND  X6, X22, X23
CBZ  X6, L3
SUB  X21, X21, #2
CMP  X21, XZR
B.GE L3
MOVZ X21, 0
L3:
MOVZ X23, 8
AND  X6, X22, X23
CBZ  X6, L4
ADD  X21, X21, #2
CMP  X25, X21
B.GE L4
ADD  X21, X25, #0
L4:
STR  X20, [X1, #0]      ; OAM[0].X
ADD  X5, X1, #4
STR  X21, [X5, #0]      ; OAM[0].Y
MOVZ X6, 40             ; poll delay, so held buttons step instead of fly
delay:
SUB  X6, X6, #1
CBNZ X6, delay
B    loop