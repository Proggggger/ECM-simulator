; === Display: sprites over a clear frame (AArch64) ===
; Loads two 8x8 4bpp tiles into pattern memory, programs three palette entries,
; and enables three OAM sprites: a red ring, the same arrow tile flipped in X,
; and the arrow unflipped. The Display window composites sprites client-side
; over the presented framebuffer, so the whole effect is visible without a
; hardware blitter. 32-bit colour words are built from MOVZ plus ADDs because
; AArch64 cannot load a full immediate in one instruction.
; Best viewed with: any model
; Expected: display CTRL = 1, OAM[0..2] enabled, pattern words 0..15 nonzero

MOVZ X1, 0x100000
MOVZ X2, 0x7000
ADD  X1, X1, X2         ; 0x0010_7000 = DISPLAY
MOVZ X3, 1
STR  X3, [X1, #0]       ; CTRL: enable

MOVZ X3, 0x00FF0000
ADD  X3, X3, #0x4000
ADD  X3, X3, #0x40      ; 0x00FF4040 red
ADD  X2, X1, #0x104
STR  X3, [X2, #0]       ; PALETTE[1]

MOVZ X3, 0x00400000
ADD  X3, X3, #0xF000
ADD  X3, X3, #0xF0      ; 0x0040F0F0 green
ADD  X2, X1, #0x108
STR  X3, [X2, #0]       ; PALETTE[2]

MOVZ X3, 0x00400000
ADD  X3, X3, #0x4000
ADD  X3, X3, #0xFF      ; 0x004040FF blue
ADD  X2, X1, #0x10C
STR  X3, [X2, #0]       ; PALETTE[3]

; OAM at +0x800: X, Y, TILE, ATTR (bit3 enable, bit0 flip-x, bit1 flip-y)
MOVZ X4, 0x100000
ADD  X4, X4, #0x7000
ADD  X4, X4, #0x800     ; 0x0010_7800
MOVZ X3, 40
ADD  X5, X4, #0
STR  X3, [X5, #0]       ; sprite0 X
MOVZ X3, 20
ADD  X5, X4, #4
STR  X3, [X5, #0]       ; sprite0 Y
ADD  X5, X4, #8
STR  XZR, [X5, #0]      ; sprite0 TILE = 0
MOVZ X3, 8
ADD  X5, X4, #12
STR  X3, [X5, #0]       ; sprite0 ATTR: enabled, tile 0
MOVZ X3, 80
ADD  X5, X4, #16
STR  X3, [X5, #0]       ; sprite1 X
MOVZ X3, 20
ADD  X5, X4, #20
STR  X3, [X5, #0]       ; sprite1 Y
MOVZ X3, 1
ADD  X5, X4, #24
STR  X3, [X5, #0]       ; sprite1 TILE
MOVZ X3, 9
ADD  X5, X4, #28
STR  X3, [X5, #0]       ; sprite1 ATTR: enabled | flip-x, tile 1
MOVZ X3, 60
ADD  X5, X4, #32
STR  X3, [X5, #0]       ; sprite2 X
MOVZ X3, 56
ADD  X5, X4, #36
STR  X3, [X5, #0]       ; sprite2 Y
MOVZ X3, 1
ADD  X5, X4, #40
STR  X3, [X5, #0]       ; sprite2 TILE
MOVZ X3, 8
ADD  X5, X4, #44
STR  X3, [X5, #0]       ; sprite2 ATTR: enabled, tile 1

; PATTERN memory at 0x0011_8000: tile 0 = ring (colour 1), tile 1 = arrow (3)
MOVZ X6, 0x110000
ADD  X6, X6, #0x8000    ; 0x0011_8000
MOVZ X7, 0x11000000
ADD  X7, X7, #0x110000
ADD  X7, X7, #0x1000
ADD  X7, X7, #0x100
ADD  X7, X7, #0x10
ADD  X7, X7, #1         ; 0x11111111
MOVZ X8, 0x10000000
ADD  X8, X8, #1         ; 0x10000001
ADD  X9, X6, #0
STR  X7, [X9, #0]       ; tile0 row0
ADD  X9, X6, #4
STR  X8, [X9, #0]       ; tile0 row1
ADD  X9, X6, #8
STR  X8, [X9, #0]
ADD  X9, X6, #12
STR  X8, [X9, #0]
ADD  X9, X6, #16
STR  X8, [X9, #0]
ADD  X9, X6, #20
STR  X8, [X9, #0]
ADD  X9, X6, #24
STR  X8, [X9, #0]
ADD  X9, X6, #28
STR  X7, [X9, #0]       ; tile0 row7

MOVZ X7, 0x00030000
ADD  X7, X7, #0x3000    ; 0x00033000
ADD  X9, X6, #32
STR  X7, [X9, #0]       ; tile1 row0
MOVZ X7, 0x00330000
ADD  X7, X7, #0x3000
ADD  X7, X7, #0x300     ; 0x00333300
ADD  X9, X6, #36
STR  X7, [X9, #0]       ; tile1 row1
MOVZ X10, 0x03330000
ADD  X10, X10, #0x3000
ADD  X10, X10, #0x300
ADD  X10, X10, #0x30    ; 0x03333330
ADD  X9, X6, #40
STR  X10, [X9, #0]      ; tile1 row2
MOVZ X10, 0x33000000
ADD  X10, X10, #0x330000
ADD  X10, X10, #0x3000
ADD  X10, X10, #0x300
ADD  X10, X10, #0x30
ADD  X10, X10, #3       ; 0x33333333
ADD  X9, X6, #44
STR  X10, [X9, #0]      ; tile1 row3
ADD  X9, X6, #48
STR  X7, [X9, #0]       ; tile1 row4
ADD  X9, X6, #52
STR  X7, [X9, #0]       ; tile1 row5
ADD  X9, X6, #56
STR  X7, [X9, #0]       ; tile1 row6
ADD  X9, X6, #60
STR  X7, [X9, #0]       ; tile1 row7

done:
NOP
B    done