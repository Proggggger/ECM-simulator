; === Display: sprites over a clear frame ===
; Profile: RV32IM - M extension available; this demo uses base instructions.
; Loads two 8x8 4bpp tiles into pattern memory, programs three palette entries,
; and enables three OAM sprites: a red ring, the same arrow tile flipped in X,
; and the arrow unflipped. The Display window composites sprites client-side
; over the presented framebuffer, so the whole effect is visible without a
; hardware blitter.
; Best viewed with: any model
; Expected: display CTRL = 1, OAM[0..2] enabled, pattern words 0..15 nonzero

LUI  t0, 0x107          ; DISPLAY control block
ADDI t1, x0, 1
SW   t1, 0(t0)          ; CTRL: enable

ADDI t0, t0, 256        ; PALETTE at +0x100
LUI  t1, 0xFF4
ADDI t1, t1, 0x40       ; 0x00FF4040 red
SW   t1, 4(t0)          ; PALETTE[1]
LUI  t1, 0x40F
ADDI t1, t1, 0xF0       ; 0x0040F0F0 green
SW   t1, 8(t0)          ; PALETTE[2]
LUI  t1, 0x404
ADDI t1, t1, 0xFF       ; 0x004040FF blue
SW   t1, 12(t0)         ; PALETTE[3]

; OAM at +0x800: X, Y, TILE, ATTR (bit3 enable, bit0 flip-x, bit1 flip-y)
LUI  t0, 0x108
ADDI t0, t0, -2048      ; 0x0010_7800
ADDI t1, x0, 40
SW   t1, 0(t0)          ; sprite0 X
ADDI t1, x0, 20
SW   t1, 4(t0)          ; sprite0 Y
ADDI t1, x0, 8
SW   t1, 12(t0)         ; sprite0 ATTR: enabled, tile 0
ADDI t1, x0, 80
SW   t1, 16(t0)         ; sprite1 X
ADDI t1, x0, 20
SW   t1, 20(t0)         ; sprite1 Y
ADDI t1, x0, 1
SW   t1, 24(t0)         ; sprite1 TILE
ADDI t1, x0, 9
SW   t1, 28(t0)         ; sprite1 ATTR: enabled | flip-x, tile 1
ADDI t1, x0, 60
SW   t1, 32(t0)         ; sprite2 X
ADDI t1, x0, 56
SW   t1, 36(t0)         ; sprite2 Y
ADDI t1, x0, 1
SW   t1, 40(t0)         ; sprite2 TILE
ADDI t1, x0, 8
SW   t1, 44(t0)         ; sprite2 ATTR: enabled, tile 1

; PATTERN memory at 0x0011_8000: tile 0 = ring (colour 1), tile 1 = arrow (3)
LUI  t0, 0x118
LUI  t3, 0x11111
ADDI t3, t3, 0x111      ; 0x11111111
SW   t3, 0(t0)          ; tile0 row0
LUI  t3, 0x10000
ADDI t3, t3, 1          ; 0x10000001
SW   t3, 4(t0)          ; tile0 row1
SW   t3, 8(t0)          ; tile0 row2
SW   t3, 12(t0)         ; tile0 row3
SW   t3, 16(t0)         ; tile0 row4
SW   t3, 20(t0)         ; tile0 row5
SW   t3, 24(t0)         ; tile0 row6
LUI  t3, 0x11111
ADDI t3, t3, 0x111
SW   t3, 28(t0)         ; tile0 row7

LUI  t3, 0x33
SW   t3, 32(t0)         ; tile1 row0: 0x00033000
LUI  t3, 0x333
ADDI t3, t3, 0x300
SW   t3, 36(t0)         ; tile1 row1: 0x00333300
LUI  t3, 0x3333
ADDI t3, t3, 0x330
SW   t3, 40(t0)         ; tile1 row2: 0x03333330
LUI  t3, 0x33333
ADDI t3, t3, 0x333
SW   t3, 44(t0)         ; tile1 row3: 0x33333333
LUI  t3, 0x333
ADDI t3, t3, 0x300
SW   t3, 48(t0)         ; tile1 row4
SW   t3, 52(t0)         ; tile1 row5
SW   t3, 56(t0)         ; tile1 row6
SW   t3, 60(t0)         ; tile1 row7

done:
NOP
BEQ  x0, x0, done
