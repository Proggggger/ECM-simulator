; === Display: sprites over a clear frame (IA-32) ===
; Loads two 8x8 4bpp tiles into pattern memory, programs three palette entries,
; and enables three OAM sprites: a red ring, the same arrow tile flipped in X,
; and the arrow unflipped. The Display window composites sprites client-side
; over the presented framebuffer, so the whole effect is visible without a
; hardware blitter.
; Best viewed with: any model
; Expected: display CTRL = 1, OAM[0..2] enabled, pattern words 0..15 nonzero

MOV ECX, 0x107000      ; DISPLAY
MOV EAX, 1
MOV [ECX], EAX         ; CTRL: enable

MOV EBP, 0x107104      ; PALETTE[1]
MOV EAX, 0x00FF4040    ; red
MOV [EBP], EAX
MOV EAX, 0x0040F0F0    ; green
MOV [EBP+4], EAX
MOV EAX, 0x004040FF    ; blue
MOV [EBP+8], EAX

; OAM at +0x800: X, Y, TILE, ATTR (bit3 enable, bit0 flip-x, bit1 flip-y)
MOV EBX, 0x107800
MOV EAX, 40
MOV [EBX], EAX         ; sprite0 X
MOV EAX, 20
MOV [EBX+4], EAX       ; sprite0 Y
MOV EAX, 0
MOV [EBX+8], EAX       ; sprite0 TILE
MOV EAX, 8
MOV [EBX+12], EAX      ; sprite0 ATTR: enabled, tile 0
MOV EAX, 80
MOV [EBX+16], EAX      ; sprite1 X
MOV EAX, 20
MOV [EBX+20], EAX      ; sprite1 Y
MOV EAX, 1
MOV [EBX+24], EAX      ; sprite1 TILE
MOV EAX, 9
MOV [EBX+28], EAX      ; sprite1 ATTR: enabled | flip-x, tile 1
MOV EAX, 60
MOV [EBX+32], EAX      ; sprite2 X
MOV EAX, 56
MOV [EBX+36], EAX      ; sprite2 Y
MOV EAX, 1
MOV [EBX+40], EAX      ; sprite2 TILE
MOV EAX, 8
MOV [EBX+44], EAX      ; sprite2 ATTR: enabled, tile 1

; PATTERN memory at 0x0011_8000: tile 0 = ring (colour 1), tile 1 = arrow (3)
MOV ECX, 0x118000
MOV EAX, 0x11111111
MOV [ECX], EAX         ; tile0 row0
MOV EAX, 0x10000001
MOV [ECX+4], EAX       ; tile0 row1
MOV [ECX+8], EAX
MOV [ECX+12], EAX
MOV [ECX+16], EAX
MOV [ECX+20], EAX
MOV [ECX+24], EAX      ; tile0 row6
MOV EAX, 0x11111111
MOV [ECX+28], EAX      ; tile0 row7

MOV EAX, 0x00033000
MOV [ECX+32], EAX      ; tile1 row0
MOV EAX, 0x00333300
MOV [ECX+36], EAX      ; tile1 row1
MOV EAX, 0x03333330
MOV [ECX+40], EAX      ; tile1 row2
MOV EAX, 0x33333333
MOV [ECX+44], EAX      ; tile1 row3
MOV EAX, 0x00333300
MOV [ECX+48], EAX      ; tile1 row4
MOV [ECX+52], EAX      ; tile1 row5
MOV [ECX+56], EAX      ; tile1 row6
MOV [ECX+60], EAX      ; tile1 row7

done:
NOP
JMP done