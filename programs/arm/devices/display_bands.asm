; === Display: colour bands (AArch64) ===
; Programs the palette and paints three rows of the 128x96 framebuffer, one
; row per colour. The Display window composites the frame for the scrubbed
; cycle, so scrub back to watch the bands appear.
; AArch64 has no OR-immediate and MOVZ only loads a 16-bit halfword, so each
; 32-bit colour word is built with MOVZ plus shifted/immediate ADDs.
; Best viewed with: any model
; Expected: palette[1..3] set, framebuffer words 0..95 = 0x01010101,
;           0x02020202, 0x03030303 (32 words each)

MOVZ X1, 0x100000
MOVZ X2, 0x7000
ADD  X1, X1, X2         ; 0x0010_7000 = DISPLAY

MOVZ X3, 0x002D0000
ADD  X3, X3, #0xD000    ; 0x002DD4BF teal
ADD  X3, X3, #0x4BF
ADD  X2, X1, #0x104
STR  X3, [X2, #0]       ; PALETTE[1]

MOVZ X3, 0x00FB0000
ADD  X3, X3, #0xB000    ; 0x00FBBF24 amber
ADD  X3, X3, #0xF24
ADD  X2, X1, #0x108
STR  X3, [X2, #0]       ; PALETTE[2]

MOVZ X3, 0x00FB0000
ADD  X3, X3, #0x7000    ; 0x00FB7185 rose
ADD  X3, X3, #0x185
ADD  X2, X1, #0x10C
STR  X3, [X2, #0]       ; PALETTE[3]

MOVZ X0, 0x110000       ; FRAMEBUFFER 0
MOVZ X4, 0x01000000
ADD  X4, X4, #0x010000
ADD  X4, X4, #0x100
ADD  X4, X4, #1         ; 0x01010101
MOVZ X5, 32
band1:
STR  X4, [X0, #0]
ADD  X0, X0, #4
SUB  X5, X5, #1
CBNZ X5, band1

MOVZ X4, 0x02000000
ADD  X4, X4, #0x020000
ADD  X4, X4, #0x200
ADD  X4, X4, #2         ; 0x02020202
MOVZ X5, 32
band2:
STR  X4, [X0, #0]
ADD  X0, X0, #4
SUB  X5, X5, #1
CBNZ X5, band2

MOVZ X4, 0x03000000
ADD  X4, X4, #0x030000
ADD  X4, X4, #0x300
ADD  X4, X4, #3         ; 0x03030303
MOVZ X5, 32
band3:
STR  X4, [X0, #0]
ADD  X0, X0, #4
SUB  X5, X5, #1
CBNZ X5, band3

done:
B    done