; === Display: colour bands ===
; Profile: RV32EM - 16 registers + M extension; t3-t5 become a0-a2.
; Programs the palette and paints three rows of the 128x96 framebuffer, one
; row per colour. The Display window composites the frame for the scrubbed
; cycle, so scrub back to watch the bands appear.
; Best viewed with: any model
; Expected: palette[1..3] set, framebuffer words 0..95 = 0x01010101,
;           0x02020202, 0x03030303 (32 words each)

LUI  t0, 0x107          ; DISPLAY control block
LUI  t1, 0x2DD
ADDI t1, t1, 0x4BF      ; 0x002DD4BF teal
SW   t1, 260(t0)        ; PALETTE[1] at 0x100 + 4
LUI  t1, 0xFBC
ADDI t1, t1, -220       ; 0x00FBBF24 amber
SW   t1, 264(t0)        ; PALETTE[2]
LUI  t1, 0xFB7
ADDI t1, t1, 389        ; 0x00FB7185 rose
SW   t1, 268(t0)        ; PALETTE[3]

LUI  t0, 0x110          ; FRAMEBUFFER 0
LUI  a1, 0x1010
ADDI a1, a1, 0x101      ; 0x01010101 (4 pixels of colour 1)
ADDI a2, x0, 32
band1:
SW   a1, 0(t0)
ADDI t0, t0, 4
ADDI a2, a2, -1
BNE  a2, x0, band1

LUI  a1, 0x2020
ADDI a1, a1, 0x202      ; 0x02020202
ADDI a2, x0, 32
band2:
SW   a1, 0(t0)
ADDI t0, t0, 4
ADDI a2, a2, -1
BNE  a2, x0, band2

LUI  a1, 0x3030
ADDI a1, a1, 0x303      ; 0x03030303
ADDI a2, x0, 32
band3:
SW   a1, 0(t0)
ADDI t0, t0, 4
ADDI a2, a2, -1
BNE  a2, x0, band3
done:
BEQ  x0, x0, done
