; === Display: colour bands ===
; Profile: RV32IM - M extension available; this demo uses base instructions.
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
LUI  t3, 0x1010
ADDI t3, t3, 0x101      ; 0x01010101 (4 pixels of colour 1)
ADDI t4, x0, 32
band1:
SW   t3, 0(t0)
ADDI t0, t0, 4
ADDI t4, t4, -1
BNE  t4, x0, band1

LUI  t3, 0x2020
ADDI t3, t3, 0x202      ; 0x02020202
ADDI t4, x0, 32
band2:
SW   t3, 0(t0)
ADDI t0, t0, 4
ADDI t4, t4, -1
BNE  t4, x0, band2

LUI  t3, 0x3030
ADDI t3, t3, 0x303      ; 0x03030303
ADDI t4, x0, 32
band3:
SW   t3, 0(t0)
ADDI t0, t0, 4
ADDI t4, t4, -1
BNE  t4, x0, band3
done:
BEQ  x0, x0, done
