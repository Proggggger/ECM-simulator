; === Display: colour bands (IA-32) ===
; Programs the palette and paints three rows of the 128x96 framebuffer, one
; row per colour. The Display window composites the frame for the scrubbed
; cycle, so scrub back to watch the bands appear.
; Best viewed with: any model
; Expected: palette[1..3] set, framebuffer words 0..95 = 0x01010101,
;           0x02020202, 0x03030303 (32 words each)

MOV ECX, 0x107104      ; PALETTE[1]
MOV EAX, 0x002DD4BF    ; teal
MOV [ECX], EAX
MOV EAX, 0x00FBBF24    ; amber
MOV [ECX+4], EAX
MOV EAX, 0x00FB7185    ; rose
MOV [ECX+8], EAX

MOV EDI, 0x110000      ; FRAMEBUFFER 0
MOV EAX, 0x01010101
MOV EDX, 32
band1:
MOV [EDI], EAX
ADD EDI, 4
SUB EDX, 1
JNZ band1

MOV EAX, 0x02020202
MOV EDX, 32
band2:
MOV [EDI], EAX
ADD EDI, 4
SUB EDX, 1
JNZ band2

MOV EAX, 0x03030303
MOV EDX, 32
band3:
MOV [EDI], EAX
ADD EDI, 4
SUB EDX, 1
JNZ band3

done:
JMP done