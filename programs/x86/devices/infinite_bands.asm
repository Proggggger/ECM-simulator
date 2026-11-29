; === Display: infinite drifting bands (IA-32) ===
; Paints eight horizontal bands once - giving each band its own palette entry -
; then keeps recolouring palette[1..8] forever. The framebuffer itself never
; changes; the animation is the palette. IA-32 in this model has no shift or
; multiply, so instead of the RISC-V demo's xorshift PRNG it walks an additive
; colour ramp and advances the base every frame, so it never settles.
; Best viewed with: Unlimited (live window); auto runs hit the cycle cap.
; Expected: palette[1..8] rewritten during painting and forever after;
;           framebuffer holds 8 bands of 384 words each, first word 0x01010101

MOV EDI, 0x110000      ; FRAMEBUFFER 0
MOV EBX, 1             ; band index 1..8
MOV EBP, 0x107104      ; PALETTE[1]
band:
MOV EAX, 0             ; band colour word = index * 0x01010101
MOV EDX, EBX
MOV ECX, 0x01010101
build:
ADD EAX, ECX
SUB EDX, 1
JNZ build
MOV ESI, 12            ; 12 rows per band
row:
MOV [EBP], EAX         ; palette[band] (rewritten every row)
MOV EDX, 32            ; 32 words = one 128-pixel row
word:
MOV [EDI], EAX
ADD EDI, 4
SUB EDX, 1
JNZ word
SUB ESI, 1
JNZ row
ADD EBP, 4
ADD EBX, 1
CMP EBX, 9
JNE band

MOV EBX, 0x00404040    ; base colour
MOV EBP, 0x00050505    ; palette step
anim:
MOV ECX, 0x107104      ; palette[1]
MOV EDX, 8             ; eight entries per frame
MOV EAX, EBX
rec:
MOV [ECX], EAX
ADD EAX, EBP
ADD ECX, 4
SUB EDX, 1
JNZ rec
ADD EBX, EBP           ; advance the ramp so the frame never repeats
JMP anim