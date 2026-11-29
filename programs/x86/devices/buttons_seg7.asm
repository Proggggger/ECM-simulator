; === Buttons -> SEG7 (IA-32) ===
; Polls the 8-button block and mirrors the held mask onto SEG7 DIGITS[0].
; Hold buttons in the Buttons window (they are injected as input events at
; the scrubbed cycle and the run is re-simulated).
; Best viewed with: any model
; Expected: SEG7 DIGITS[0] equals the held-button mask (EAX holds the mask too)

MOV ECX, 0x104000      ; BUTTONS
MOV EDX, 0x105000      ; SEG7
loop:
MOV EAX, [ECX]         ; STATE (held mask)
MOV [EDX], EAX         ; SEG7 DIGITS[0]
JMP loop