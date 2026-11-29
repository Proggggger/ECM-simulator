; === Buttons -> SEG7 (AArch64) ===
; Polls the 8-button block and mirrors the held mask onto SEG7 DIGITS[0].
; Hold buttons in the Buttons window (they are injected as input events at
; the scrubbed cycle and the run is re-simulated).
; Best viewed with: any model
; Expected: SEG7 DIGITS[0] equals the held-button mask (X3 holds the mask too)

MOVZ X1, 0x100000
ADD  X1, X1, #0x4000   ; 0x0010_4000 = BUTTONS
ADD  X2, X1, #0x1000   ; 0x0010_5000 = SEG7
loop:
LDR  X3, [X1, #0]      ; STATE (held mask)
STR  X3, [X2, #0]      ; SEG7 DIGITS[0]
B    loop