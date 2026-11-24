; === Buttons -> SEG7 ===
; Profile: RV32IM - M extension available; this demo uses base instructions.
; Polls the 8-button block and mirrors the held mask onto SEG7 DIGITS[0].
; Hold buttons in the Buttons window (they are injected as input events at
; the scrubbed cycle and the run is re-simulated).
; Best viewed with: any model
; Expected: SEG7 DIGITS[0] equals the held-button mask

LUI  t0, 0x104        ; 0x0010_4000 = BUTTONS
LUI  t1, 0x105        ; 0x0010_5000 = SEG7
loop:
LW   t2, 0(t0)        ; STATE (held mask)
SW   t2, 0(t1)        ; SEG7 DIGITS[0]
BEQ  x0, x0, loop
