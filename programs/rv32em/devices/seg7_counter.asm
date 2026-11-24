; === SEG7 Counter (memory-mapped device) ===
; Profile: RV32EM - 16 registers + M extension; t3-t5 become a0-a2.
; Counts 0..15 on the first digit of the 8-digit indicator, then spins.
; Open the SEG7 window to watch the digit; devices are enabled automatically
; when a device window is open. Best viewed with: any model
; Expected: a0 = 16, SEG7 DIGITS[0] = 15

LUI  t0, 0x105        ; 0x0010_5000 = SEG7
ADDI t1, x0, 0        ; counter
ADDI t2, x0, 16       ; limit
loop:
SW   t1, 0(t0)        ; DIGITS[0] = counter
ADDI t1, t1, 1
BLT  t1, t2, loop
done:
ADDI a0, t1, 0        ; a0 = 16 (observable result)
BEQ  x0, x0, done
