; === SEG7 Counter (memory-mapped device) ===
; Counts 0..15 on the 8-digit indicator's first digit, then spins.
; Open the SEG7 window to watch it. Best viewed with: any model
; Expected: X5 = 16, SEG7 DIGITS[0] = 15

MOVZ X1, 0x100000      ; 0x0010_0000 MMIO base
MOVZ X4, 0x5000        ; SEG7 slot offset
ADD  X1, X1, X4        ; SEG7 base = 0x0010_5000
MOVZ X2, 0             ; counter
MOVZ X3, 16            ; limit
loop:
STR  X2, [X1, #0]      ; DIGITS[0] = counter
ADD  X2, X2, #1
CMP  X2, X3
B.NE loop
ADD  X5, X2, #0        ; X5 = 16 (observable result)
done:
B done
