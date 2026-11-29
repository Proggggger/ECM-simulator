; === Keyboard Echo -> SEG7 (AArch64) ===
; Waits for a key in the keyboard FIFO, shows its code on SEG7 DIGITS[1..2],
; then re-arms and waits for the next key (loop back to ``wait``).
; Press a key in the Keyboard window (or send a script event) to feed it.
; Reads are pure: PEEK never consumes, the ACK store pops the entry.
; AArch64 has no shift/or-immediate here, so the high nibble is found by
; repeated subtraction of 16.
; Best viewed with: any model
; Expected: SEG7 DIGITS[1] = key & 15, DIGITS[2] = key >> 4, again per key

MOVZ X1, 0x100000
ADD  X1, X1, #0x3000   ; 0x0010_3000 = KEYBOARD
MOVZ X2, 0x100000
ADD  X2, X2, #0x5000   ; 0x0010_5000 = SEG7
ADD  X15, X1, #4       ; PEEK
ADD  X16, X1, #8       ; ACK
ADD  X17, X2, #4       ; SEG7 DIGITS[1] (offset 4 is not STR-encodable)
ADD  X18, X2, #8       ; SEG7 DIGITS[2]
MOVZ X19, 1
MOVZ X20, 15
MOVZ X21, 16
wait:
LDR  X3, [X1, #0]      ; STATUS
AND  X3, X3, X19       ; data_ready
CBZ  X3, wait
LDR  X4, [X15, #0]     ; PEEK oldest key code
STR  XZR, [X16, #0]    ; ACK (pop it)
AND  X5, X4, X20       ; low nibble
STR  X5, [X17, #0]     ; SEG7 DIGITS[1]
MOVZ X6, 0             ; high-nibble counter
hi:
CMP  X4, X21
B.LT hi_done
SUB  X4, X4, X21
ADD  X6, X6, #1
B    hi
hi_done:
STR  X6, [X18, #0]     ; SEG7 DIGITS[2]
B    wait