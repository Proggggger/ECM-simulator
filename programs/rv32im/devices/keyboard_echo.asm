; === Keyboard Echo (PEEK / ACK) ===
; Profile: RV32IM - M extension available; this demo uses base instructions.
; Waits for a key in the keyboard FIFO, shows its code on SEG7 DIGITS[1..2],
; then re-arms and waits for the next key (loop back to ``wait``).
; Press a key in the Keyboard window (or send a script event) to feed it.
; Reads are pure: PEEK never consumes, the ACK store pops the entry.
; Best viewed with: any model
; Expected: SEG7 DIGITS[1] = key & 15, DIGITS[2] = key >> 4, again per key

LUI  t0, 0x103        ; 0x0010_3000 = KEYBOARD
LUI  t4, 0x105        ; 0x0010_5000 = SEG7
wait:
LW   t1, 0(t0)        ; STATUS
ANDI t1, t1, 1        ; data_ready
BEQ  t1, x0, wait
LW   t2, 4(t0)        ; PEEK oldest key code
SW   x0, 8(t0)        ; ACK (pop it)
ANDI t3, t2, 15       ; low nibble
SW   t3, 4(t4)        ; SEG7 DIGITS[1]
SRLI t3, t2, 4        ; high nibble
ANDI t3, t3, 15
SW   t3, 8(t4)        ; SEG7 DIGITS[2]
BEQ  x0, x0, wait
