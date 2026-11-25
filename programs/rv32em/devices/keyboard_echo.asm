; === Keyboard Echo (PEEK / ACK) ===
; Profile: RV32EM - 16 registers + M extension; t3-t5 become a0-a2.
; Waits for a key in the keyboard FIFO, shows its code on SEG7 DIGITS[1..2],
; then re-arms and waits for the next key (loop back to ``wait``).
; Press a key in the Keyboard window (or send a script event) to feed it.
; Reads are pure: PEEK never consumes, the ACK store pops the entry.
; Best viewed with: any model
; Expected: SEG7 DIGITS[1] = key & 15, DIGITS[2] = key >> 4, again per key

LUI  t0, 0x103        ; 0x0010_3000 = KEYBOARD
LUI  a2, 0x105        ; 0x0010_5000 = SEG7
wait:
LW   t1, 0(t0)        ; STATUS
ANDI t1, t1, 1        ; data_ready
BEQ  t1, x0, wait
LW   t2, 4(t0)        ; PEEK oldest key code
SW   x0, 8(t0)        ; ACK (pop it)
ANDI a1, t2, 15       ; low nibble
SW   a1, 4(a2)        ; SEG7 DIGITS[1]
SRLI a1, t2, 4        ; high nibble
ANDI a1, a1, 15
SW   a1, 8(a2)        ; SEG7 DIGITS[2]
BEQ  x0, x0, wait
