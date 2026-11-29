; === Keyboard Echo -> SEG7 (IA-32) ===
; Waits for a key in the keyboard FIFO, shows its code on SEG7 DIGITS[1..2],
; then re-arms and waits for the next key (loop back to ``wait``).
; Press a key in the Keyboard window (or send a script event) to feed it.
; Reads are pure: PEEK never consumes, the ACK store pops the entry.
; IA-32 has no shift, so the high nibble is found by repeated subtraction of 16.
; Best viewed with: any model
; Expected: SEG7 DIGITS[1] = key & 15, DIGITS[2] = key >> 4, again per key

MOV ECX, 0x103000      ; KEYBOARD
MOV EDX, 0x105000      ; SEG7
MOV ESI, 1
wait:
MOV EAX, [ECX]         ; STATUS
AND EAX, ESI           ; data_ready
JZ wait
MOV EAX, [ECX+4]       ; PEEK oldest key code
MOV EBP, EAX           ; keep the key for the high nibble
MOV EBX, 0
MOV [ECX+8], EBX       ; ACK (pop it)
AND EAX, 15            ; low nibble
MOV [EDX+4], EAX       ; SEG7 DIGITS[1]
MOV EAX, EBP
MOV EBX, 0             ; high-nibble counter
hi:
CMP EAX, 16
JL hi_done
SUB EAX, 16
ADD EBX, 1
JMP hi
hi_done:
MOV [EDX+8], EBX       ; SEG7 DIGITS[2]
JMP wait