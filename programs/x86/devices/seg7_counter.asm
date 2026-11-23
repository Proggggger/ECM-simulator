; === SEG7 Counter (memory-mapped device) ===
; Counts 0..15 on the 8-digit indicator's first digit, then spins.
; Open the SEG7 window to watch it. Best viewed with: any model
; Expected: EDX = 16, SEG7 DIGITS[0] = 15

MOV ECX, 0x105000      ; SEG7 base
MOV EAX, 0             ; counter
loop:
MOV [ECX], EAX         ; DIGITS[0] = counter
ADD EAX, 1
CMP EAX, 16
JNE loop
MOV EDX, EAX           ; EDX = 16 (observable result)
done:
JMP done
