; === Keyboard Echo -> Text Display ===
; Waits for keys in the keyboard FIFO and echoes each one as a character on
; the display's text layer (CTRL bit 3), starting at row 0 column 0 and
; advancing one 8x8 cell per key. Text buffer lives at 0x0011_7000; TEXT_OUT
; writes a cell and auto-advances the cursor (row<<8 | col).
; Press a key in the Keyboard window (or send a script event) to feed it.
; Best viewed with: any model
; Expected: TEXT cell[0] = 0x00000141 for key 0x41 ('A'), next cell follows

MOV ECX, 0x103000      ; KEYBOARD
MOV EDX, 0x107000      ; DISPLAY
MOV EAX, 9
MOV [EDX], EAX         ; CTRL = ENABLE | TEXT
MOV EBP, 0x107104      ; PALETTE[1]
MOV EAX, 0xFFFF        ; 0x0000_FFFF cyan
MOV [EBP], EAX
MOV ESI, 1
wait:
MOV EAX, [ECX]         ; STATUS
AND EAX, ESI           ; data_ready
JZ wait
MOV EAX, [ECX+4]       ; PEEK oldest key code
MOV EBX, 0
MOV [ECX+8], EBX       ; ACK (pop it)
MOV EDI, 0x100
ADD EAX, EDI           ; cell = char | fg(1) << 8
MOV [EDX+0x20], EAX    ; TEXT_OUT, cursor advances
JMP wait
