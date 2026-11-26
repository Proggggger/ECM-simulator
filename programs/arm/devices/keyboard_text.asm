; === Keyboard Echo -> Text Display ===
; Waits for keys in the keyboard FIFO and echoes each one as a character on
; the display's text layer (CTRL bit 3), starting at row 0 column 0 and
; advancing one 8x8 cell per key. Text buffer lives at 0x0011_7000; TEXT_OUT
; writes a cell and auto-advances the cursor (row<<8 | col).
; The 64-bit LDR/STR form only encodes 8-byte-aligned offsets, so PEEK and ACK
; use precomputed addresses in X15/X16.
; Press a key in the Keyboard window (or send a script event) to feed it.
; Best viewed with: any model
; Expected: TEXT cell[0] = 0x00000141 for key 0x41 ('A'), next cell follows

MOVZ X1, 0x100000
MOVZ X2, 0x3000
ADD  X1, X1, X2        ; 0x0010_3000 = KEYBOARD
ADD  X15, X1, #4       ; 0x0010_3004 PEEK
ADD  X16, X1, #8       ; 0x0010_3008 ACK
MOVZ X4, 0x100000
MOVZ X5, 0x7000
ADD  X4, X4, X5        ; 0x0010_7000 = DISPLAY
ADD  X6, X4, #0x18     ; TEXT_CURSOR
ADD  X7, X4, #0x20     ; TEXT_OUT
MOVZ X8, 9             ; ENABLE | TEXT
STR  X8, [X4, #0]      ; CTRL
ADD  X9, X4, #0x104    ; PALETTE[1]
MOVZ X10, 0xFFFF       ; 0x0000_FFFF cyan
STR  X10, [X9, #0]
MOVZ X17, 1
wait:
LDR  X9, [X1, #0]      ; STATUS
AND  X9, X9, X17
CBZ  X9, wait
LDR  X9, [X15, #0]     ; PEEK oldest key code
STR  XZR, [X16, #0]    ; ACK (pop it)
ADD  X9, X9, #0x100    ; cell = char | fg(1) << 8
STR  X9, [X7, #0]      ; TEXT_OUT, cursor advances
B    wait
