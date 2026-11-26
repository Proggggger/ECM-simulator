; === Keyboard Echo -> Text Display ===
; Profile: RV32E - 16 registers (x0-x15); this demo only uses t0-t2 and s0-s1.
; Waits for keys in the keyboard FIFO and echoes each one as a character on
; the display's text layer (CTRL bit 3), starting at row 0 column 0 and
; advancing one 8x8 cell per key. Text buffer lives at 0x0011_7000; TEXT_OUT
; writes a cell and auto-advances the cursor (row<<8 | col).
; Press a key in the Keyboard window (or send a script event) to feed it.
; Best viewed with: any model
; Expected: TEXT cell[0] = 0x00000141 for key 0x41 ('A'), next cell follows

LUI  t0, 0x103        ; 0x0010_3000 = KEYBOARD
LUI  s0, 0x107
ADDI s0, s0, 0x18     ; 0x0010_7018 TEXT_CURSOR
LUI  s1, 0x107
ADDI s1, s1, 0x20     ; 0x0010_7020 TEXT_OUT
LUI  t1, 0x107
ADDI t2, x0, 9        ; ENABLE | TEXT
SW   t2, 0(t1)        ; CTRL
LUI  t2, 0x1000
ADDI t2, t2, -1       ; 0x00FF_FFFF white
SW   t2, 0x104(t1)    ; PALETTE[1] = white
wait:
LW   t1, 0(t0)        ; STATUS
ANDI t1, t1, 1        ; data_ready
BEQ  t1, x0, wait
LW   t2, 4(t0)        ; PEEK oldest key code
SW   x0, 8(t0)        ; ACK (pop it)
ADDI t2, t2, 0x100    ; cell = char | fg(1) << 8
SW   t2, 0(s1)        ; TEXT_OUT, cursor advances
BEQ  x0, x0, wait
