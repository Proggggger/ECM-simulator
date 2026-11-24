; === Timer interrupt (single-cycle family) ===
; Profile: RV32IM - M extension available; this demo uses base instructions.
; Arms TIMER0 for a periodic interrupt, installs the handler in VECTOR[0],
; and counts handler entries in s1. After the 6th interrupt the handler stops
; the timer, so the run settles instead of spinning forever. Return is a
; single store to IRQ.RET, so no CALL/RET is required.
; Supported by: single_cycle and configurable (the models whose fetch takes a
; precise interrupt). Other models run polling instead.
; Expected: s1 = 6, IRQ takes == returns == 6, timer stopped (CTRL = 0)

LUI  t0, 0x100          ; IRQ controller
ADDI t1, x0, 56         ; handler byte address (see label below)
SW   t1, 32(t0)         ; VECTOR[0]
LUI  t2, 0x80000
ADDI t2, t2, 1          ; global enable | source 0
SW   t2, 4(t0)
LUI  t2, 0x101          ; TIMER0
ADDI t3, x0, 3          ; compare = 3
SW   t3, 4(t2)
ADDI t3, x0, 7          ; run | periodic | irq-enable
SW   t3, 8(t2)
ADDI s0, x0, 1          ; architectural marker (observable after settling)
loop:
NOP                     ; a taken branch every cycle would block the IRQ
BEQ  x0, x0, loop
handler:                ; byte offset 56 in this program
ADDI s1, s1, 1
LW   t4, 12(t2)         ; STATUS
SW   t4, 12(t2)         ; W1C the match flag
ADDI t5, x0, 6
BNE  s1, t5, keep_going
SW   x0, 8(t2)          ; 6th interrupt: stop the timer
keep_going:
SW   x0, 20(t0)         ; IRQ.RET -> restore saved PC
BEQ  x0, x0, loop
