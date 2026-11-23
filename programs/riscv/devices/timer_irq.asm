; === Timer interrupt (single-cycle family) ===
; Arms TIMER0 for a periodic interrupt, installs the handler in VECTOR[0],
; and counts handler entries in s1 while spinning in s0. Return is a single
; store to IRQ.RET, so no CALL/RET is required.
; Supported by: single_cycle and configurable (the models whose fetch takes a
; precise interrupt). Other models run polling instead.
; Expected: s1 > 0 (handler ran), IRQ takes == returns, timer STATUS toggles

LUI  t0, 0x100          ; IRQ controller
ADDI t1, x0, 52         ; handler byte address (see label below)
SW   t1, 32(t0)         ; VECTOR[0]
LUI  t2, 0x80000
ADDI t2, t2, 1          ; global enable | source 0
SW   t2, 4(t0)
LUI  t2, 0x101          ; TIMER0
ADDI t3, x0, 3          ; compare = 3
SW   t3, 4(t2)
ADDI t3, x0, 7          ; run | periodic | irq-enable
SW   t3, 8(t2)
loop:
ADDI s0, s0, 1
BEQ  x0, x0, loop
handler:                ; byte offset 52 in this program
ADDI s1, s1, 1
LW   t4, 12(t2)         ; STATUS
SW   t4, 12(t2)         ; W1C the match flag
SW   x0, 20(t0)         ; IRQ.RET -> restore saved PC
BEQ  x0, x0, loop
