; === Timer interrupt (AArch64, single-cycle family) ===
; Arms TIMER0 for a periodic interrupt, installs the handler in VECTOR[0],
; and counts handler entries in X9. After the 6th interrupt the handler stops
; the timer, so the run settles instead of spinning forever. Return is a
; single store to IRQ.RET, so no CALL/RET is required.
; Supported by: single_cycle and configurable (the models whose fetch takes a
; precise interrupt). Other models run polling instead.
; The vector is a byte address, so it is the handler's hardcoded offset (76,
; one 4-byte instruction past the 72-byte loop branch).
; Expected: X9 = 6, IRQ takes == returns == 6, timer stopped (CTRL = 0)

MOVZ X1, 0x100000       ; IRQ controller
ADD  X3, X1, #32
MOVZ X4, 76             ; handler byte address
STR  X4, [X3, #0]       ; VECTOR[0]
ADD  X3, X1, #4
MOVZ X4, 0x80000000
ADD  X4, X4, #1         ; global enable | source 0
STR  X4, [X3, #0]

MOVZ X2, 0x100000       ; TIMER0
ADD  X2, X2, #0x1000
ADD  X3, X2, #4
MOVZ X5, 3              ; compare = 3
STR  X5, [X3, #0]
ADD  X3, X2, #8
MOVZ X5, 7              ; run | periodic | irq-enable
STR  X5, [X3, #0]

MOVZ X6, 1              ; architectural marker (observable after settling)
loop:
NOP                     ; a taken branch every cycle would block the IRQ
B    loop

handler:                ; byte offset 76 in this program
ADD  X9, X9, #1
ADD  X3, X2, #12
LDR  X10, [X3, #0]      ; STATUS
STR  X10, [X3, #0]      ; W1C the match flag
MOVZ X11, 6
CMP  X9, X11
B.NE keep_going
ADD  X3, X2, #8
STR  XZR, [X3, #0]      ; 6th interrupt: stop the timer
keep_going:
ADD  X3, X1, #20
STR  XZR, [X3, #0]      ; IRQ.RET -> restore saved PC
B    loop