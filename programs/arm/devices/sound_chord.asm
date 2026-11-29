; === Sound: three-channel chord (AArch64) ===
; Enables the sound block and gates a C-major chord (C5/E5/G5) on channels 0..2.
; Audio is presentation-only: the browser synthesizes square waves from these
; registers while the trace is playing (press Play with the Sound window open).
; The gate never expires (duration 0), so the final state is a steady chord.
; The 64-bit STR form only encodes 8-byte-aligned offsets, so the volume
; registers (+20/+36/+52) go through computed addresses in X2.
; Best viewed with: any model
; Expected: master = 0x11 (enable, volume 8), channels 0..2 gate on,
;           periods 1912 / 1517 / 1276 (~523 / 659 / 784 Hz)

MOVZ X0, 0x100000
ADD  X0, X0, #0x6000    ; 0x0010_6000 = SOUND
MOVZ X1, 17             ; enable | volume 8 (bits 1..4)
STR  X1, [X0, #0]       ; MASTER

MOVZ X1, 1912           ; C5 ~523 Hz
STR  X1, [X0, #16]      ; ch0 PERIOD
MOVZ X1, 1517           ; E5 ~659 Hz
STR  X1, [X0, #32]      ; ch1 PERIOD
MOVZ X1, 1276           ; G5 ~784 Hz
STR  X1, [X0, #48]      ; ch2 PERIOD

MOVZ X1, 8
ADD  X2, X0, #20
STR  X1, [X2, #0]       ; ch0 VOLUME
ADD  X2, X0, #36
STR  X1, [X2, #0]       ; ch1 VOLUME
ADD  X2, X0, #52
STR  X1, [X2, #0]       ; ch2 VOLUME

MOVZ X1, 16
STR  X1, [X0, #24]      ; ch0 CTRL: gate on
STR  X1, [X0, #40]      ; ch1 CTRL: gate on
STR  X1, [X0, #56]      ; ch2 CTRL: gate on

done:
NOP
B    done