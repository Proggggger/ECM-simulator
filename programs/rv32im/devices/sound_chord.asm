; === Sound: three-channel chord ===
; Profile: RV32IM - M extension available; this demo uses base instructions.
; Enables the sound block and gates a C-major chord (C5/E5/G5) on channels 0..2. Audio is
; presentation-only: the browser synthesizes square waves from these registers
; while the trace is playing (press Play with the Sound window open). The gate
; never expires (duration 0), so the final state is a steady chord.
; Best viewed with: any model
; Expected: master = 0x11 (enable, volume 8), channels 0..2 gate on,
;           periods 1912 / 1517 / 1276 (~523 / 659 / 784 Hz)

LUI  t0, 0x106          ; 0x0010_6000 = SOUND
ADDI t1, x0, 17         ; enable | volume 8 (bits 1..4)
SW   t1, 0(t0)          ; MASTER

ADDI t2, x0, 1912       ; C5 ~523 Hz
SW   t2, 16(t0)         ; ch0 PERIOD
ADDI t2, x0, 8
SW   t2, 20(t0)         ; ch0 VOLUME
ADDI t2, x0, 16
SW   t2, 24(t0)         ; ch0 CTRL: gate on

ADDI t2, x0, 1517       ; E5 ~659 Hz
SW   t2, 32(t0)         ; ch1 PERIOD
ADDI t2, x0, 8
SW   t2, 36(t0)         ; ch1 VOLUME
ADDI t2, x0, 16
SW   t2, 40(t0)         ; ch1 CTRL: gate on

ADDI t2, x0, 1276       ; G5 ~784 Hz
SW   t2, 48(t0)         ; ch2 PERIOD
ADDI t2, x0, 8
SW   t2, 52(t0)         ; ch2 VOLUME
ADDI t2, x0, 16
SW   t2, 56(t0)         ; ch2 CTRL: gate on

done:
NOP
BEQ  x0, x0, done
