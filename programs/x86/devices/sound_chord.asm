; === Sound: three-channel chord (IA-32) ===
; Enables the sound block and gates a C-major chord (C5/E5/G5) on channels 0..2.
; Audio is presentation-only: the browser synthesizes square waves from these
; registers while the trace is playing (press Play with the Sound window open).
; The gate never expires (duration 0), so the final state is a steady chord.
; Best viewed with: any model
; Expected: master = 0x11 (enable, volume 8), channels 0..2 gate on,
;           periods 1912 / 1517 / 1276 (~523 / 659 / 784 Hz)

MOV ECX, 0x106000      ; SOUND
MOV EAX, 17            ; enable | volume 8 (bits 1..4)
MOV [ECX], EAX         ; MASTER

MOV EAX, 1912          ; C5 ~523 Hz
MOV [ECX+16], EAX      ; ch0 PERIOD
MOV EAX, 8
MOV [ECX+20], EAX      ; ch0 VOLUME
MOV EAX, 16
MOV [ECX+24], EAX      ; ch0 CTRL: gate on

MOV EAX, 1517          ; E5 ~659 Hz
MOV [ECX+32], EAX      ; ch1 PERIOD
MOV EAX, 8
MOV [ECX+36], EAX      ; ch1 VOLUME
MOV EAX, 16
MOV [ECX+40], EAX      ; ch1 CTRL: gate on

MOV EAX, 1276          ; G5 ~784 Hz
MOV [ECX+48], EAX      ; ch2 PERIOD
MOV EAX, 8
MOV [ECX+52], EAX      ; ch2 VOLUME
MOV EAX, 16
MOV [ECX+56], EAX      ; ch2 CTRL: gate on

done:
NOP
JMP done