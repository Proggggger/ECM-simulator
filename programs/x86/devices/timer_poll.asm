; === Timer polling (IA-32) ===
; Arms TIMER0 as a periodic timer and counts six match events in EDI, clearing
; each one with a W1C store to STATUS and stopping the timer after the sixth.
; IA-32 uses the variable-length X86Fetch, which has no interrupt ports, so the
; simulator takes no precise interrupts on x86; this demo polls the same
; registers the ARM/RISC-V timer_irq demos use.
; Best viewed with: any model
; Expected: EDI = 6, timer stopped (CTRL = 0), no IRQ taken

MOV ECX, 0x101000      ; TIMER0
MOV EAX, 3             ; compare = 3
MOV [ECX+4], EAX
MOV EAX, 7             ; run | periodic | irq-enable (irq ignored here)
MOV [ECX+8], EAX

MOV EDI, 0             ; handler-entry counter
loop:
MOV EAX, [ECX+12]      ; STATUS
AND EAX, 1             ; match flag
JZ loop
MOV [ECX+12], EAX      ; W1C the match flag
ADD EDI, 1
CMP EDI, 6
JNE loop
MOV EAX, 0
MOV [ECX+8], EAX       ; 6th match: stop the timer

done:
JMP done