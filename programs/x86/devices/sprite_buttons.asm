; === Display: button-driven sprite (IA-32) ===
; Draws an 8x8 solid tile as OAM sprite 0 and moves it with BUTTONS 0..3
; (0 left, 1 right, 2 up, 3 down). Holding a button repeats the move once per
; poll; the delay loop keeps it controllable. Open the Buttons window and hold
; a pad (or the matching arrow key) to steer.
; Best viewed with: Unlimited (live window) or a 2,000-cycle explicit run
; Expected: OAM[0] = X, Y, tile 0, ATTR 8; X follows buttons 0/1 in 0..120,
;           Y follows buttons 2/3 in 0..88

MOV EDX, 0x107000      ; DISPLAY
MOV EAX, 1
MOV [EDX], EAX         ; CTRL: enable
MOV EBP, 0x107104      ; PALETTE[1]
MOV EAX, 0x00FFE066
MOV [EBP], EAX

MOV EBX, 0x107800      ; OAM base
MOV ESI, 56            ; sprite X
MOV EDI, 44            ; sprite Y
MOV [EBX], ESI
MOV [EBX+4], EDI
MOV EAX, 0
MOV [EBX+8], EAX       ; TILE 0
MOV EAX, 8
MOV [EBX+12], EAX      ; ATTR: enabled

MOV EDX, 0x118000      ; PATTERN memory
MOV EAX, 0x11111111    ; solid 8-pixel row
MOV EBP, 8
pat:
MOV [EDX], EAX
ADD EDX, 4
SUB EBP, 1
JNZ pat

MOV ECX, 0x104000      ; BUTTONS
loop:
MOV EDX, [ECX]         ; held mask
MOV EAX, EDX
AND EAX, 1
JZ L1
SUB ESI, 2
CMP ESI, 0
JGE L1
MOV ESI, 0
L1:
MOV EAX, EDX
AND EAX, 2
JZ L2
ADD ESI, 2
MOV EAX, 120           ; 128 - 8
CMP EAX, ESI
JGE L2
MOV ESI, EAX
L2:
MOV EAX, EDX
AND EAX, 4
JZ L3
SUB EDI, 2
CMP EDI, 0
JGE L3
MOV EDI, 0
L3:
MOV EAX, EDX
AND EAX, 8
JZ L4
ADD EDI, 2
MOV EAX, 88            ; 96 - 8
CMP EAX, EDI
JGE L4
MOV EDI, EAX
L4:
MOV [EBX], ESI         ; OAM[0].X
MOV [EBX+4], EDI       ; OAM[0].Y
MOV EAX, 40            ; poll delay, so held buttons step instead of fly
delay:
SUB EAX, 1
JNZ delay
JMP loop