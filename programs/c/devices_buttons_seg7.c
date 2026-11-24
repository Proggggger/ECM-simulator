// devices_buttons_seg7: mirror the held button mask onto SEG7 DIGITS[0].
// Open the Buttons window, scrub to a cycle, then click buttons - the press
// is scripted at that cycle and the run is replayed. The poll is bounded so
// the trace still settles. Return value: the final button mask.
// Targets: riscv, rv32e, rv32im, rv32em, arm, x86 (single_cycle, multicycle, configurable, pipeline).
// Devices: 0x00104000 (BUTTONS), 0x00105000 (SEG7).
int main() {
    int i;
    for (i = 0; i < 40; i = i + 1) {
        poke(0x00105000, peek(0x00104000));
    }
    return peek(0x00104000);
}
