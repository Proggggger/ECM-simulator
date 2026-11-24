// devices_seg7_counter: count 0..15 on the SEG7 indicator through poke().
// Open any device window in the simulator before Run - that enables the
// memory-mapped I/O bus. Expected: SEG7 DIGITS[0] = 15, return value 16.
// Targets: riscv, rv32e, rv32im, rv32em, arm, x86 (single_cycle, multicycle, configurable, pipeline).
// Device: 0x00105000 (SEG7).
int main() {
    int i;
    for (i = 0; i < 16; i = i + 1) {
        poke(0x00105000, i);
    }
    return i;
}
