// devices_display_bands: palette + three colour bands on the 128x96 display.
// Pokes palette entries 1..3, then fills 96 framebuffer words (one row per
// colour; 32 words = 128 pixels per row). Run with the Display window open.
// The naive stack-machine codegen needs ~3k cycles on ARM/x86, so run with
// auto cycles (the default) rather than a small explicit count.
// Expected: teal, amber and rose rows; return value 3.
// Targets: riscv, rv32e, rv32im, rv32em, arm, x86 (single_cycle, multicycle, configurable, pipeline).
// Devices: 0x00107000 (DISPLAY), 0x00110000 (FRAMEBUFFER 0).
int main() {
    int i;
    poke(0x00107104, 0x002DD4BF);       // palette[1] teal
    poke(0x00107108, 0x00FBBF24);       // palette[2] amber
    poke(0x0010710C, 0x00FB7185);       // palette[3] rose
    for (i = 0; i < 128; i = i + 4) {
        poke(0x00110000 + i, 0x01010101);
    }
    for (i = 0; i < 128; i = i + 4) {
        poke(0x00110080 + i, 0x02020202);
    }
    for (i = 0; i < 128; i = i + 4) {
        poke(0x00110100 + i, 0x03030303);
    }
    return 3;
}
