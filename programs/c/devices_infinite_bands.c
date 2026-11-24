// devices_infinite_bands: eight bands recoloured forever.
// Paints 96 rows (8 bands of 12) while re-rolling each band's palette entry,
// then keeps recolouring palette[1..8]; the framebuffer itself never changes.
// Colours drift with an additive step (no multiply: ARM/x86 emit an additive
// __mul, so a large multiplier would effectively hang). Run with Unlimited -
// the program never settles and compiled code fills the frame slowly.
// Expected: bands appear top-down, each changing colour as it is drawn.
// Targets: riscv, rv32e, rv32im, rv32em, arm, x86 (single_cycle, multicycle, configurable, pipeline).
// Devices: 0x00107000 (DISPLAY palette), 0x00110000 (FRAMEBUFFER 0).
int main() {
    int band;
    int row;
    int i;
    int w;
    int x = 0x123456;
    int fb = 0x00110000;
    int pal = 0x00107104;
    w = 0x01010101;
    for (band = 0; band < 8; band = band + 1) {
        for (row = 0; row < 12; row = row + 1) {
            x = (x + 40503) & 0xFFFFFF;
            poke(pal, x | 0x404040);
            for (i = 0; i < 32; i = i + 1) {
                poke(fb, w);
                fb = fb + 4;
            }
        }
        pal = pal + 4;
        w = w + 0x01010101;
    }
    while (1) {
        pal = 0x00107104;
        for (band = 0; band < 8; band = band + 1) {
            x = (x + 40503) & 0xFFFFFF;
            poke(pal, x | 0x404040);
            pal = pal + 4;
        }
    }
    return 0;
}
