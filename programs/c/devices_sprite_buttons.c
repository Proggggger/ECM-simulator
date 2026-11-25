// devices_sprite_buttons: move an OAM sprite with BUTTONS 0..3.
// Button 0/1 moves the sprite left/right, 2/3 up/down, clamped to the screen.
// Open the Buttons window and hold a pad (or an arrow key); the poll repeats.
// Expected: OAM[0] = X, Y, tile 0, ATTR 8, tracking the held buttons.
// Targets: riscv, rv32e, rv32im, rv32em, arm, x86 (single_cycle, multicycle, configurable, pipeline).
// Devices: 0x00107000 (DISPLAY), 0x00107800 (OAM), 0x00118000 (PATTERN), 0x00104000 (BUTTONS).
int main() {
    int x = 56;
    int y = 44;
    int i;
    int mask;
    poke(0x00107000, 1);            // CTRL: enable
    poke(0x00107104, 0x00FFE066);   // palette[1]
    poke(0x00107800, x);            // OAM[0].X
    poke(0x00107804, y);            // OAM[0].Y
    poke(0x00107808, 0);            // OAM[0].TILE
    poke(0x0010780C, 8);            // OAM[0].ATTR: enabled
    for (i = 0; i < 8; i = i + 1) {
        poke(0x00118000 + i * 4, 0x11111111);   // solid 8-pixel tile row
    }
    while (1) {
        mask = peek(0x00104000);
        if (mask & 1) { x = x - 2; if (x < 0) x = 0; }
        if (mask & 2) { x = x + 2; if (x > 120) x = 120; }
        if (mask & 4) { y = y - 2; if (y < 0) y = 0; }
        if (mask & 8) { y = y + 2; if (y > 88) y = 88; }
        poke(0x00107800, x);
        poke(0x00107804, y);
        for (i = 0; i < 40; i = i + 1) {
        }
    }
    return 0;
}
