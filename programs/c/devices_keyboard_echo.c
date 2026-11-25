// devices_keyboard_echo: PEEK/ACK the keyboard FIFO, show a key on SEG7.
// Click the Keyboard window's capture area, then type; the key is scripted at
// the scrubbed cycle and the run is replayed. Reads are pure - only the store
// to ACK pops the FIFO. Every key is echoed: the loop re-arms after each ACK.
// Expected: DIGITS[1] = key & 15, DIGITS[2] = key / 16.
// Targets: riscv, rv32e, rv32im, rv32em, arm, x86 (single_cycle, multicycle, configurable, pipeline).
// Devices: 0x00103000 (KEYBOARD), 0x00105000 (SEG7).
int main() {
    int key;
    while (1) {
        if (peek(0x00103000) & 1) {
            key = peek(0x00103004);
            poke(0x00103008, 0);                // ACK: pop the oldest key
            poke(0x00105004, key & 15);         // DIGITS[1] = low nibble
            poke(0x00105008, (key / 16) & 15);  // DIGITS[2] = high nibble
        }
    }
    return 0;
}
