/* Memory-mapped devices: one floating window per device.
 *
 * The windows are pure views over `cycleData[i].dmem.devices` (the snapshot
 * the MMIO bus emits each cycle). Opening any window opts the next run into
 * the device bus; keyboard/button input is appended to a script and the whole
 * program is re-simulated, so every scrub position stays replayable. A live
 * (Unlimited) session cannot replay, so its input goes to the running CPU via
 * `/live/event` and lands on the next cycle instead of restarting the run.
 *
 * The framebuffer, palette, and sprite patterns arrive as per-cycle deltas;
 * `syncFrame` replays them into typed arrays so scrubbing forward is O(1)
 * per cycle and jumping backwards only re-walks from the reset state.
 */
(function () {
    'use strict';

    const DEVICES = ['display', 'seg7', 'keyboard', 'buttons', 'timers',
                     'sound', 'irq'];
    const SOURCE_NAMES = ['TIMER0', 'TIMER1', 'KEYBOARD', 'BUTTONS',
                          'DISPLAY', 'SOUND'];
    const FB_WORDS = 128 * 96 / 4;
    const PATTERN_WORDS = 2048;
    const TEXT_COLS = 16;
    const TEXT_ROWS = 12;
    const TEXT_CELLS = TEXT_COLS * TEXT_ROWS;

    const launcher = document.getElementById('device-launcher');
    const btnDevices = document.getElementById('btn-devices');
    const resetInputsBtn = document.getElementById('btn-device-reset-inputs');
    const timerCommitsChk = document.getElementById('device-timer-commits');

    const wins = {};            // name -> window element
    const bodies = {};          // name -> body element
    const built = {};           // name -> 'devices' | 'empty' (current content)
    const openSet = new Set();
    let zTop = 240;
    let lastFocused = null;
    let inputEvents = [];       // [{at:{cycle}, keyboard|buttons}, ...]
    let rerunTimer = null;
    let rerunInFlight = false;
    let rerunQueued = false;
    let liveQueue = [];         // input waiting to be posted to the live CPU
    let liveFlushTimer = null;
    // Buttons are momentary: the pads are only pressed while held. In a live
    // session the full mask goes to the running CPU; in a fixed trace a click
    // scripts a short pulse instead.
    let pendingButtonMask = null;   // live session: last full mask we asked for
    let pendingRelease = 0;         // live bits whose release waits for a tick
    let heldByPointer = 0;
    let heldByKey = 0;
    let liveReleaseTimer = null;
    let lastButtonPressAt = 0;
    const BUTTON_PULSE = 64;        // trace mode: pulse width in cycles
    const INPUT_TAIL = 64;          // room left after input stamped at the trace end
    // Live ticks are 200 ms apart; a quicker tap would be stamped at the same
    // cycle as its press and never seen by the program.
    const BUTTON_MIN_HOLD_MS = 260;
    let lastProgramText = null;  // clears scripted input when the program changes

    function inLiveSession() {
        return typeof liveSession !== 'undefined' && !!liveSession;
    }

    // ── framebuffer / IRQ replay caches ─────────────────────────────
    const frame = {
        applied: -1,
        fb: [new Uint32Array(FB_WORDS), new Uint32Array(FB_WORDS)],
        pal: new Uint32Array(256),
        pat: new Uint32Array(PATTERN_WORDS),
        text: new Uint32Array(TEXT_CELLS),
    };
    const irqLog = { applied: -1, takes: null, lines: [] };

    function devState(state) {
        return state && state.dmem && state.dmem.devices;
    }

    function hex(v, n) {
        return '0x' + ((v >>> 0).toString(16).padStart(n || 8, '0')).toUpperCase();
    }

    // ── window management ───────────────────────────────────────────
    DEVICES.forEach((name) => {
        const win = document.getElementById('devwin-' + name);
        if (!win) return;
        wins[name] = win;
        bodies[name] = win.querySelector('[data-body]');
        win.addEventListener('pointerdown', () => bringFront(name));
        win.querySelector('[data-close]').addEventListener('click', () => closeWin(name));
        const header = win.querySelector('[data-drag]');
        header.addEventListener('pointerdown', (e) => startDrag(name, e));
        bodies[name].addEventListener('click', (e) => onBodyClick(name, e));
        bodies[name].addEventListener('pointerdown', (e) => onBodyDown(name, e));
        bodies[name].addEventListener('keydown', (e) => onBodyKey(name, e, true));
        bodies[name].addEventListener('keyup', (e) => onBodyKey(name, e, false));
    });

    function bringFront(name) {
        lastFocused = name;
        const win = wins[name];
        if (win) win.style.zIndex = String(++zTop);
        if (name === 'buttons') focusPads();
    }

    // The Buttons window maps keys while it is the selected window, so its pad
    // area takes focus whenever the window is raised or opened.
    function focusPads() {
        if (!bodies.buttons) return;
        const pads = bodies.buttons.querySelector('[data-f="pads"]');
        if (pads) pads.focus({preventScroll: true});
    }

    function clampWindow(win) {
        const r = win.getBoundingClientRect();
        const maxX = Math.max(4, window.innerWidth - r.width - 6);
        const maxY = Math.max(4, window.innerHeight - r.height - 6);
        const x = Math.min(maxX, Math.max(4, r.left));
        const y = Math.min(maxY, Math.max(4, r.top));
        win.style.left = x + 'px';
        win.style.top = y + 'px';
        win.style.right = 'auto';
        win.style.bottom = 'auto';
    }

    function openWin(name) {
        const win = wins[name];
        if (!win) return;
        win.classList.add('open');
        openSet.add(name);
        bringFront(name);
        clampWindow(win);
        ensureContent(name);
        if (name === 'buttons') focusPads();
        syncLauncher();
        // First device window of a session: existing traces lack device state.
        if (cycleData && cycleData.length && !devState(cycleData[0])) {
            requestRerun(cycleData.length - 1);
        } else if (cycleData && cycleData.length) {
            render(cycleData[Math.min(currentCycle, cycleData.length - 1)],
                   currentCycle);
        }
    }

    function closeWin(name) {
        const win = wins[name];
        if (!win) return;
        win.classList.remove('open');
        openSet.delete(name);
        if (lastFocused === name) lastFocused = null;
        syncLauncher();
        if (name === 'sound') stopChannel();
    }

    function toggleWin(name) {
        if (openSet.has(name)) closeWin(name); else openWin(name);
    }

    function syncLauncher() {
        if (!launcher) return;
        launcher.querySelectorAll('[data-device]').forEach((btn) => {
            btn.classList.toggle('is-open', openSet.has(btn.dataset.device));
        });
    }

    btnDevices.addEventListener('click', (e) => {
        e.stopPropagation();
        launcher.hidden = !launcher.hidden;
        if (!launcher.hidden) syncLauncher();
    });
    document.addEventListener('pointerdown', (e) => {
        if (launcher.hidden) return;
        if (e.target.closest('#device-launcher, #btn-devices')) return;
        launcher.hidden = true;
    });
    launcher.querySelectorAll('[data-device]').forEach((btn) => {
        btn.addEventListener('click', () => toggleWin(btn.dataset.device));
    });

    // Drag by the header; switches from the template's left/top to explicit
    // pixels so the window tracks the pointer (resizing is native CSS).
    let drag = null;
    function startDrag(name, e) {
        if (e.button !== 0 || e.target.closest('button, input, label')) return;
        const win = wins[name];
        const r = win.getBoundingClientRect();
        win.style.left = r.left + 'px';
        win.style.top = r.top + 'px';
        win.style.right = 'auto';
        win.style.bottom = 'auto';
        drag = { win, dx: e.clientX - r.left, dy: e.clientY - r.top };
        document.body.classList.add('device-dragging');
        e.preventDefault();
    }
    document.addEventListener('pointermove', (e) => {
        if (!drag) return;
        const r = drag.win.getBoundingClientRect();
        const maxX = Math.max(4, window.innerWidth - r.width - 4);
        const maxY = Math.max(4, window.innerHeight - r.height - 4);
        drag.win.style.left = Math.min(maxX, Math.max(4, e.clientX - drag.dx)) + 'px';
        drag.win.style.top = Math.min(maxY, Math.max(4, e.clientY - drag.dy)) + 'px';
    });
    document.addEventListener('pointerup', () => {
        releasePads('pointer');
        if (!drag) return;
        drag = null;
        document.body.classList.remove('device-dragging');
    });
    document.addEventListener('pointercancel', () => releasePads('pointer'));
    window.addEventListener('blur', () => { releasePads('pointer'); releasePads('key'); });
    // A key may be released after focus left the Buttons window; clearing a
    // still-held key bit is always safe, so catch it at the document level.
    document.addEventListener('keyup', (e) => {
        if (!heldByKey) return;
        const bit = buttonForKey(e.key);
        if (bit !== undefined) releasePad(1 << bit, 'key');
    });

    // ── run integration ─────────────────────────────────────────────
    function requestSpec() {
        if (!openSet.size) return null;
        // Cycle-indexed input is only meaningful for the program it was
        // recorded against: drop it when the editor text changes. In C mode
        // the identity is the C source, not the assembly compiled from it.
        const text = (window.CompilerTab && CompilerTab.sourceIdentity)
            ? CompilerTab.sourceIdentity()
            : (typeof progInput !== 'undefined' && progInput ? progInput.value : null);
        if (text !== null) {
            if (lastProgramText !== null && text !== lastProgramText) {
                inputEvents = [];
                pendingButtonMask = null;
                pendingRelease = 0;
                heldByPointer = 0;
                heldByKey = 0;
            }
            lastProgramText = text;
        }
        return {
            enabled: true,
            script: inputEvents.slice(),
            timer_clock: timerCommitsChk && timerCommitsChk.checked ? 'commits' : 'cycles',
        };
    }

    function requestRerun(atCycle) {
        if (rerunInFlight) { rerunQueued = (atCycle === undefined) ? 'cycle' : atCycle; return; }
        if (!cycleData || !cycleData.length || typeof runSimulation !== 'function') return;
        rerunInFlight = true;
        // 'end' is resolved by runSimulation once the new trace length is
        // known; a number is the exact cycle to land on; undefined keeps the
        // current position. A PLAIN Run leaves this alone so the scrubber
        // starts at cycle 0 and Prev/Next step normally.
        restoreCycleAfterRun = (atCycle === 'end') ? 'end'
            : ((typeof atCycle === 'number') ? atCycle : currentCycle);
        Promise.resolve()
            .then(() => runSimulation())
            .finally(() => {
                rerunInFlight = false;
                if (rerunQueued) {
                    const queued = rerunQueued;
                    rerunQueued = false;
                    requestRerun(queued === 'cycle' ? undefined : queued);
                }
            });
    }

    function queueEvent(payload, landAt) {
        if (typeof currentCycle !== 'number') return;
        if (inLiveSession()) {
            // A live trace cannot be replayed: post the input to the running
            // CPU so it lands on the next cycle. Coalesce bursts (key repeat,
            // button toggles) into one request.
            liveQueue.push(payload);
            if (currentCycle < cycleData.length - 1) {
                displayCycle(cycleData.length - 1);   // input acts at the head
            }
            if (liveFlushTimer) clearTimeout(liveFlushTimer);
            liveFlushTimer = setTimeout(flushLiveEvents, 30);
            return;
        }
        // Live windows are buffer-relative; the script wants the absolute clock.
        inputEvents.push({ at: { cycle: scriptCycle() }, ...payload });
        if (inputEvents.length > 400) inputEvents = inputEvents.slice(-400);
        if (rerunTimer) clearTimeout(rerunTimer);
        rerunTimer = setTimeout(() => {
            rerunTimer = null;
            requestRerun(landAt === undefined ? 'end' : landAt);
        }, 70);
    }

    function flushLiveEvents() {
        liveFlushTimer = null;
        const events = liveQueue;
        liveQueue = [];
        if (!events.length || !inLiveSession()) return;
        const sid = liveSession;
        fetch(`${API}/live/event`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ session: sid, events }),
        }).then((res) => res.json()).then((data) => {
            if (data && data.error) {
                console.warn('Live input rejected:', data.error);
                stopLiveSession();
            }
        }).catch((err) => {
            console.warn('Live input failed:', err);
            stopLiveSession();
        });
    }

    resetInputsBtn.addEventListener('click', () => {
        inputEvents = [];
        pendingButtonMask = null;
        pendingRelease = 0;
        heldByPointer = 0;
        heldByKey = 0;
        if (inLiveSession()) {
            // The session already consumed past input; just release held keys.
            if (liveReleaseTimer) { clearTimeout(liveReleaseTimer); liveReleaseTimer = null; }
            liveQueue = [];
            queueEvent({ buttons: { mask: 0 } });
            return;
        }
        requestRerun();
    });

    function onRun(data) {
        frame.applied = -1;
        frame.fb[0].fill(0);
        frame.fb[1].fill(0);
        frame.pal.fill(0);
        frame.pat.fill(0);
        frame.text.fill(0);
        irqLog.applied = -1;
        irqLog.takes = null;
        irqLog.lines = [];
        liveQueue = [];
        if (liveFlushTimer) { clearTimeout(liveFlushTimer); liveFlushTimer = null; }
        if (liveReleaseTimer) { clearTimeout(liveReleaseTimer); liveReleaseTimer = null; }
        pendingButtonMask = null;
        pendingRelease = 0;
        heldByPointer = 0;
        heldByKey = 0;
        lastButtonPressAt = 0;
        // Events beyond the new trace can never fire; drop them so they do
        // not hold the run open (has_pending) after a shorter program. A live
        // session has no final trace yet, so keep every queued event. Button
        // releases are clamped instead of dropped: a pulse whose tail falls
        // past the end must still end with the pad released.
        if (data && data.cycles && !data.live) {
            const last = data.cycles.length - 1;
            inputEvents = inputEvents
                .filter((ev) => ev.at.cycle <= last || ev.buttons)
                .map((ev) => (ev.at.cycle > last && ev.buttons)
                    ? {...ev, at: {cycle: last}} : ev);
        }
    }

    // The live player keeps only the most recent cycles; the replay caches are
    // index-based, so shift them when the oldest entries are dropped.
    function onWindowSlide(dropped) {
        if (!dropped) return;
        frame.applied = frame.applied >= dropped ? frame.applied - dropped : -1;
        if (frame.applied < 0) {
            frame.fb[0].fill(0);
            frame.fb[1].fill(0);
            frame.pal.fill(0);
            frame.pat.fill(0);
            frame.text.fill(0);
        }
        irqLog.applied = irqLog.applied >= dropped ? irqLog.applied - dropped : -1;
        if (irqLog.applied < 0) {
            irqLog.takes = null;
            irqLog.lines = [];
        }
    }

    // ── content construction ────────────────────────────────────────
    const SEG_PATTERNS = {
        0: 'abcdef', 1: 'bc', 2: 'abged', 3: 'abgcd', 4: 'fgbc',
        5: 'afgcd', 6: 'afgecd', 7: 'abc', 8: 'abcdefg', 9: 'abfgcd',
        10: 'abcefg', 11: 'cdefg', 12: 'adef', 13: 'bcdeg', 14: 'adefg',
        15: 'aefg',
    };

    function ensureContent(name) {
        if (!openSet.has(name)) return;
        const state = cycleData && cycleData.length
            ? cycleData[Math.min(currentCycle, cycleData.length - 1)] : null;
        const dev = devState(state);
        const mode = dev ? 'devices' : 'empty';
        if (built[name] === mode) return;
        built[name] = mode;
        const body = bodies[name];
        if (!body) return;
        if (!dev) {
            body.innerHTML = '<div class="device-window__empty">'
                + '<span>This run has no device state.</span>'
                + '<button class="btn btn--sm" data-action="rerun">Enable devices &amp; rerun</button>'
                + '</div>';
            return;
        }
        ({ display: buildDisplay, seg7: buildSeg7, keyboard: buildKeyboard,
           buttons: buildButtons, timers: buildTimers, sound: buildSound,
           irq: buildIrq })[name](body);
        if (name === 'buttons') focusPads();
    }

    function buildDisplay(body) {
        body.innerHTML =
            '<canvas class="dev-display-canvas" width="128" height="96"></canvas>'
            + '<div class="devrow"><span class="devrow__k">Frame</span><span class="devrow__v" data-f="frame">0</span></div>'
            + '<div class="devrow"><span class="devrow__k">Framebuffer</span><span class="devrow__v" data-f="fb">0</span></div>'
            + '<div class="devrow"><span class="devrow__k">Mode</span><span class="devrow__v" data-f="mode">GRAPHICS</span></div>'
            + '<div class="devrow"><span class="devrow__k">Text cursor</span><span class="devrow__v" data-f="cursor">0, 0</span></div>'
            + '<div class="devrow"><span class="devrow__k">Scroll</span><span class="devrow__v" data-f="scroll">0, 0</span></div>'
            + '<div class="devrow"><span class="devrow__k">Sprites</span><span class="devrow__v" data-f="sprites">0</span></div>'
            + '<div class="devrow"><span class="devrow__k">Vblank</span><span class="devrow__v" data-f="vblank">0</span></div>'
            + '<div class="section-title">Palette 0-15</div>'
            + '<div class="dev-palette" data-f="palette"></div>'
            + '<div class="device-window__hint">FB0 at 0x0011_0000, 128x96, 8 bpp. CTRL bit 3 shows the 16x12 text layer (buffer at 0x0011_7000, cell = char | fg &lt;&lt; 8 | bg &lt;&lt; 12). OAM + pattern sprites are composited here, client-side.</div>';
        const strip = body.querySelector('[data-f="palette"]');
        for (let i = 0; i < 16; i++) strip.appendChild(document.createElement('span'));

        // 0x00RRGGBB -> little-endian RGBA, cached per palette index.
        body._rgba = new Uint32Array(256);
    }

    function buildSeg7(body) {
        let html = '<div class="dev-seg7">';
        for (let i = 0; i < 8; i++) {
            html += '<div class="seg7-digit" data-digit="' + i + '">'
                + '<svg viewBox="0 0 40 64">'
                + '<line class="seg7-seg" data-seg="a" x1="8" y1="5" x2="32" y2="5"></line>'
                + '<line class="seg7-seg" data-seg="b" x1="33" y1="7" x2="33" y2="29"></line>'
                + '<line class="seg7-seg" data-seg="c" x1="33" y1="35" x2="33" y2="57"></line>'
                + '<line class="seg7-seg" data-seg="d" x1="8" y1="59" x2="32" y2="59"></line>'
                + '<line class="seg7-seg" data-seg="e" x1="7" y1="35" x2="7" y2="57"></line>'
                + '<line class="seg7-seg" data-seg="f" x1="7" y1="7" x2="7" y2="29"></line>'
                + '<line class="seg7-seg" data-seg="g" x1="8" y1="32" x2="32" y2="32"></line>'
                + '<circle class="seg7-dp" cx="37" cy="58" r="2.6"></circle>'
                + '</svg><span class="seg7-val" data-val="' + i + '">0</span></div>';
        }
        html += '</div>'
            + '<div class="devrow"><span class="devrow__k">CTRL</span><span class="devrow__v" data-f="ctrl">0x00</span></div>'
            + '<div class="devrow"><span class="devrow__k">Brightness</span><span class="devrow__v" data-f="bright">0</span></div>'
            + '<div class="device-window__hint">DIGITS[0..7] at 0x0010_5000; 5 bits each (4 value bits + decimal point).</div>';
        body.innerHTML = html;
    }

    function buildKeyboard(body) {
        body.innerHTML =
            '<div class="dev-kb-capture" tabindex="0" data-f="capture">click here, then type</div>'
            + '<div class="section-title">Status</div>'
            + '<div class="devrow"><span class="devrow__k">Ready / full</span><span class="devrow__v" data-f="flags">-</span></div>'
            + '<div class="devrow"><span class="devrow__k">Level</span><span class="devrow__v" data-f="level">0</span></div>'
            + '<div class="devrow"><span class="devrow__k">CTRL (irq)</span><span class="devrow__v" data-f="ctrl">0</span></div>'
            + '<div class="section-title">FIFO (PEEK / ACK pops)</div>'
            + '<div class="dev-fifo" data-f="fifo"></div>'
            + '<div class="section-title">Held keys</div>'
            + '<div class="dev-fifo" data-f="held"></div>'
            + '<div class="device-window__hint">Keystrokes are appended to the script at the scrubbed cycle (just before the end when you are parked on the last cycle) and the program is re-simulated; in an Unlimited run they are injected into the running session on the next cycle. Reads are pure; only an ACK store consumes.</div>';
    }

    function buildButtons(body) {
        const pads = [
            ['0', '&larr;', 'Left'], ['1', '&rarr;', 'Right'],
            ['2', '&uarr;', 'Up'], ['3', '&darr;', 'Down'],
            ['4', 'SPC', 'Space'], ['5', 'ENT', 'Enter'],
            ['6', 'Z', 'Z'], ['7', 'X', 'X'],
        ];
        let html = '<div class="dev-buttons" data-f="pads" tabindex="0" role="group"'
            + ' aria-label="Buttons; arrows, Space, Enter, Z, X or 1-8">';
        for (const [i, glyph, key] of pads) {
            html += '<button type="button" class="dev-button" data-button="' + i + '"'
                + ' title="B' + i + ' (' + key + ')" aria-label="Button ' + i + '">'
                + 'B' + i + '<span class="dev-button__key">' + glyph + '</span></button>';
        }
        html += '</div>'
            + '<div class="devrow"><span class="devrow__k">STATE</span><span class="devrow__v" data-f="state">0x00</span></div>'
            + '<div class="devrow"><span class="devrow__k">EDGE (W1C)</span><span class="devrow__v" data-f="edge">0x00</span></div>'
            + '<div class="devrow"><span class="devrow__k">IRQ_MASK</span><span class="devrow__v" data-f="mask">0x00</span></div>'
            + '<div class="device-window__hint">Hold a pad (or a mapped key) while this window is selected. '
            + 'Arrows = B0-B3, Space/Enter = B4/B5, Z/X = B6/B7, digits 1-8 = B0-B7. '
            + 'In an Unlimited run the mask is live; in a fixed trace a click scripts a ' + BUTTON_PULSE
            + '-cycle pulse and the edge latch records the change.</div>';
        body.innerHTML = html;
    }

    function buildTimers(body) {
        let html = '';
        for (const t of ['timer0', 'timer1']) {
            html += '<div class="dev-timer" data-timer="' + t + '">'
                + '<div class="dev-timer__head"><span class="dev-timer__name">' + t.toUpperCase() + '</span>'
                + '<span class="devbits" data-f="' + t + '-flags"></span></div>'
                + '<div class="devrow"><span class="devrow__k">Count</span><span class="devrow__v" data-f="' + t + '-count">0</span></div>'
                + '<div class="devrow"><span class="devrow__k">Compare</span><span class="devrow__v" data-f="' + t + '-compare">0</span></div>'
                + '<div class="dev-progress"><span data-f="' + t + '-bar"></span></div>'
                + '<div class="devrow"><span class="devrow__k">Prescaler</span><span class="devrow__v" data-f="' + t + '-pre">1</span></div>'
                + '</div>';
        }
        html += '<div class="device-window__hint">TIMER0 at 0x0010_1000, TIMER1 at 0x0010_2000. CTRL bit0 run, bit1 periodic, bit2 irq. Use the launcher switch to make timers tick per committed write instead of per cycle.</div>';
        body.innerHTML = html;
    }

    function buildSound(body) {
        let html = '<div class="devrow"><span class="devrow__k">Master</span><span class="devrow__v" data-f="master">0x00</span></div>';
        for (let i = 0; i < 4; i++) {
            html += '<div class="dev-channel" data-ch="' + i + '">'
                + '<div class="dev-channel__head"><span>CH' + i + '</span>'
                + '<span class="devrow__v" data-f="ch' + i + '-state">off</span></div>'
                + '<div class="devrow"><span class="devrow__k">Period</span><span class="devrow__v" data-f="ch' + i + '-period">0</span></div>'
                + '<div class="devrow"><span class="devrow__k">Volume</span><span class="devrow__v" data-f="ch' + i + '-volume">0</span></div>'
                + '<div class="devrow"><span class="devrow__k">Duration left</span><span class="devrow__v" data-f="ch' + i + '-left">0</span></div>'
                + '<div class="dev-meter"><span data-f="ch' + i + '-meter"></span></div>'
                + '</div>';
        }
        html += '<div class="device-window__hint">Register-only generator: the browser synthesizes tones from these words during live playback (Play, not scrubbing). Master bit0 unmutes.</div>';
        body.innerHTML = html;
    }

    function buildIrq(body) {
        let html = '<div class="devrow"><span class="devrow__k">Global enable</span><span class="devrow__v" data-f="global">off</span></div>'
            + '<div class="devrow"><span class="devrow__k">In service</span><span class="devrow__v" data-f="service">none</span></div>'
            + '<div class="devrow"><span class="devrow__k">SAVED_PC</span><span class="devrow__v" data-f="saved">0x00000000</span></div>'
            + '<div class="devrow"><span class="devrow__k">Takes / returns</span><span class="devrow__v" data-f="counts">0 / 0</span></div>'
            + '<div class="section-title">Sources (pending | enabled)</div><div class="dev-irq-src" data-f="sources"></div>'
            + '<div class="section-title">Vectors</div><div class="dev-irq-src" data-f="vectors"></div>'
            + '<div class="section-title">Taken (scrubbed log)</div><div class="dev-log" data-f="log"></div>'
            + '<div class="device-window__hint">IRQ controller at 0x0010_0000. Enable = bit31 global gate + one bit per source; lowest pending source wins; one handler at a time. Return with a store to IRQ.RET (0x14).</div>';
        body.innerHTML = html;
        const src = body.querySelector('[data-f="sources"]');
        SOURCE_NAMES.forEach((name, i) => {
            const n = document.createElement('span');
            n.className = 'dev-src-name';
            n.textContent = i + ' ' + name;
            const bits = document.createElement('span');
            bits.className = 'devbits';
            bits.innerHTML = '<span class="devbit" data-p="' + i + '">P</span>'
                + '<span class="devbit" data-e="' + i + '">E</span>';
            src.appendChild(n);
            src.appendChild(bits);
        });
        const vec = body.querySelector('[data-f="vectors"]');
        for (let i = 0; i < 8; i++) {
            const n = document.createElement('span');
            n.className = 'dev-src-name';
            n.textContent = 'V' + i;
            const v = document.createElement('span');
            v.className = 'devrow__v';
            v.dataset.vec = String(i);
            v.textContent = '0x00000000';
            vec.appendChild(n);
            vec.appendChild(v);
        }
    }

    // ── keyboard / buttons input ────────────────────────────────────
    function mapKey(key) {
        if (key === 'Enter') return 13;
        if (key === 'Backspace') return 8;
        if (key === 'Tab') return 9;
        if (key.length === 1) return key.charCodeAt(0) & 0xFF;
        return null;
    }

    // B0-B3 are left/right/up/down in the sprite demo; the rest are free.
    const BUTTON_ARROWS = {ArrowLeft: 0, ArrowRight: 1, ArrowUp: 2, ArrowDown: 3};

    function buttonForKey(key) {
        if (key === ' ' || key === 'Spacebar') return 4;
        if (key === 'Enter') return 5;
        if (key.length === 1) {
            const ch = key.toLowerCase();
            if (ch >= '1' && ch <= '8') return ch.charCodeAt(0) - 49;
            if (ch === 'z') return 6;
            if (ch === 'x') return 7;
        }
        return BUTTON_ARROWS[key];
    }

    function snapshotButtonMask() {
        const st = cycleData && cycleData.length
            ? devState(cycleData[Math.min(currentCycle, cycleData.length - 1)]) : null;
        return (st && st.buttons ? st.buttons.state : 0) & 0xFF;
    }

    function heldButtonMask() {
        return (heldByPointer | heldByKey) & 0xFF;
    }

    function effectiveButtonMask(snap) {
        if (inLiveSession() && pendingButtonMask != null) return pendingButtonMask & 0xFF;
        return ((snap | 0) | heldButtonMask()) & 0xFF;
    }

    function paintPads() {
        const body = bodies.buttons;
        if (!body) return;
        const mask = effectiveButtonMask(snapshotButtonMask());
        body.querySelectorAll('[data-button]').forEach((el) => {
            el.classList.toggle('on', !!(mask & (1 << Number(el.dataset.button))));
        });
        setField('buttons', 'state', hex(mask, 2));
    }

    function pressPad(bit, source) {
        if (source === 'pointer') heldByPointer |= bit; else heldByKey |= bit;
        if (inLiveSession()) {
            const base = pendingButtonMask != null ? pendingButtonMask : snapshotButtonMask();
            pendingRelease &= ~bit;
            pendingButtonMask = (base | bit) & 0xFF;
            lastButtonPressAt = Date.now();
            queueEvent({ buttons: { mask: pendingButtonMask } });
        } else {
            // A fixed trace cannot hold state across cycles: script a pulse.
            // Pulses replace each other and return to a released mask, so a
            // click never leaves a pad stuck down.
            const abs = scriptCycle();
            // Cycles at or past the trace end never run, so clamp the release
            // too or the pad would stay pressed in the trace's last state.
            const rel = Math.max(abs, Math.min(abs + BUTTON_PULSE, traceEndAbs() - 1));
            inputEvents = inputEvents.filter((ev) => !ev.buttons);
            inputEvents.push({at: {cycle: abs}, buttons: {mask: bit}});
            inputEvents.push({at: {cycle: rel}, buttons: {mask: 0}});
            if (inputEvents.length > 400) inputEvents = inputEvents.slice(-400);
            if (rerunTimer) clearTimeout(rerunTimer);
            rerunTimer = setTimeout(() => {
                rerunTimer = null;
                requestRerun(abs + Math.floor(BUTTON_PULSE / 2));
            }, 70);
        }
        paintPads();
    }

    function releasePad(bit, source) {
        const before = heldButtonMask();
        if (!(before & bit)) return;
        if (source === 'pointer') heldByPointer &= ~bit; else heldByKey &= ~bit;
        if (heldButtonMask() & bit) return;        // the other source still holds
        if (inLiveSession()) {
            // Keep the pad lit until the release is actually posted, so the
            // display matches what the CPU still sees.
            if (pendingButtonMask == null) pendingButtonMask = snapshotButtonMask();
            pendingRelease |= bit;
            scheduleLiveRelease();
        }
        paintPads();
    }

    // Send the release on a later tick so a quick tap still lasts one cycle
    // batch; bits pressed again in the meantime drop out of the release.
    function scheduleLiveRelease() {
        if (liveReleaseTimer) clearTimeout(liveReleaseTimer);
        const wait = Math.max(0, lastButtonPressAt + BUTTON_MIN_HOLD_MS - Date.now());
        liveReleaseTimer = setTimeout(() => {
            liveReleaseTimer = null;
            if (!inLiveSession()) { pendingRelease = 0; return; }
            const base = pendingButtonMask == null ? 0 : pendingButtonMask;
            pendingButtonMask = (base & ~pendingRelease) & 0xFF;
            pendingRelease = 0;
            queueEvent({ buttons: { mask: pendingButtonMask } });
            paintPads();
        }, wait);
    }

    function releasePads(source) {
        const bits = source === 'pointer' ? heldByPointer : heldByKey;
        for (let i = 0; i < 8; i++) {
            if (bits & (1 << i)) releasePad(1 << i, source);
        }
    }

    function traceEndAbs() {
        const endSt = cycleData && cycleData[cycleData.length - 1];
        return (endSt && typeof endSt._cycle === 'number') ? endSt._cycle : currentCycle;
    }

    // Absolute cycle an input event should be scripted at. A rerun is capped at
    // the same trace length, so an event stamped at the last state could never
    // fire (typing while parked on the final cycle silently did nothing). Land
    // it one observation window early so the program still reacts in view.
    function scriptCycle() {
        const st = cycleData && cycleData[currentCycle];
        const abs = (st && typeof st._cycle === 'number') ? st._cycle : currentCycle;
        return Math.max(0, Math.min(abs, traceEndAbs() - INPUT_TAIL));
    }

    function onBodyKey(name, e, down) {
        if (e.key === 'Escape') return;          // let Escape close windows
        if (name === 'keyboard') {
            if (!e.target.closest('[data-f="capture"]')) return;
            e.stopPropagation();                 // never trigger page shortcuts
            const code = mapKey(e.key);
            if (code == null) return;
            e.preventDefault();
            if (down && e.repeat) return;
            queueEvent({ keyboard: { key: code, down: down } });
            return;
        }
        if (name !== 'buttons') return;
        const bit = buttonForKey(e.key);
        if (bit === undefined) return;
        e.preventDefault();                      // no page scroll / pad activation
        e.stopPropagation();
        if (down && e.repeat) return;
        if (down) pressPad(1 << bit, 'key'); else releasePad(1 << bit, 'key');
    }

    function onBodyDown(name, e) {
        if (name !== 'buttons') return;
        const pad = e.target.closest('[data-button]');
        if (!pad || e.button !== 0) return;
        e.preventDefault();                      // keep focus on the pad area
        pressPad(1 << Number(pad.dataset.button), 'pointer');
    }

    function onBodyClick(name, e) {
        const rerunBtn = e.target.closest('[data-action="rerun"]');
        if (rerunBtn) { requestRerun(); return; }
        if (name === 'keyboard' && e.target.closest('[data-f="capture"]')) {
            e.target.closest('[data-f="capture"]').focus();
        }
    }

    // The keyboard capture is rebuilt only when device state appears/changes
    // shape, so focus survives normal re-renders.

    // ── per-cycle render ────────────────────────────────────────────
    function render(state, idx) {
        if (!openSet.size) return;
        const dev = devState(state);
        openSet.forEach((name) => ensureContent(name));
        if (!dev) return;
        if (openSet.has('display')) renderDisplay(dev.display, idx);
        if (openSet.has('seg7')) renderSeg7(dev.seg7);
        if (openSet.has('keyboard')) renderKeyboard(dev.keyboard);
        if (openSet.has('buttons')) renderButtons(dev.buttons);
        if (openSet.has('timers')) renderTimers(dev);
        if (openSet.has('sound')) renderSound(dev.sound);
        if (openSet.has('irq')) renderIrq(dev.irq, dev, idx);
    }

    function badge(name, text) {
        const el = wins[name] && wins[name].querySelector('[data-badge]');
        if (el) el.textContent = text;
    }

    function setField(name, field, text, cls) {
        const el = bodies[name] && bodies[name].querySelector('[data-f="' + field + '"]');
        if (!el) return;
        el.textContent = text;
        if (cls) el.className = 'devrow__v ' + cls;
    }

    // -- display ----------------------------------------------------
    function applyFrameBaseline(base) {
        if (!base) return;
        (base.framebuffers || []).forEach((words, buf) => {
            if (words && buf < 2) frame.fb[buf].set(words);
        });
        if (base.palette) frame.pal.set(base.palette);
        if (base.patterns) frame.pat.set(base.patterns);
        if (base.text) frame.text.set(base.text);
    }

    // When the live window has slid past the deltas that built the current
    // frame, rebuild from the nearest full baseline instead of from zeros, so
    // the display shows a real frame (the caveat: for cycles older than that
    // baseline it shows the baseline's — newer — content).
    function nearestBaseline(idx) {
        let before = -1;
        for (let c = idx; c >= 0; c--) {
            const dd = cycleData[c] && devState(cycleData[c]);
            if (dd && dd.display && dd.display.baseline) return c;
        }
        for (let c = idx + 1; c < cycleData.length; c++) {
            const dd = cycleData[c] && devState(cycleData[c]);
            if (dd && dd.display && dd.display.baseline) return c;
        }
        return before;
    }

    function syncFrame(idx) {
        let start = frame.applied + 1;
        if (idx < frame.applied) {
            frame.applied = -1;
            frame.fb[0].fill(0);
            frame.fb[1].fill(0);
            frame.pal.fill(0);
            frame.pat.fill(0);
            frame.text.fill(0);
            start = 0;
        }
        if (start === 0) {
            const b = nearestBaseline(idx);
            if (b >= 0) {
                applyFrameBaseline(devState(cycleData[b]).display.baseline);
                start = b + 1;
            }
        }
        for (let c = start; c <= idx; c++) {
            const d = cycleData[c] && devState(cycleData[c]);
            const disp = d && d.display;
            if (!disp) continue;
            // A live tick's first snapshot carries a full baseline so a
            // window that has slid past earlier deltas still paints right.
            applyFrameBaseline(disp.baseline);
            (disp.palette_updates || []).forEach(([i, v]) => {
                if (i >= 0 && i < 256) frame.pal[i] = v >>> 0;
            });
            (disp.pattern_updates || []).forEach(([i, v]) => {
                if (i >= 0 && i < PATTERN_WORDS) frame.pat[i] = v >>> 0;
            });
            (disp.text_updates || []).forEach(([i, v]) => {
                if (i >= 0 && i < TEXT_CELLS) frame.text[i] = v >>> 0;
            });
            (disp.framebuffers || []).forEach((fbState, buf) => {
                if (!fbState || buf > 1) return;
                (fbState.dirty || []).forEach(([w, v]) => {
                    if (w >= 0 && w < FB_WORDS) frame.fb[buf][w] = v >>> 0;
                });
            });
        }
        frame.applied = idx;
    }

    function cssColor(word) {
        const c = word >>> 0;
        return 'rgb(' + ((c >>> 16) & 0xFF) + ',' + ((c >>> 8) & 0xFF)
            + ',' + (c & 0xFF) + ')';
    }

    // Text layer: 8x8 cells drawn over the framebuffer once CTRL bit 3 is set.
    // The glyph font is the client's; the model only stores cell words.
    function paintText(ctx, disp) {
        ctx.save();
        ctx.font = '8px monospace';
        ctx.textBaseline = 'top';
        ctx.textAlign = 'left';
        for (let i = 0; i < TEXT_CELLS; i++) {
            const cell = frame.text[i] >>> 0;
            const ch = cell & 0xFF;
            const fg = (cell >>> 8) & 0xF;
            const bg = (cell >>> 12) & 0xF;
            const x = (i % TEXT_COLS) * 8;
            const y = Math.floor(i / TEXT_COLS) * 8;
            if (bg) {
                ctx.fillStyle = cssColor(frame.pal[bg]);
                ctx.fillRect(x, y, 8, 8);
            }
            if (ch && fg) {
                ctx.fillStyle = cssColor(frame.pal[fg]);
                ctx.fillText(String.fromCharCode(ch), x, y);
            }
        }
        const cursor = disp.cursor >>> 0;
        const crow = ((cursor >>> 8) & 0xFF) % TEXT_ROWS;
        const ccol = cursor & 0xF;
        const curCell = frame.text[crow * TEXT_COLS + ccol] >>> 0;
        const curFg = (curCell >>> 8) & 0xF;
        ctx.fillStyle = cssColor(frame.pal[curFg || 1]);
        ctx.fillRect(ccol * 8, crow * 8 + 7, 8, 1);
        ctx.restore();
    }

    function paintDisplay(body, disp) {
        const canvas = body.querySelector('canvas');
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        const img = ctx.createImageData(128, 96);
        const data = img.data;
        const pal = frame.pal;
        const fb = frame.fb[disp.fb_sel ? 1 : 0];
        for (let i = 0; i < 256; i++) {
            const c = pal[i] >>> 0;
            body._rgba[i] = ((255 << 24) | ((c & 0xFF) << 16)
                | (c & 0xFF00) | ((c >>> 16) & 0xFF)) >>> 0;
        }
        const rgba = body._rgba;

        for (let y = 0; y < 96; y++) {
            for (let x = 0; x < 128; x++) {
                const word = fb[y * 32 + (x >> 2)];
                const ci = (word >>> (8 * (x & 3))) & 0xFF;
                const px = rgba[ci] >>> 0;
                const o = (y * 128 + x) * 4;
                data[o] = px & 0xFF;
                data[o + 1] = (px >>> 8) & 0xFF;
                data[o + 2] = (px >>> 16) & 0xFF;
                data[o + 3] = 255;
            }
        }

        // Sprites: 32 OAM entries of {X, Y, TILE, ATTR}, 8x8 4bpp from the
        // pattern memory. attr bit0 flip-x, bit1 flip-y, bit2 reserved,
        // bit3 enable. Palette index 0 is transparent.
        const oam = disp.oam || [];
        let active = 0;
        for (let s = 0; s < 32; s++) {
            const attr = oam[s * 4 + 3] >>> 0;
            if (!(attr & 8)) continue;
            const ox = (oam[s * 4] >>> 0) & 0xFF;
            const oy = (oam[s * 4 + 1] >>> 0) & 0xFF;
            const tile = (oam[s * 4 + 2] >>> 0) & 0xFF;
            active++;
            for (let row = 0; row < 8; row++) {
                const srcRow = (attr & 2) ? 7 - row : row;
                const word = frame.pat[(tile * 8 + srcRow) % PATTERN_WORDS];
                for (let col = 0; col < 8; col++) {
                    const srcCol = (attr & 1) ? 7 - col : col;
                    const ci = (word >>> (4 * srcCol)) & 0xF;
                    if (!ci) continue;
                    const px = ox + col;
                    const py = oy + row;
                    if (px >= 128 || py >= 96) continue;
                    const px2 = rgba[ci] >>> 0;
                    const o = (py * 128 + px) * 4;
                    data[o] = px2 & 0xFF;
                    data[o + 1] = (px2 >>> 8) & 0xFF;
                    data[o + 2] = (px2 >>> 16) & 0xFF;
                    data[o + 3] = 255;
                }
            }
        }
        ctx.putImageData(img, 0, 0);
        if (disp.text_mode) paintText(ctx, disp);

        const strip = body.querySelector('[data-f="palette"]');
        if (strip) {
            Array.from(strip.children).forEach((el, i) => {
                const c = pal[i] >>> 0;
                el.style.background = 'rgb(' + ((c >>> 16) & 0xFF) + ','
                    + ((c >>> 8) & 0xFF) + ',' + (c & 0xFF) + ')';
            });
        }
        return active;
    }

    function renderDisplay(disp, idx) {
        const body = bodies.display;
        if (!disp || !body) return;
        syncFrame(idx);
        const sprites = paintDisplay(body, disp) || 0;
        setField('display', 'frame', String(disp.frame));
        setField('display', 'fb', disp.fb_sel ? 'FB1' : 'FB0');
        const cur = disp.cursor >>> 0;
        setField('display', 'mode', disp.text_mode ? 'TEXT' : 'GRAPHICS',
                 disp.text_mode ? 'is-hot' : '');
        setField('display', 'cursor',
                 (((cur >>> 8) & 0xFF) % TEXT_ROWS) + ', ' + (cur & 0xF));
        setField('display', 'scroll', (disp.scroll_x >>> 0) + ', ' + (disp.scroll_y >>> 0));
        setField('display', 'sprites', String(sprites));
        setField('display', 'vblank', String(disp.vblank), disp.vblank ? 'is-hot' : '');
        badge('display', 'frame ' + disp.frame + ' \u00b7 ' + (disp.fb_sel ? 'FB1' : 'FB0')
            + (disp.text_mode ? ' \u00b7 text' : '') + ' \u00b7 ' + sprites
            + ' sprite' + (sprites === 1 ? '' : 's'));
    }

    // -- SEG7 -------------------------------------------------------
    function renderSeg7(snap) {
        const body = bodies.seg7;
        if (!snap || !body) return;
        for (let i = 0; i < 8; i++) {
            const v = snap.digits[i] & 0x1F;
            const nib = v & 0xF;
            const on = SEG_PATTERNS[nib] || '';
            const digit = body.querySelector('[data-digit="' + i + '"]');
            if (!digit) continue;
            digit.querySelectorAll('.seg7-seg').forEach((seg) => {
                seg.classList.toggle('on', on.includes(seg.dataset.seg));
            });
            const dp = digit.querySelector('.seg7-dp');
            if (dp) dp.classList.toggle('on', !!(v & 0x10));
            const val = digit.querySelector('[data-val]');
            if (val) val.textContent = nib.toString(16).toUpperCase();
        }
        setField('seg7', 'ctrl', hex(snap.ctrl, 2));
        setField('seg7', 'bright', String(snap.brightness));
        badge('seg7', snap.digits.slice().reverse()
            .map((d) => (d & 0xF).toString(16)).join('').toUpperCase());
    }

    // -- keyboard ---------------------------------------------------
    function renderKeyboard(kb) {
        const body = bodies.keyboard;
        if (!kb || !body) return;
        const flags = [];
        if (kb.status & 1) flags.push('READY');
        if (kb.status & 2) flags.push('FULL');
        if (kb.status & 4) flags.push('OVERFLOW');
        setField('keyboard', 'flags', flags.length ? flags.join(' ') : 'idle',
                 flags.length ? 'is-hot' : '');
        setField('keyboard', 'level', String(kb.level));
        setField('keyboard', 'ctrl', (kb.ctrl & 1) ? 'irq enabled' : 'irq off');
        const fifo = body.querySelector('[data-f="fifo"]');
        if (fifo) {
            fifo.innerHTML = kb.fifo.map((k) => '<span class="devchip">'
                + hex(k, 2) + ' \'' + printable(k) + '\'</span>').join('');
        }
        const held = body.querySelector('[data-f="held"]');
        if (held) {
            held.innerHTML = (kb.held || []).map((k) => '<span class="devchip on">'
                + hex(k, 2) + '</span>').join('');
        }
        badge('keyboard', kb.level ? 'fifo ' + kb.level : 'empty');
    }

    function printable(code) {
        if (code >= 32 && code < 127) return String.fromCharCode(code);
        return '\u00b7';
    }

    // -- buttons ----------------------------------------------------
    function renderButtons(b) {
        const body = bodies.buttons;
        if (!b || !body) return;
        const mask = effectiveButtonMask(b.state);
        body.querySelectorAll('[data-button]').forEach((el) => {
            el.classList.toggle('on', !!(mask & (1 << Number(el.dataset.button))));
        });
        setField('buttons', 'state', hex(mask, 2));
        setField('buttons', 'edge', hex(b.edge, 2), b.edge ? 'is-warn' : '');
        setField('buttons', 'mask', hex(b.irq_mask, 2),
                 b.irq_mask && (b.edge & b.irq_mask) ? 'is-hot' : '');
        badge('buttons', '0x' + (mask & 0xFF).toString(16).padStart(2, '0')
            .toUpperCase() + (b.edge ? ' edge' : ''));
    }

    // -- timers -----------------------------------------------------
    function renderTimers(dev) {
        const body = bodies.timers;
        if (!body) return;
        for (const t of ['timer0', 'timer1']) {
            const s = dev[t];
            if (!s) continue;
            setField('timers', t + '-count', String(s.count), s.running ? 'is-hot' : '');
            setField('timers', t + '-compare', String(s.compare));
            setField('timers', t + '-pre', String(s.prescaler));
            const bar = body.querySelector('[data-f="' + t + '-bar"]');
            if (bar) {
                const pct = s.compare ? Math.min(100, (s.count / s.compare) * 100) : 0;
                bar.style.width = pct + '%';
            }
            const card = body.querySelector('[data-timer="' + t + '"]');
            if (card) card.classList.toggle('match', !!(s.status & 1));
            const flags = body.querySelector('[data-f="' + t + '-flags"]');
            if (flags) {
                flags.innerHTML = chip('RUN', s.running) + chip('PER', s.periodic)
                    + chip('IRQ', s.irq_enable) + chip('MATCH', s.status & 1);
            }
        }
        const m0 = dev.timer0 || {};
        badge('timers', 'T0 ' + (m0.count || 0) + '/' + (m0.compare || 0));
    }

    function chip(text, on) {
        return '<span class="devchip' + (on ? ' on' : '') + '">' + text + '</span>';
    }

    // -- sound ------------------------------------------------------
    function renderSound(s) {
        const body = bodies.sound;
        if (!s || !body) return;
        setField('sound', 'master', hex(s.master, 2) + (s.muted ? ' (muted)' : ''));
        let chans = 0;
        s.channels.forEach((ch, i) => {
            const active = !!(ch.ctrl & 0x10);
            if (active) chans++;
            setField('sound', 'ch' + i + '-state',
                     active ? 'gate on' : 'off', active ? 'is-hot' : '');
            setField('sound', 'ch' + i + '-period',
                     String(ch.period) + (ch.period ? ' (' + Math.round(1e6 / ch.period) + ' Hz)' : ''));
            setField('sound', 'ch' + i + '-volume', String(ch.volume));
            setField('sound', 'ch' + i + '-left', String(ch.left));
            const meter = body.querySelector('[data-f="ch' + i + '-meter"]');
            if (meter) meter.style.width = Math.min(100, (ch.volume / 15) * 100) + '%';
        });
        badge('sound', s.muted ? 'muted' : chans + ' active');
        if (snd.playing) updateAudio(s);
    }

    // WebAudio: only during live playback (the Play button is a user gesture,
    // satisfying autoplay policy). Register values alone are silent.
    const snd = { ctx: null, chans: [], playing: false };

    function onPlay(playing) {
        snd.playing = playing;
        if (!playing) { stopChannel(); return; }
        if (!snd.ctx) {
            try {
                const AC = window.AudioContext || window.webkitAudioContext;
                if (AC) snd.ctx = new AC();
            } catch (e) { snd.ctx = null; }
        }
        if (snd.ctx && snd.ctx.state === 'suspended') snd.ctx.resume().catch(() => {});
        if (cycleData && cycleData.length) {
            const dev = devState(cycleData[Math.min(currentCycle, cycleData.length - 1)]);
            if (dev && dev.sound) updateAudio(dev.sound);
        }
    }

    function updateAudio(s) {
        if (!snd.ctx) return;
        const masterOn = !s.muted;
        s.channels.forEach((ch, i) => {
            const want = masterOn && (ch.ctrl & 0x10) && ch.period > 0 && ch.volume > 0;
            let slot = snd.chans[i];
            if (!want) {
                if (slot) { slot.gain.gain.value = 0; }
                return;
            }
            if (!slot) {
                const osc = snd.ctx.createOscillator();
                const gain = snd.ctx.createGain();
                osc.type = 'square';
                osc.frequency.value = 440;
                gain.gain.value = 0;
                osc.connect(gain).connect(snd.ctx.destination);
                osc.start();
                slot = snd.chans[i] = { osc, gain };
            }
            const f = Math.max(30, Math.min(8000, 1e6 / ch.period));
            slot.osc.frequency.setTargetAtTime(f, snd.ctx.currentTime, 0.01);
            const vol = Math.min(1, ch.volume / 15) * 0.045;
            slot.gain.gain.setTargetAtTime(vol, snd.ctx.currentTime, 0.01);
        });
    }

    function stopChannel() {
        (snd.chans || []).forEach((slot) => {
            if (!slot) return;
            try { slot.gain.gain.value = 0; } catch (e) { /* closed */ }
        });
    }

    // -- interrupts -------------------------------------------------
    function renderIrq(irq, dev, idx) {
        const body = bodies.irq;
        if (!irq || !body) return;
        setField('irq', 'global', irq.global_enable ? 'on' : 'off',
                 irq.global_enable ? 'is-hot' : '');
        const inService = irq.in_service
            ? SOURCE_NAMES[irq.source] + ' (' + irq.source + ')' : 'none';
        setField('irq', 'service', inService, irq.in_service ? 'is-warn' : '');
        setField('irq', 'saved', hex(irq.saved_pc));
        setField('irq', 'counts', irq.takes + ' / ' + irq.returns);
        for (let i = 0; i < 6; i++) {
            const p = body.querySelector('[data-p="' + i + '"]');
            const e = body.querySelector('[data-e="' + i + '"]');
            if (p) p.classList.toggle('on', !!(irq.pending & (1 << i)));
            if (e) e.classList.toggle('on', !!(irq.enable & (1 << i)));
        }
        (irq.vectors || []).forEach((v, i) => {
            const el = body.querySelector('[data-vec="' + i + '"]');
            if (el) el.textContent = hex(v);
        });
        syncIrqLog(idx);
        const log = body.querySelector('[data-f="log"]');
        if (log) {
            log.innerHTML = irqLog.lines.slice(-14).reverse().map((l) =>
                '<div>cycle ' + l.cycle + '  ' + SOURCE_NAMES[l.source] +
                '  &rarr; handler, saved PC ' + hex(l.pc) + '</div>').join('');
        }
        badge('irq', irq.takes + ' takes');
    }

    function syncIrqLog(idx) {
        if (idx < irqLog.applied) { irqLog.lines = []; irqLog.takes = null; irqLog.applied = -1; }
        for (let c = irqLog.applied + 1; c <= idx; c++) {
            const state = cycleData[c];
            const d = state && devState(state);
            const irq = d && d.irq;
            if (!irq) continue;
            const takes = irq.takes || 0;
            if (irqLog.takes != null && takes > irqLog.takes && irq.last_take) {
                irqLog.lines.push({
                    cycle: c,
                    source: irq.last_take[0],
                    pc: irq.last_take[2],
                });
            }
            irqLog.takes = takes;
        }
        irqLog.applied = idx;
    }

    // ── keyboard shortcut: Escape closes the launcher, then the focused
    //    device window (capture phase so it wins over the page handler).
    document.addEventListener('keydown', (e) => {
        if (e.key !== 'Escape') return;
        if (launcher && !launcher.hidden) {
            launcher.hidden = true;
            e.stopPropagation();
            return;
        }
        const target = e.target.closest && e.target.closest('.device-window');
        const name = (target && target.id.replace('devwin-', ''))
            || (lastFocused && openSet.has(lastFocused) ? lastFocused : null);
        if (name && openSet.has(name)) {
            closeWin(name);
            e.stopPropagation();
        }
    }, true);

    function snapshot() {
        return {
            open: Array.from(openSet),
            inputEvents: inputEvents.slice(),
            programIdentity: lastProgramText,
            timerClock: timerCommitsChk && timerCommitsChk.checked ? 'commits' : 'cycles',
        };
    }

    function restore(state) {
        if (!state || typeof state !== 'object') return;
        inputEvents = Array.isArray(state.inputEvents) ? state.inputEvents.slice() : [];
        lastProgramText = typeof state.programIdentity === 'string'
            ? state.programIdentity : null;
        if (timerCommitsChk) timerCommitsChk.checked = state.timerClock === 'commits';
        const restored = new Set(Array.isArray(state.open) ? state.open : []);
        openSet.clear();
        DEVICES.forEach(name => {
            if (!wins[name]) return;
            const open = restored.has(name);
            wins[name].classList.toggle('open', open);
            if (open) {
                openSet.add(name);
                ensureContent(name);
            }
        });
        lastFocused = null;
        syncLauncher();
    }

    // ── public surface ──────────────────────────────────────────────
    window.DevicesUI = {
        open: openWin,
        close: closeWin,
        toggle: toggleWin,
        requestSpec,
        requestRerun,
        render,
        onRun,
        onPlay,
        onWindowSlide,
        isOpen: (name) => openSet.has(name),
        openNames: () => Array.from(openSet),
        _inputEvents: () => inputEvents.slice(),
        snapshot,
        restore,
    };

    // Opening a device window via keyboard/menu should also work before any
    // run: `requestSpec` then opts the first Run into the device bus.
    syncLauncher();
})();
