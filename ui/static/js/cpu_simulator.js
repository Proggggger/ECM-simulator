/**
 * RTL CPU Simulator — D3.js layout-engine renderer + cycle scrubber.
 *
 * Supports multiple ISAs (RISC-V, ARM, x86) and execution models
 * (single-cycle, pipeline, out-of-order, superscalar).
 *
 * Uses fixed layout templates for textbook-quality diagrams when available,
 * falling back to auto-positioned topology for unknown models.
 */

const API = window.CPU_API_URL || '';
const NAV_STATE_KEY = 'cpu_sim_nav_state_v1';

// ── State ────────────────────────────────────────────────────────
let topology = null;
let cycleData = [];
let currentCycle = 0;
let lastRunRequest = null;
let lastRunKind = null;       // 'finite' or 'live'; only finite traces are replayable
// Set by the device windows before a re-run: the cycle to show once the new
// trace arrives (the injection point, or the end after a plain input event)
// instead of jumping back to cycle 0.
let restoreCycleAfterRun = null;
let playing = false;
let playRaf = null;
let playAcc = 0;
let playLast = 0;

// Live ("Unlimited") sessions: the server holds the CPU and hands back each
// tick's new cycles; the page keeps only the most recent liveWindowSize().
// Stream mode returns one state per tick (device deltas folded in), so its
// states are whole chunks apart and a smaller window is plenty.
const LIVE_WINDOW = 900;          // min states kept in "full history" mode
const LIVE_WINDOW_STREAM = 120;   // states kept in "stream" mode
const LIVE_SPEEDS = {
    '1':   {chunk: 300,  poll: 200},
    '2':   {chunk: 600,  poll: 100},
    '4':   {chunk: 1200, poll: 50},
    'max': {chunk: 2000, poll: 0},
};
let liveSession = null;
let liveTimer = null;
let liveInFlight = false;
let layoutEngine = null;
let currentLayout = null;

// ISA / model state
let currentRegNames = [];
let currentISA = localStorage.getItem('cpu_sim_isa') || 'riscv';
let currentModel = localStorage.getItem('cpu_sim_model') || 'single_cycle';
let currentProgramFormat = 'words';
let currentInputMode = 'asm';  // 'asm' or 'hex'
let numLanes = parseInt(localStorage.getItem('cpu_sim_lanes'), 10) || 2;

// Program listing state
let instructionListing = [];   // [{addr, text, bytes?}]
let listingVisible = false;

// Memory viewer state
let memCenterAddr = 0;         // word address to center on
let memVisibleCount = 21;      // how many addresses to show (odd, so center is exact)
let memViewMode = 'dmem';      // 'dmem' or 'imem'
let memFollow = true;          // auto-center on the address written this cycle
let memLastWriteByte = null;   // byte address of the most recent write (for the inspector)
let fullMemOpen = false;       // full-memory modal visible
let fullMemTab = 'dmem';       // 'dmem' or 'imem' inside the modal

// Core-C console events arrive with each finite or live simulation response.
let consoleEvents = [];
let consoleOpen = false;
let consoleZ = 340;
let consoleDrag = null;

// Detail panel state
let detailPanelOpen = false;
let detailCompId = null;
let detailCompLabel = null;
let componentHelpData = null;   // payload from GET /component-help
let componentHelpLanguage = localStorage.getItem('cpu_sim_lang') || 'en';

// ── DOM refs ─────────────────────────────────────────────────────
const isaSel       = document.getElementById('isa-select');
const modelSel     = document.getElementById('model-select');
const btnRun       = document.getElementById('btn-run');
const btnLab       = document.getElementById('btn-lab');
const btnPrev      = document.getElementById('btn-prev');
const btnNext      = document.getElementById('btn-next');
const btnPlay      = document.getElementById('btn-play');
const playSpeedSel = document.getElementById('play-speed');
const slider       = document.getElementById('cycle-slider');
const cycleLabel   = document.getElementById('cycle-label');
const progInput    = document.getElementById('program-input');
const numCyclesIn  = document.getElementById('num-cycles');
const cycleBudgetSel = document.getElementById('cycle-budget');
const autoCyclesChk = document.getElementById('auto-cycles');
const liveControls   = document.getElementById('live-controls');
const liveSpeedSel   = document.getElementById('live-speed');
const liveSnapshotSel = document.getElementById('live-snapshot');
const initialInputIn = document.getElementById('initial-input');
const btnConsole = document.getElementById('btn-console');
const consoleWindow = document.getElementById('console-window');
const consoleOutput = document.getElementById('console-output');
const consoleStatus = document.getElementById('console-status');

// "auto" cycles: run to completion server-side; the number input becomes a
// read-only report of how many cycles the last run actually took.
if (autoCyclesChk && numCyclesIn) {
    autoCyclesChk.addEventListener('change', () => {
        numCyclesIn.disabled = autoCyclesChk.checked;
    });
    numCyclesIn.disabled = autoCyclesChk.checked;
}

// Budget presets: a number is an explicit run length; "live" is an unbounded
// session streamed in chunks, so the cycle box no longer applies.
if (cycleBudgetSel && autoCyclesChk && numCyclesIn) {
    cycleBudgetSel.addEventListener('change', () => {
        const v = cycleBudgetSel.value;
        if (autoCyclesChk.checked) {
            autoCyclesChk.checked = false;
            autoCyclesChk.dispatchEvent(new Event('change'));
        }
        if (v === 'live') {
            numCyclesIn.value = '';
            numCyclesIn.disabled = true;
        } else if (v) {
            numCyclesIn.value = v;
        }
        syncLiveControls();
    });
}

// Live knobs: speed picks cycles-per-tick/poll delay; snapshot mode trades
// cycle-exact history for throughput (the server builds far fewer states).
const LIVE_SPEED_KEY = 'cpu_sim_live_speed';
const LIVE_SNAPSHOT_KEY = 'cpu_sim_live_snapshot';
if (liveSpeedSel) {
    const saved = localStorage.getItem(LIVE_SPEED_KEY);
    if (saved && LIVE_SPEEDS[saved]) liveSpeedSel.value = saved;
    liveSpeedSel.addEventListener('change', () => {
        localStorage.setItem(LIVE_SPEED_KEY, liveSpeedSel.value);
    });
}
if (liveSnapshotSel) {
    const saved = localStorage.getItem(LIVE_SNAPSHOT_KEY);
    if (saved === 'cycle' || saved === 'tick') liveSnapshotSel.value = saved;
    liveSnapshotSel.addEventListener('change', () => {
        localStorage.setItem(LIVE_SNAPSHOT_KEY, liveSnapshotSel.value);
    });
}
syncLiveControls();
const regPanel     = document.getElementById('register-panel');
const flagsSection = document.getElementById('flags-section');
const flagsTitle   = document.getElementById('flags-title');
const flagsPanel   = document.getElementById('flags-panel');
const svg          = d3.select('#cpu-svg');
const pipePanel    = document.getElementById('pipeline-panel');
const oooPanel     = document.getElementById('ooo-panel');
const lanesControl = document.getElementById('lanes-control');
const lanesSlider  = document.getElementById('lanes-slider');
const lanesValue   = document.getElementById('lanes-value');
const btnModeAsm   = document.getElementById('btn-mode-asm');
const btnModeHex   = document.getElementById('btn-mode-hex');
const memGrid      = document.getElementById('memory-grid');
const memPanel     = document.getElementById('memory-panel');
const btnMemToggle = document.getElementById('btn-mem-toggle');
const memSearch     = document.getElementById('mem-search');
const btnMemGo      = document.getElementById('btn-mem-go');
const btnMemFollow  = document.getElementById('btn-mem-follow');
const memInspector  = document.getElementById('mem-inspector');
const memVisSlider  = document.getElementById('mem-visible-slider');
const memVisCount   = document.getElementById('mem-visible-count');
const helpMenu      = document.getElementById('help-menu');
const btnHelp       = document.getElementById('btn-help');
const helpMenuList  = document.getElementById('help-menu-list');
const helpInstructions = document.getElementById('help-instructions');
const helpProgram   = document.getElementById('help-program');
const programHelpWindow = document.getElementById('program-help-window');
const btnCloseProgramHelp = document.getElementById('btn-close-program-help');
const programHelpTitle = document.getElementById('program-help-title');
const programHelpBody = document.getElementById('program-help-body');
const programHelpLangSel = document.getElementById('program-help-lang');
const programHelpLangLbl = document.getElementById('program-help-lang-label');
const cheatPanel   = document.getElementById('cheatsheet-panel');
const cheatOverlay = document.getElementById('cheatsheet-overlay');
const cheatContent = document.getElementById('cheatsheet-content');
const cheatTitle   = document.getElementById('cheatsheet-title');
const cheatSubtitle= document.getElementById('cheatsheet-subtitle');
const cheatLang    = document.getElementById('cheatsheet-lang');
const cheatLangLbl = document.getElementById('cheatsheet-lang-label');
const btnCloseCS   = document.getElementById('btn-close-cheatsheet');

let cheatsheetLang = localStorage.getItem('cpu_sim_lang') || 'en';
const resizeHandle = document.getElementById('sidebar-resize-handle');
const sidebar      = document.querySelector('.cpu-sim__sidebar');
const btnExpand    = document.getElementById('btn-expand-editor');
const fsOverlay    = document.getElementById('fs-editor-overlay');
const fsTextarea   = document.getElementById('fs-editor-textarea');
const fsLineNums   = document.getElementById('fs-line-numbers');
const btnFsSave    = document.getElementById('btn-fs-save');
const btnFsCancel  = document.getElementById('btn-fs-cancel');
const bpSel        = document.getElementById('bp-select');
const bpStageCtrl  = document.getElementById('bp-stage-control');
const bpStageBtns  = bpStageCtrl.querySelectorAll('[data-bp-stage]');
let   bpStage      = localStorage.getItem('cpu_sim_bp_stage') || 'id';  // current prediction stage
// Wire-layer control (OoO renderer declutter) — null-guarded: the control group
// may be absent in older markup, so every access checks for existence.
const wireLayerControl = document.getElementById('wire-layer-control');
// Configurable model: cycle-budget knobs + readout, single-cycle explainer.
const cfgPanel     = document.getElementById('configurable-panel');
const scNote       = document.getElementById('single-cycle-note');
const cfgRanges    = document.querySelectorAll('.cfg-range:not([data-cache])');
// ── Data cache panel handles ──
const cachePanel     = document.getElementById('cache-panel');
const cacheEnableChk = document.getElementById('cache-enable');
const cacheBody      = document.getElementById('cache-body');
const cacheRanges    = document.querySelectorAll('[data-cache]');
const cachePresetBtns= document.querySelectorAll('[data-cache-preset]');
const cachePolicySel = document.getElementById('cache-policy');
const cacheWriteSel  = document.getElementById('cache-write-policy');
const cacheTimingChk = document.getElementById('cache-timing');
const cacheTimingWrap= document.getElementById('cache-timing-wrap');
const cacheTimingNote= document.getElementById('cache-timing-note');
const cacheWaysEl    = document.getElementById('cache-ways');
const cacheSetLabel  = document.getElementById('cache-set-label');
const cacheSetResult = document.getElementById('cache-set-result');
const cfgPresets   = document.querySelectorAll('.cfg-preset');
const cfgCyclesOut = document.getElementById('cfg-cycles');
const cfgPeriodOut = document.getElementById('cfg-period');
const cfgTimeOut   = document.getElementById('cfg-time');
const wireLayerChips   = wireLayerControl
    ? wireLayerControl.querySelectorAll('input[data-layer]')
    : [];
const _WIRE_LAYERS     = ['data', 'control', 'cdb', 'commit'];
const btnModeC     = document.getElementById('btn-mode-c');
const progListing  = document.getElementById('program-listing');
const btnMemDmem   = document.getElementById('btn-mem-dmem');
const btnMemImem   = document.getElementById('btn-mem-imem');
const btnMemFull   = document.getElementById('btn-mem-full');
const fullMemWindow  = document.getElementById('fullmem-window');
const fullMemHeader  = document.getElementById('fullmem-header');
const fullMemGrid    = document.getElementById('fullmem-grid');
const fullMemStats   = document.getElementById('fullmem-stats');
const fullMemNonzero = document.getElementById('fullmem-nonzero');
const btnFullMemDmem = document.getElementById('btn-fullmem-dmem');
const btnFullMemImem = document.getElementById('btn-fullmem-imem');
const btnCloseFullMem= document.getElementById('btn-close-fullmem');
const detailPanel  = document.getElementById('comp-detail-panel');
const detailOverlay= document.getElementById('detail-overlay');
const detailTitle  = document.getElementById('detail-panel-title');
const detailContent= document.getElementById('detail-panel-content');
const btnCloseDetail= document.getElementById('btn-close-detail');
const detailLangSel = document.getElementById('detail-help-lang');
const detailLangLabel = document.getElementById('detail-help-lang-label');
const btnLoadExample  = document.getElementById('btn-load-example');
const exampleOverlay  = document.getElementById('example-overlay');
const exampleContent  = document.getElementById('example-modal-content');
const btnCloseExamples = document.getElementById('btn-close-examples');

// ── Examples state ───────────────────────────────────────────────
let examplesCatalog = null;  // cached catalog (all ISAs)
let cExamplesCatalog = null; // cached Core-C samples (Source (C) mode)

// ── Layout constants for fallback auto-layout ────────────────────
const NODE_W = 150;
const NODE_H = 60;
const H_GAP  = 50;
const V_GAP  = 40;
const PAD    = 40;

const CATEGORY_ROW = {
    fetch: 0, decode: 0, execute: 0, memory: 0, writeback: 0,
    control: 1, pipeline: 2, ooo: 2,
};

// ── Input mode toggle ────────────────────────────────────────────
btnModeAsm.addEventListener('click', () => switchInputMode('asm'));
btnModeHex.addEventListener('click', () => switchInputMode('hex'));
if (btnModeC) btnModeC.addEventListener('click', () => switchInputMode('c'));

function switchInputMode(mode) {
    const prevMode = currentInputMode;
    currentInputMode = mode;
    // Leaving Source (C): swap the C buffer out of the shared textarea for
    // the compiled assembly, so Run never feeds C source to the assembler.
    if (prevMode === 'c' && mode !== 'c' &&
            typeof CompilerTab !== 'undefined' && CompilerTab.onLeaveMode) {
        CompilerTab.onLeaveMode();
    }
    btnModeAsm.classList.toggle('toggle-btn--active', mode === 'asm');
    btnModeHex.classList.toggle('toggle-btn--active', mode === 'hex');
    if (btnModeC) btnModeC.classList.toggle('toggle-btn--active', mode === 'c');
    // Compiler-mode UI (null-guarded — the elements may be absent in old markup)
    const cc = document.getElementById('compiler-controls');
    const cs = document.getElementById('compiler-stages');
    const isC = mode === 'c';
    if (cc) cc.style.display = isC ? 'flex' : 'none';
    if (cs && !isC) cs.style.display = 'none';
    if (isC) {
        // Editing C source: always show the raw textarea, never the asm listing.
        hideProgramListing();
        if (typeof CompilerTab !== 'undefined' && CompilerTab.onEnterMode) {
            CompilerTab.onEnterMode();
        }
    }
}

// ── Examples modal ───────────────────────────────────────────────
const _EXAMPLE_CATEGORY_ORDER = ['instructions', 'hazards', 'branch_prediction',
                                 'devices', 'algorithms'];

function openExamplesModal() { exampleOverlay.classList.add('active'); }
function closeExamplesModal() { exampleOverlay.classList.remove('active'); }

btnLoadExample.addEventListener('click', async () => {
    if (currentInputMode === 'c') {
        // Source (C) mode: the editor holds Core-C, so offer the Core-C
        // samples (including the memory-mapped-device demos) instead of asm.
        if (!cExamplesCatalog) {
            try {
                const res = await fetch(`${API}/compiler/examples`);
                cExamplesCatalog = ((await res.json()).items) || [];
            } catch (err) {
                console.error('Failed to load Core-C examples:', err);
                return;
            }
        }
        renderExampleModal();
        openExamplesModal();
        return;
    }
    if (!examplesCatalog) {
        try {
            const res = await fetch(`${API}/examples`);
            examplesCatalog = await res.json();
        } catch (err) {
            console.error('Failed to load examples:', err);
            return;
        }
    }
    renderExampleModal();
    openExamplesModal();
});

btnCloseExamples.addEventListener('click', closeExamplesModal);
exampleOverlay.addEventListener('click', (e) => {
    if (e.target === exampleOverlay) closeExamplesModal();
});

// ── Cycles-to-completion comparison modal ────────────────────────
const btnCompare      = document.getElementById('btn-compare');
const compareOverlay  = document.getElementById('compare-overlay');
const compareContent  = document.getElementById('compare-modal-content');
const btnCloseCompare = document.getElementById('btn-close-compare');
const _MODEL_LABELS = {single_cycle: 'Single Cycle', multicycle: 'Multicycle',
                       configurable: 'Configurable',
                       pipeline: 'Pipeline', ooo: 'Out-of-Order',
                       superscalar: 'Superscalar'};
const _ISA_LABELS = {riscv: 'RISC-V', rv32e: 'RV32E', rv32im: 'RV32IM',
                     rv32em: 'RV32EM', arm: 'ARM', x86: 'x86'};

if (btnCloseCompare) btnCloseCompare.addEventListener('click',
    () => compareOverlay.classList.remove('active'));
if (compareOverlay) compareOverlay.addEventListener('click', (e) => {
    if (e.target === compareOverlay) compareOverlay.classList.remove('active');
});

function readInitialInput() {
    const raw = initialInputIn.value.trim();
    initialInputIn.setCustomValidity('');
    if (!raw) return null;
    const valid = /^[+-]?(?:0[xX][0-9a-fA-F]+|[0-9]+)$/.test(raw);
    const negative = raw.startsWith('-');
    const digits = raw.replace(/^[+-]/, '');
    const value = valid
        ? (parseInt(digits, /^0[xX]/.test(digits) ? 16 : 10) * (negative ? -1 : 1))
        : NaN;
    if (!Number.isSafeInteger(value) || value < -0x80000000 || value > 0xFFFFFFFF) {
        initialInputIn.setCustomValidity('Enter a signed decimal or 0x hexadecimal 32-bit integer.');
        initialInputIn.reportValidity();
        return undefined;
    }
    return value | 0;
}

initialInputIn.addEventListener('input', () => initialInputIn.setCustomValidity(''));

async function runComparison() {
    // Core-C compares across all ISAs; asm/hex only across models of the
    // current ISA (assembly is inherently ISA-specific).
    const body = {};
    if (currentInputMode === 'c') {
        body.source = progInput.value;
    } else if (currentInputMode === 'asm') {
        body.asm_text = progInput.value;
        body.isa = currentISA;
    } else {
        alert('Compare works from Assembly or Source (C) mode.');
        return;
    }
    if (!((body.source || body.asm_text) || '').trim()) {
        alert('Nothing to compare — the editor is empty.');
        return;
    }
    const initialInput = readInitialInput();
    if (initialInput === undefined) {
        alert('C input must be a signed decimal or 0x hexadecimal 32-bit integer.');
        return;
    }
    body.num_lanes = numLanes;
    body.initial_input = initialInput;

    compareContent.innerHTML =
        '<div class="compare-note">Running every target to completion…</div>';
    compareOverlay.classList.add('active');
    try {
        const res = await fetch(`${API}/compare`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(body),
        });
        const data = await res.json();
        if (data.error) {
            compareContent.innerHTML =
                `<div class="compare-note">${data.error}</div>`;
            return;
        }
        renderComparison(data);
    } catch (e) {
        compareContent.innerHTML =
            `<div class="compare-note">Comparison failed: ${e.message}</div>`;
    }
}

function renderComparison(data) {
    const byCell = {};
    for (const r of data.results) byCell[`${r.isa}/${r.model}`] = r;
    const models = data.models;
    let html = '<table class="compare-table"><thead><tr><th></th>';
    for (const m of models) html += `<th>${_MODEL_LABELS[m] || m}</th>`;
    html += '<th class="compare-table__len">Instrs</th></tr></thead><tbody>';
    for (const isa of data.isas) {
        html += `<tr><th>${_ISA_LABELS[isa] || isa}</th>`;
        let programLen = null;
        for (const m of models) {
            const r = byCell[`${isa}/${m}`] || {};
            if (r.cycles != null && r.completed) {
                html += `<td class="compare-cell--ok">${r.cycles.toLocaleString()}</td>`;
                if (r.program_len != null) programLen = r.program_len;
            } else if (r.cycles != null) {
                html += `<td class="compare-cell--warn" title="did not settle ` +
                        `within ${data.cap.toLocaleString()} cycles">&gt;${data.cap.toLocaleString()}</td>`;
            } else {
                const why = (r.error || 'unavailable').replace(/"/g, '&quot;');
                html += `<td class="compare-cell--na" title="${why}">—</td>`;
            }
        }
        html += `<td class="compare-table__len">${programLen != null ? programLen.toLocaleString() : ''}</td></tr>`;
    }
    html += '</tbody></table>';
    html += '<div class="compare-note">Cycles to completion (settle point of ' +
            'registers + data memory). Hover a — cell for why that target is ' +
            'unavailable; every shown count is parity-checked against ' +
            'single-cycle, so all numbers compute the same result. ' +
            '"Instrs" = program length (words; bytes on x86).</div>';
    compareContent.innerHTML = html;
}

if (btnCompare) btnCompare.addEventListener('click', runComparison);

function renderExampleModal() {
    exampleContent.innerHTML = '';
    if (currentInputMode === 'c') {
        renderCExampleModal();
        return;
    }
    const isaCat = examplesCatalog[currentISA];
    if (!isaCat) {
        exampleContent.innerHTML = '<div style="padding:18px;color:var(--text-muted);font-size:0.82rem;text-align:center;">No examples available for this ISA</div>';
        return;
    }
    for (const catKey of _EXAMPLE_CATEGORY_ORDER) {
        const cat = isaCat[catKey];
        if (!cat) continue;
        const header = document.createElement('div');
        header.className = 'example-modal__category';
        header.textContent = cat.label;
        exampleContent.appendChild(header);
        for (const item of cat.items) {
            const btn = document.createElement('button');
            btn.className = 'example-modal__item';
            btn.textContent = item.label;
            btn.addEventListener('click', () => loadExample(item.file));
            exampleContent.appendChild(btn);
        }
    }
}

function renderCExampleModal() {
    const devices = [];
    const others = [];
    for (const ex of (cExamplesCatalog || [])) {
        (/^devices_/.test(ex.name) ? devices : others).push(ex);
    }
    const addSection = (label, items) => {
        if (!items.length) return;
        const header = document.createElement('div');
        header.className = 'example-modal__category';
        header.textContent = label;
        exampleContent.appendChild(header);
        for (const ex of items) {
            const btn = document.createElement('button');
            btn.className = 'example-modal__item';
            btn.textContent = ex.label;
            if (ex.description) btn.title = ex.description;
            btn.addEventListener('click', () => loadCExample(ex.name));
            exampleContent.appendChild(btn);
        }
    };
    addSection('Devices (Core-C)', devices);
    addSection('Core-C Examples', others);
}

async function loadCExample(name) {
    closeExamplesModal();
    try {
        const res = await fetch(`${API}/compiler/examples/${name}`);
        const data = await res.json();
        if (data.error) {
            console.error('Example load error:', data.error);
            return;
        }
        switchInputMode('c');
        if (window.CompilerTab && CompilerTab.loadSource) {
            CompilerTab.loadSource(data.content);
        } else {
            progInput.value = data.content;
        }
        hideProgramListing();
    } catch (err) {
        console.error('Failed to load Core-C example:', err);
    }
}

async function loadExample(filepath) {
    closeExamplesModal();
    try {
        const res = await fetch(`${API}/examples/${filepath}`);
        const data = await res.json();
        if (data.error) {
            console.error('Example load error:', data.error);
            return;
        }
        // Switch mode FIRST: leaving C mode swaps buffers via onLeaveMode,
        // which would otherwise clobber the freshly loaded example.
        switchInputMode('asm');
        progInput.value = data.content;
        hideProgramListing();
    } catch (err) {
        console.error('Failed to load example:', err);
    }
}

// ── Resizable sidebar ────────────────────────────────────────────
(function initResize() {
    let startX, startW;
    resizeHandle.addEventListener('mousedown', (e) => {
        e.preventDefault();
        startX = e.clientX;
        startW = sidebar.offsetWidth;
        resizeHandle.classList.add('active');
        document.addEventListener('mousemove', onMouseMove);
        document.addEventListener('mouseup', onMouseUp);
    });
    function onMouseMove(e) {
        const newW = Math.min(600, Math.max(200, startW + (e.clientX - startX)));
        sidebar.style.width = newW + 'px';
    }
    function onMouseUp() {
        resizeHandle.classList.remove('active');
        document.removeEventListener('mousemove', onMouseMove);
        document.removeEventListener('mouseup', onMouseUp);
    }
})();

// ── Full-screen editor ───────────────────────────────────────────
btnExpand.addEventListener('click', () => openFullscreenEditor());
btnFsSave.addEventListener('click', () => closeFullscreenEditor(true));
btnFsCancel.addEventListener('click', () => closeFullscreenEditor(false));

function openFullscreenEditor() {
    fsTextarea.value = progInput.value;
    fsOverlay.classList.add('active');
    updateFsLineNumbers();
    fsTextarea.focus();
}

function closeFullscreenEditor(save) {
    if (save) {
        progInput.value = fsTextarea.value;
    }
    fsOverlay.classList.remove('active');
}

function updateFsLineNumbers() {
    const count = fsTextarea.value.split('\n').length;
    let html = '';
    for (let i = 1; i <= count; i++) html += i + '\n';
    fsLineNums.textContent = html;
}

fsTextarea.addEventListener('input', updateFsLineNumbers);
fsTextarea.addEventListener('scroll', () => {
    fsLineNums.scrollTop = fsTextarea.scrollTop;
});

// ── Memory panel collapse (declutter; collapsed by default, persisted) ──
function setMemCollapsed(collapsed) {
    memPanel.classList.toggle('collapsed', collapsed);
    btnMemToggle.setAttribute('aria-expanded', String(!collapsed));
    localStorage.setItem('cpu_sim_mem_collapsed', collapsed ? '1' : '0');
}
btnMemToggle.addEventListener('click', () =>
    setMemCollapsed(!memPanel.classList.contains('collapsed')));
// Restore prior choice; default collapsed when unset.
setMemCollapsed(localStorage.getItem('cpu_sim_mem_collapsed') !== '0');

// ── Help menu (Instruction Help / Program Help / Tour) ──────────
// The list is a body-level fixed popover (see the template) so it renders
// above the page; anchor it to the trigger button whenever it opens.
function positionHelpMenu() {
    if (!helpMenuList || helpMenuList.hidden || !btnHelp) return;
    const r = btnHelp.getBoundingClientRect();
    const w = helpMenuList.offsetWidth;
    const h = helpMenuList.offsetHeight;
    const left = Math.min(Math.max(4, r.right - w), Math.max(4, window.innerWidth - w - 4));
    let top = r.bottom + 6;
    if (top + h > window.innerHeight - 4) top = Math.max(4, r.top - h - 6);
    helpMenuList.style.left = left + 'px';
    helpMenuList.style.top = top + 'px';
    helpMenuList.style.right = 'auto';
    helpMenuList.style.bottom = 'auto';
}

function setHelpMenu(open) {
    if (!helpMenuList || !btnHelp) return;
    helpMenuList.hidden = !open;
    btnHelp.setAttribute('aria-expanded', String(open));
    helpMenu.classList.toggle('open', open);
    if (open) positionHelpMenu();
}

if (btnHelp && helpMenuList) {
    btnHelp.addEventListener('click', (e) => {
        e.stopPropagation();
        setHelpMenu(helpMenuList.hidden);
    });
    if (helpInstructions) {
        helpInstructions.addEventListener('click', () => {
            setHelpMenu(false);
            toggleCheatsheet(true);
        });
    }
    if (helpProgram) {
        helpProgram.addEventListener('click', () => {
            setHelpMenu(false);
            setProgramHelpOpen(true);
        });
    }
    document.addEventListener('click', (e) => {
        if (!helpMenuList.hidden
                && !helpMenu.contains(e.target)
                && !helpMenuList.contains(e.target)) {
            setHelpMenu(false);
        }
    });
    window.addEventListener('resize', positionHelpMenu);
    window.addEventListener('scroll', positionHelpMenu, true);
}

// ── Program Help floating window ────────────────────────────────
let programHelpOpen = false;
let programHelpDrag = null;
let programHelpZ = 320;

function bringProgramHelpFront() {
    if (!programHelpWindow) return;
    programHelpWindow.style.zIndex = String(++programHelpZ);
}

function clampProgramHelpWindow() {
    if (!programHelpWindow) return;
    const r = programHelpWindow.getBoundingClientRect();
    const maxX = Math.max(4, window.innerWidth - r.width - 6);
    const maxY = Math.max(4, window.innerHeight - r.height - 6);
    programHelpWindow.style.left = Math.min(maxX, Math.max(4, r.left)) + 'px';
    programHelpWindow.style.top = Math.min(maxY, Math.max(4, r.top)) + 'px';
    programHelpWindow.style.right = 'auto';
    programHelpWindow.style.bottom = 'auto';
}

function setProgramHelpOpen(open) {
    if (!programHelpWindow) return;
    programHelpOpen = open;
    programHelpWindow.classList.toggle('open', open);
    if (open) {
        bringProgramHelpFront();
        clampProgramHelpWindow();
    }
}

// Program Help content is localized by GET /program-help; the same payload
// carries the Help-menu labels, so the whole help surface follows one language.
const HELP_ALLOWED_TAG = /&lt;(\/?)(strong|em|code|kbd)&gt;/g;
let programHelpLanguage = localStorage.getItem('cpu_sim_lang') || 'en';

// Escape everything, then re-enable only the four tags translators may use.
function renderHelpMarkup(text) {
    return escapeCheatsheetHtml(text).replace(HELP_ALLOWED_TAG, '<$1$2>');
}

function renderProgramHelp(data) {
    if (!programHelpBody) return;
    const sections = Array.isArray(data.sections) ? data.sections : [];
    let html = '';
    for (const section of sections) {
        html += `<section class="help-section"><h3>${escapeCheatsheetHtml(section.title || '')}</h3>`;
        let list = null;
        for (const item of (section.items || [])) {
            const listTag = item.type === 'step' ? 'ol'
                : item.type === 'bullet' ? 'ul' : null;
            if (listTag !== list) {
                if (list) html += `</${list}>`;
                if (listTag) html += `<${listTag}>`;
                list = listTag;
            }
            if (listTag) html += `<li>${renderHelpMarkup(item.text || '')}</li>`;
            else html += `<p>${renderHelpMarkup(item.text || '')}</p>`;
        }
        if (list) html += `</${list}>`;
        html += '</section>';
    }
    const loading = (data.ui && data.ui.loading) || 'Loading help…';
    programHelpBody.innerHTML = html
        || `<p class="help-loading">${escapeCheatsheetHtml(loading)}</p>`;
}

function populateProgramHelpLanguages(languages, current) {
    if (!programHelpLangSel || !Array.isArray(languages)) return;
    const signature = languages.map(l => l.code).join(',');
    if (programHelpLangSel.dataset.signature !== signature) {
        programHelpLangSel.innerHTML = '';
        for (const l of languages) {
            const opt = document.createElement('option');
            opt.value = l.code;
            opt.textContent = (l.native_name && l.native_name !== l.name)
                ? `${l.name} (${l.native_name})` : (l.name || l.code);
            programHelpLangSel.appendChild(opt);
        }
        programHelpLangSel.dataset.signature = signature;
    }
    programHelpLangSel.value = current || 'en';
}

function applyProgramHelp(data) {
    const ui = data.ui || {};
    const menu = data.menu || {};
    if (programHelpTitle) programHelpTitle.textContent = ui.title || 'Program Help';
    if (programHelpLangLbl) {
        programHelpLangLbl.textContent = ui.language_label || 'Language';
    }
    document.querySelectorAll('[data-help-label]').forEach((el) => {
        const label = menu[el.dataset.helpLabel];
        if (label) el.textContent = label;
    });
    populateProgramHelpLanguages(data.languages, data.language);
    renderProgramHelp(data);
}

async function loadProgramHelp(lang) {
    const requested = lang || programHelpLanguage;
    try {
        const res = await fetch(`${API}/program-help?lang=${encodeURIComponent(requested)}`);
        const data = await res.json();
        if (data.error) {
            // One English retry (mirrors loadCheatsheet). Do not persist the
            // fallback: the saved language may still work for other help.
            if (res.status === 400 && requested !== 'en') {
                return loadProgramHelp('en');
            }
            console.error('Program help error:', data.error);
            return;
        }
        programHelpLanguage = data.language || 'en';
        applyProgramHelp(data);
    } catch (e) {
        console.error('Program help load failed:', e);
    }
}

if (programHelpLangSel) {
    programHelpLangSel.addEventListener('change', () => {
        const lang = programHelpLangSel.value || 'en';
        programHelpLanguage = lang;
        cheatsheetLang = lang;
        componentHelpLanguage = lang;
        localStorage.setItem('cpu_sim_lang', lang);
        // Keep the other help surfaces on the same language.
        loadProgramHelp(lang);
        loadCheatsheet();
        loadComponentHelp(lang);
    });
}

loadProgramHelp();

if (programHelpWindow) {
    if (btnCloseProgramHelp) {
        btnCloseProgramHelp.addEventListener('click', () => setProgramHelpOpen(false));
    }
    programHelpWindow.addEventListener('pointerdown', bringProgramHelpFront);
    const helpHeader = programHelpWindow.querySelector('[data-help-drag]');
    if (helpHeader) {
        helpHeader.addEventListener('pointerdown', (e) => {
            if (e.button !== 0 || e.target.closest('button, input, label')) return;
            const r = programHelpWindow.getBoundingClientRect();
            programHelpWindow.style.left = r.left + 'px';
            programHelpWindow.style.top = r.top + 'px';
            programHelpWindow.style.right = 'auto';
            programHelpWindow.style.bottom = 'auto';
            programHelpDrag = {dx: e.clientX - r.left, dy: e.clientY - r.top};
            document.body.classList.add('program-help-dragging');
            e.preventDefault();
        });
    }
    document.addEventListener('pointermove', (e) => {
        if (!programHelpDrag) return;
        const r = programHelpWindow.getBoundingClientRect();
        const maxX = Math.max(4, window.innerWidth - r.width - 4);
        const maxY = Math.max(4, window.innerHeight - r.height - 4);
        programHelpWindow.style.left = Math.min(maxX, Math.max(4, e.clientX - programHelpDrag.dx)) + 'px';
        programHelpWindow.style.top = Math.min(maxY, Math.max(4, e.clientY - programHelpDrag.dy)) + 'px';
    });
    document.addEventListener('pointerup', () => {
        if (!programHelpDrag) return;
        programHelpDrag = null;
        document.body.classList.remove('program-help-dragging');
    });
    document.addEventListener('pointercancel', () => {
        programHelpDrag = null;
        document.body.classList.remove('program-help-dragging');
    });
}

// ── Cheat sheet ──────────────────────────────────────────────────
btnCloseCS.addEventListener('click', () => toggleCheatsheet(false));
cheatOverlay.addEventListener('click', () => toggleCheatsheet(false));

function toggleCheatsheet(show) {
    cheatPanel.classList.toggle('active', show);
    cheatOverlay.classList.toggle('active', show);
}

// Escape quotes too: unlike the listing helper below, these values can come
// from translator-supplied locale files.
function escapeCheatsheetHtml(value) {
    return String(value ?? '').replace(/[&<>"']/g, c => ({
        '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    })[c]);
}

async function loadCheatsheet() {
    try {
        const lang = encodeURIComponent(cheatsheetLang || 'en');
        const res = await fetch(`${API}/cheatsheet/${currentISA}?lang=${lang}`);
        const data = await res.json();
        if (data.error) {
            // A stale saved language (or a removed locale file) must not leave
            // the panel blank: fall back to English once.
            if (res.status === 400 && cheatsheetLang !== 'en') {
                cheatsheetLang = 'en';
                localStorage.setItem('cpu_sim_lang', 'en');
                return loadCheatsheet();
            }
            console.error('Cheatsheet error:', data.error);
            return;
        }
        cheatsheetLang = data.language || 'en';
        localStorage.setItem('cpu_sim_lang', cheatsheetLang);
        const ui = data.ui || {};
        const isaLabel = currentISA.toUpperCase();
        cheatTitle.textContent = `${isaLabel} \u00b7 ${ui.title || 'Instruction Reference'}`;
        cheatSubtitle.textContent = (ui.subtitle || '')
            .replace('{isa}', isaLabel)
            .replace('{count}', String(data.instructions.length));
        cheatLangLbl.textContent = ui.language_label || 'Language';
        populateCheatsheetLanguages(data.languages, cheatsheetLang);
        renderCheatsheet(data.instructions, ui);
    } catch (e) {
        console.error('Cheatsheet load failed:', e);
    }
}

function populateCheatsheetLanguages(languages, current) {
    if (!Array.isArray(languages) || !cheatLang) return;
    const signature = languages.map(l => l.code).join(',');
    if (cheatLang.dataset.signature !== signature) {
        cheatLang.innerHTML = '';
        for (const l of languages) {
            const opt = document.createElement('option');
            opt.value = l.code;
            opt.textContent = (l.native_name && l.native_name !== l.name)
                ? `${l.name} (${l.native_name})` : (l.name || l.code);
            cheatLang.appendChild(opt);
        }
        cheatLang.dataset.signature = signature;
    }
    cheatLang.value = current;
}

function renderCheatsheet(instructions, ui) {
    ui = ui || {};
    const grouped = {};
    instructions.forEach(instr => {
        if (!grouped[instr.category]) grouped[instr.category] = [];
        grouped[instr.category].push(instr);
    });
    const exampleLabel = ui.example_label || 'Example';

    let html = '';
    for (const [cat, instrs] of Object.entries(grouped)) {
        html += `<div class="cheatsheet-category"><h3>${escapeCheatsheetHtml(cat)}</h3>`;
        for (const i of instrs) {
            html += `<div class="cheatsheet-entry">
                <span class="cheatsheet-mnemonic">${escapeCheatsheetHtml(i.mnemonic)}</span>
                <span class="cheatsheet-syntax">${escapeCheatsheetHtml(i.syntax)}</span>
                <div class="cheatsheet-desc">${escapeCheatsheetHtml(i.description)}</div>`;
            if (i.details) {
                html += `<div class="cheatsheet-details">${escapeCheatsheetHtml(i.details)}</div>`;
            }
            if (i.example) {
                html += `<div class="cheatsheet-example"><span class="cheatsheet-example__label">${escapeCheatsheetHtml(exampleLabel)}:</span> <code>${escapeCheatsheetHtml(i.example)}</code></div>`;
            }
            html += '</div>';
        }
        html += '</div>';
    }
    cheatContent.innerHTML = html;
}

if (cheatLang) {
    cheatLang.addEventListener('change', () => {
        cheatsheetLang = cheatLang.value || 'en';
        localStorage.setItem('cpu_sim_lang', cheatsheetLang);
        loadCheatsheet();
        // Keep Program Help and the detail-panel help on the same language.
        programHelpLanguage = cheatsheetLang;
        loadProgramHelp(programHelpLanguage);
        componentHelpLanguage = cheatsheetLang;
        loadComponentHelp(componentHelpLanguage);
    });
}

// ── Lanes control ────────────────────────────────────────────────
lanesSlider.addEventListener('input', () => {
    numLanes = parseInt(lanesSlider.value);
    lanesValue.textContent = numLanes;
    localStorage.setItem('cpu_sim_lanes', numLanes);
    loadTopology();
});

// ── ISA / Model change handlers ─────────────────────────────────
isaSel.value = currentISA;
modelSel.value = currentModel;
lanesSlider.value = numLanes;
lanesValue.textContent = numLanes;

isaSel.addEventListener('change', async () => {
    currentISA = isaSel.value;
    localStorage.setItem('cpu_sim_isa', currentISA);
    try {
        const res = await fetch(`${API}/isa/${currentISA}`);
        const info = await res.json();
        currentRegNames = info.reg_names;
        currentProgramFormat = info.program_format;
        if (currentInputMode === 'c') {
            // In Source (C) mode the editor holds C source, not a demo program —
            // leave it as-is; just refresh which toolchains apply to the new ISA.
            if (typeof CompilerTab !== 'undefined' && CompilerTab.onEnterMode) {
                CompilerTab.onEnterMode();
            }
        } else if (currentInputMode === 'asm' && info.demo_program_asm) {
            progInput.value = info.demo_program_asm;
        } else {
            progInput.value = info.demo_program_text;
        }
    } catch (e) {
        console.error('Failed to load ISA info:', e);
    }
    cycleData = [];
    currentCycle = 0;
    hideProgramListing();
    updatePanelVisibility();
    if (exampleOverlay.classList.contains('active')) renderExampleModal();
    await loadTopology();
    loadCheatsheet();
});

modelSel.addEventListener('change', async () => {
    currentModel = modelSel.value;
    localStorage.setItem('cpu_sim_model', currentModel);
    cycleData = [];
    currentCycle = 0;
    hideProgramListing();
    updatePanelVisibility();
    await loadTopology();
});

function updatePanelVisibility() {
    pipePanel.style.display = (currentModel === 'pipeline') ? 'block' : 'none';
    oooPanel.style.display = currentModel === 'ooo' ? 'block' : 'none';
    lanesControl.style.display = currentModel === 'superscalar' ? 'flex' : 'none';
    if (wireLayerControl) {
        wireLayerControl.style.display = currentModel === 'ooo' ? 'flex' : 'none';
    }
    if (cfgPanel) cfgPanel.style.display = (currentModel === 'configurable') ? 'block' : 'none';
    if (scNote) scNote.style.display = (currentModel === 'single_cycle') ? 'block' : 'none';
    cacheSyncTimingAvailability();
    // The cycle-budget readout needs the settled cycle count, so the
    // Configurable model runs to completion by default.
    if (currentModel === 'configurable' && autoCyclesChk && !autoCyclesChk.checked) {
        autoCyclesChk.checked = true;
    }
    if (typeof updateBpStageVisibility === 'function') updateBpStageVisibility();
}

// ── Configurable model: cycle-budget knobs ───────────────────────
const CFG_PRESETS = {
    single:    { alu: 1, load: 1, store: 1, branch: 1 },
    fetdecexe: { alu: 3, load: 4, store: 4, branch: 3 },
};
function cfgCosts() {
    const c = {};
    cfgRanges.forEach(r => { c[r.dataset.class] = parseInt(r.value, 10) || 1; });
    return c;
}
function cfgSyncLabels() {
    cfgRanges.forEach(r => {
        const v = document.querySelector(`.cfg-knob__val[data-val="${r.dataset.class}"]`);
        if (v) v.textContent = r.value;
    });
    const cur = cfgCosts();
    cfgPresets.forEach(btn => {
        const p = CFG_PRESETS[btn.dataset.preset] || {};
        const match = Object.keys(p).every(k => p[k] === cur[k]);
        btn.classList.toggle('cfg-preset--active', match);
    });
}
function updateCfgReadout(tm) {
    if (!tm) return;
    if (cfgCyclesOut) cfgCyclesOut.textContent = (tm.cycles != null) ? tm.cycles : '—';
    if (cfgPeriodOut) cfgPeriodOut.textContent = (tm.clock_period != null) ? tm.clock_period.toFixed(2) : '—';
    if (cfgTimeOut)   cfgTimeOut.textContent = (tm.total_time != null) ? Math.round(tm.total_time) : '—';
}
cfgRanges.forEach(r => {
    r.addEventListener('input', cfgSyncLabels);   // live label + preset highlight
    r.addEventListener('change', () => {          // re-run on release
        if (currentModel === 'configurable' && cycleData.length) runSimulation();
    });
});
cfgPresets.forEach(btn => {
    btn.addEventListener('click', () => {
        const p = CFG_PRESETS[btn.dataset.preset];
        if (!p) return;
        cfgRanges.forEach(r => { r.value = p[r.dataset.class]; });
        cfgSyncLabels();
        if (currentModel === 'configurable' && cycleData.length) runSimulation();
    });
});
cfgSyncLabels();


// ── Data cache panel ─────────────────────────────────────────────
// Geometry knobs are log2 sliders (only powers of two are legal, since the
// index/offset are bit-slices), so the slider value is an EXPONENT and the
// label shows the real number. `/cache/policies` supplies the legal value
// lists, so the server stays the single source of truth for the limits.
let cacheMeta = null;                  // /cache/policies payload
const CACHE_PRESETS = {
    tiny:    { size_kb: 1,  line_bytes: 16, assoc: 1, miss_penalty: 10 },
    typical: { size_kb: 8,  line_bytes: 64, assoc: 4, miss_penalty: 10 },
    big:     { size_kb: 64, line_bytes: 64, assoc: 8, miss_penalty: 30 },
};
const CACHE_LOG_KNOBS = ['size_kb', 'line_bytes', 'assoc'];

function cacheKnob(key) {
    return document.querySelector(`[data-cache="${key}"]`);
}
function cacheChoices(key) {
    return (cacheMeta && cacheMeta.choices && cacheMeta.choices[key]) || null;
}
/** Real value for a knob (de-log for the geometry sliders). */
function cacheKnobValue(key) {
    const el = cacheKnob(key);
    if (!el) return null;
    const raw = parseInt(el.value, 10) || 0;
    if (!CACHE_LOG_KNOBS.includes(key)) return raw;
    const choices = cacheChoices(key);
    if (!choices) return Math.pow(2, raw);
    return choices[Math.max(0, Math.min(raw, choices.length - 1))];
}
function cacheSetKnob(key, realValue) {
    const el = cacheKnob(key);
    if (!el) return;
    if (!CACHE_LOG_KNOBS.includes(key)) { el.value = realValue; return; }
    const choices = cacheChoices(key);
    const idx = choices ? choices.indexOf(realValue) : Math.log2(realValue);
    if (idx >= 0) el.value = idx;
}
function cacheFmt(key, v) {
    if (key === 'size_kb')    return v >= 1024 ? `${v / 1024}M` : `${v}K`;
    if (key === 'line_bytes') return `${v}B`;
    return String(v);
}
function cacheSyncLabels() {
    cacheRanges.forEach(r => {
        const key = r.dataset.cache;
        const out = document.querySelector(`[data-cache-val="${key}"]`);
        if (out) out.textContent = cacheFmt(key, cacheKnobValue(key));
    });
    // Highlight a preset only when every one of its fields matches.
    cachePresetBtns.forEach(btn => {
        const p = CACHE_PRESETS[btn.dataset.cachePreset] || {};
        const match = Object.keys(p).every(k => p[k] === cacheKnobValue(k));
        btn.classList.toggle('cfg-preset--active', match);
    });
    cacheValidateGeometry();
}
/** A cache must have at least `assoc` lines; grey out the knob when not. */
function cacheValidateGeometry() {
    const lines = (cacheKnobValue('size_kb') * 1024) / cacheKnobValue('line_bytes');
    const bad = lines < cacheKnobValue('assoc');
    const el = cacheKnob('assoc');
    if (el) el.classList.toggle('cfg-range--invalid', bad);
    return !bad;
}
/** Timing is only wired on some models — reflect that instead of failing later. */
function cacheSyncTimingAvailability() {
    if (!cacheTimingWrap || !cacheTimingChk) return;
    const models = (cacheMeta && cacheMeta.timing_models) || ['single_cycle'];
    const ok = models.includes(currentModel);
    cacheTimingWrap.classList.toggle('cache-timing--off', !ok);
    cacheTimingChk.disabled = !ok;
    if (!ok) cacheTimingChk.checked = false;
    if (cacheTimingNote) {
        cacheTimingNote.textContent = ok
            ? ''
            : `Cycle-accurate stalling is not wired for the ${currentModel} model yet — `
              + `statistics below are still exact.`;
    }
}
/** The `cache` field for POST /simulate, or null when disabled. */
function cacheRequestConfig() {
    if (!cacheEnableChk || !cacheEnableChk.checked) return null;
    if (!cacheValidateGeometry()) return null;
    return {
        size_kb:      cacheKnobValue('size_kb'),
        line_bytes:   cacheKnobValue('line_bytes'),
        assoc:        cacheKnobValue('assoc'),
        miss_penalty: cacheKnobValue('miss_penalty'),
        policy:       cachePolicySel ? cachePolicySel.value : 'lru',
        write_policy: cacheWriteSel ? cacheWriteSel.value : 'write_back',
        timing_enabled: !!(cacheTimingChk && cacheTimingChk.checked
                           && !cacheTimingChk.disabled),
    };
}
function cacheSetText(id, value) {
    const el = document.getElementById(id);
    if (el) el.textContent = value;
}
/** End-of-run summary (from /simulate's cache_stats). */
function updateCacheReadout(cs) {
    if (!cs || !cs.stats) {
        ['cache-accesses', 'cache-hitmiss', 'cache-evict', 'cache-stall',
         'cache-hitrate'].forEach(id => cacheSetText(id, '—'));
        return;
    }
    const s = cs.stats;
    cacheSetText('cache-accesses', s.accesses);
    cacheSetText('cache-hitmiss', `${s.hits} / ${s.misses}`);
    cacheSetText('cache-evict', `${s.evictions} / ${s.writebacks}`);
    cacheSetText('cache-stall', cs.timing_enabled ? s.stall_cycles : '—');
    cacheSetText('cache-hitrate',
        s.accesses ? `${(s.hit_rate * 100).toFixed(1)}%` : '—');
}
/** Per-cycle set array — draws the set this cycle's access touched. */
function updateCacheView(state) {
    if (!cacheWaysEl) return;
    const dmem = state && state.dmem;
    const cache = dmem && dmem.cache;
    if (!cache) { cacheWaysEl.innerHTML = ''; return; }

    const result = dmem.cache_result || 'IDLE';
    if (cacheSetResult) {
        cacheSetResult.textContent = result;
        cacheSetResult.className = 'cache-badge'
            + (result === 'HIT' ? ' cache-badge--hit'
             : result === 'MISS' ? ' cache-badge--miss' : '');
    }
    if (cacheSetLabel) {
        const nsets = cache.config ? cache.config.num_sets : '?';
        cacheSetLabel.textContent = (cache.focus_set != null)
            ? `Set ${cache.focus_set} / ${nsets}` : 'Set —';
    }

    // Which way did this cycle land in, and did it evict?
    const last = dmem.last_access;
    const lastList = Array.isArray(last) ? last : (last ? [last] : []);
    const activeWays = new Set(lastList.filter(a => a.set === cache.focus_set)
                                       .map(a => a.way));
    const evictedWays = new Set(lastList.filter(a => a.evicted && a.set === cache.focus_set)
                                        .map(a => a.way));

    cacheWaysEl.innerHTML = (cache.ways || []).map(w => {
        const cls = ['cache-way'];
        if (w.valid) cls.push('cache-way--valid');
        if (w.dirty) cls.push('cache-way--dirty');
        if (evictedWays.has(w.way)) cls.push('cache-way--evicted');
        else if (activeWays.has(w.way)) cls.push('cache-way--active');
        if (w.valid && w.age === 0) cls.push('cache-way--lru');
        const tag = w.valid ? `tag 0x${w.tag.toString(16)}` : 'empty';
        return `<div class="${cls.join(' ')}">`
             + `<span class="cache-way__idx">w${w.way}</span>`
             + `<span class="cache-way__tag">${tag}</span>`
             + `<span class="cache-way__flags">`
             + `<span class="cache-way__flag cache-way__flag--v">V</span>`
             + `<span class="cache-way__flag cache-way__flag--d">D</span>`
             + `<span class="cache-way__age">${w.valid ? 'age ' + w.age : ''}</span>`
             + `</span></div>`;
    }).join('');
}
/** Populate the policy dropdowns from the server's discovered list. */
async function loadCacheMeta() {
    try {
        const res = await fetch(`${API}/cache/policies`);
        cacheMeta = await res.json();
    } catch (e) {
        console.warn('cache policy catalog unavailable', e);
        return;
    }
    CACHE_LOG_KNOBS.forEach(key => {
        const choices = cacheChoices(key);
        const el = cacheKnob(key);
        if (choices && el) { el.min = 0; el.max = choices.length - 1; }
    });
    if (cachePolicySel) {
        cachePolicySel.innerHTML = (cacheMeta.policies || [])
            .map(p => `<option value="${p.name}" title="${p.description}">${p.label}</option>`)
            .join('');
        cachePolicySel.value = (cacheMeta.defaults || {}).policy || 'lru';
    }
    if (cacheWriteSel) {
        cacheWriteSel.innerHTML = (cacheMeta.write_policies || [])
            .map(w => `<option value="${w}">${w.replace('_', '-')}</option>`).join('');
        cacheWriteSel.value = (cacheMeta.defaults || {}).write_policy || 'write_back';
    }
    const d = cacheMeta.defaults || {};
    Object.keys(CACHE_PRESETS.typical).forEach(k => {
        if (d[k] != null) cacheSetKnob(k, d[k]);
    });
    cacheSyncLabels();
    cacheSyncTimingAvailability();
}

if (cacheEnableChk) {
    cacheEnableChk.addEventListener('change', () => {
        if (cacheBody) {
            cacheBody.style.display = cacheEnableChk.checked ? 'block' : 'none';
        }
        if (!cacheEnableChk.checked) updateCacheReadout(null);
        if (cycleData.length) runSimulation();
    });
}
cacheRanges.forEach(r => {
    r.addEventListener('input', cacheSyncLabels);
    r.addEventListener('change', () => { if (cycleData.length) runSimulation(); });
});
cachePresetBtns.forEach(btn => {
    btn.addEventListener('click', () => {
        const p = CACHE_PRESETS[btn.dataset.cachePreset];
        if (!p) return;
        Object.keys(p).forEach(k => cacheSetKnob(k, p[k]));
        cacheSyncLabels();
        if (cycleData.length) runSimulation();
    });
});
[cachePolicySel, cacheWriteSel, cacheTimingChk].forEach(el => {
    if (el) el.addEventListener('change', () => { if (cycleData.length) runSimulation(); });
});
const cacheMetaReady = loadCacheMeta();

// ── Wire-layer toggles (OoO renderer declutter) ──────────────────
// Each chip persists to localStorage key cpu_sim_ooo_layer_<name>; visible by
// default when unset. applyWireLayers() re-reads + re-applies the saved state
// after every OoO (re)render, since renderLayout rebuilds the wire DOM.
function _layerStorageKey(name) { return `cpu_sim_ooo_layer_${name}`; }

function _layerVisibleSaved(name) {
    const v = localStorage.getItem(_layerStorageKey(name));
    return v === null ? true : (v === '1' || v === 'true');
}

function applyWireLayers() {
    if (!layoutEngine || typeof layoutEngine.setLayerVisible !== 'function') return;
    for (const name of _WIRE_LAYERS) {
        const visible = _layerVisibleSaved(name);
        wireLayerChips.forEach(cb => {
            if (cb.dataset.layer === name) cb.checked = visible;
        });
        layoutEngine.setLayerVisible(name, visible);
    }
}

wireLayerChips.forEach(cb => {
    cb.addEventListener('change', () => {
        const name = cb.dataset.layer;
        const on = cb.checked;
        localStorage.setItem(_layerStorageKey(name), on ? '1' : '0');
        if (layoutEngine && typeof layoutEngine.setLayerVisible === 'function') {
            layoutEngine.setLayerVisible(name, on);
        }
    });
});

function getPresetName() {
    return `${isaSel.value}/${modelSel.value}`;
}

// ── Layout selection ─────────────────────────────────────────────
function getLayoutForModel(model) {
    const isa = isaSel.value;
    try {
        if ((model === 'single_cycle' || model === 'configurable') && window.getSingleCycleLayout) {
            return window.getSingleCycleLayout(isa);
        }
        if (model === 'pipeline' && window.getPipelineLayout) {
            return window.getPipelineLayout(isa);
        }
        if (model === 'superscalar' && window.getSuperscalarLayout) {
            return window.getSuperscalarLayout(numLanes, isa);
        }
        if (model === 'ooo' && window.getOoOLayout) {
            return window.getOoOLayout(isa);
        }
        if (model === 'multicycle' && window.getMulticycleLayout) {
            return window.getMulticycleLayout(isa);
        }
    } catch (e) {
        console.warn('Layout template error, falling back to auto:', e);
    }
    return null;
}

// ── Topology rendering (fallback auto-layout) ────────────────────
function layoutNodes(nodes) {
    const rows = {};
    nodes.forEach(n => {
        const row = CATEGORY_ROW[n.category] !== undefined ? CATEGORY_ROW[n.category] : 2;
        if (!rows[row]) rows[row] = [];
        rows[row].push(n);
    });
    const sortedRows = Object.keys(rows).sort((a, b) => a - b);
    sortedRows.forEach((rowIdx, ri) => {
        rows[rowIdx].forEach((n, ci) => {
            n.x = PAD + ci * (NODE_W + H_GAP);
            n.y = PAD + ri * (NODE_H + V_GAP + 60);
        });
    });
    return nodes;
}

function renderTopologyFallback(topo) {
    topology = topo;
    svg.selectAll('*').remove();

    const width = svg.node().parentElement.clientWidth;
    const height = svg.node().parentElement.clientHeight;
    svg.attr('viewBox', `0 0 ${width} ${height}`);

    const defs = svg.append('defs');
    defs.append('marker')
        .attr('id', 'arrowhead')
        .attr('viewBox', '0 0 10 7')
        .attr('refX', 10).attr('refY', 3.5)
        .attr('markerWidth', 8).attr('markerHeight', 6)
        .attr('orient', 'auto')
        .append('path').attr('d', 'M0,0 L10,3.5 L0,7 Z');

    const nodes = layoutNodes(topo.nodes);
    const nodeMap = {};
    nodes.forEach(n => nodeMap[n.id] = n);

    const g = svg.append('g').attr('class', 'canvas');
    svg.call(d3.zoom().scaleExtent([0.3, 3]).on('zoom', e => {
        g.attr('transform', e.transform);
    }));

    const edgeG = g.selectAll('.edge').data(topo.edges).enter()
        .append('g').attr('class', 'edge');
    edgeG.each(function(d) {
        const src = nodeMap[d.from.split('.')[0]];
        const dst = nodeMap[d.to.split('.')[0]];
        if (!src || !dst) return;
        const x1 = src.x + NODE_W, y1 = src.y + NODE_H / 2;
        const x2 = dst.x, y2 = dst.y + NODE_H / 2;
        if (x1 <= x2) {
            d3.select(this).append('line')
                .attr('x1', x1).attr('y1', y1)
                .attr('x2', x2).attr('y2', y2)
                .attr('marker-end', 'url(#arrowhead)');
        } else {
            const midY = Math.max(y1, y2) + NODE_H + 20;
            d3.select(this).append('path')
                .attr('d', `M${x1},${y1} L${x1+20},${y1} L${x1+20},${midY} L${x2-20},${midY} L${x2-20},${y2} L${x2},${y2}`)
                .attr('marker-end', 'url(#arrowhead)');
        }
    });

    const nodeG = g.selectAll('.node').data(nodes).enter()
        .append('g')
        .attr('class', d => `node node--${d.category}`)
        .attr('data-id', d => d.id)
        .attr('transform', d => `translate(${d.x},${d.y})`);
    nodeG.append('rect').attr('width', NODE_W).attr('height', NODE_H);
    nodeG.append('text').attr('class', 'node-label')
        .attr('x', NODE_W / 2).attr('y', 22).text(d => d.label);
    nodeG.append('text').attr('class', 'node-detail')
        .attr('x', NODE_W / 2).attr('y', 42).text('');

    const tooltip = d3.select('body').selectAll('.cpu-tooltip').data([0]).join('div')
        .attr('class', 'cpu-tooltip').style('display', 'none');
    nodeG.on('mouseenter', function(event, d) {
        if (!cycleData.length) return;
        const state = cycleData[currentCycle]?.[d.id];
        if (!state) return;
        let html = '<dl>';
        for (const [k, v] of Object.entries(state)) {
            if (k === 'registers' || k === 'memory' || k === 'memory_hi' || k === 'window') continue;
            html += `<dt>${k}</dt><dd>${typeof v === 'number' ? '0x' + (v >>> 0).toString(16) : v}</dd>`;
        }
        html += '</dl>';
        tooltip.html(html).style('display', 'block');
    })
    .on('mousemove', function(event) {
        tooltip.style('left', (event.pageX + 12) + 'px').style('top', (event.pageY - 10) + 'px');
    })
    .on('mouseleave', function() { tooltip.style('display', 'none'); });
}

// ── Render with layout engine or fallback ────────────────────────
function renderTopology(topo) {
    topology = topo;
    const layout = getLayoutForModel(topo.model || currentModel);
    // Tag the SVG so OoO-only CSS (active-path dim, bus styling) applies without
    // affecting the other 14 configs. LayoutEngine doesn't set a per-model class.
    if (svg && svg.node()) svg.classed('le-diagram--ooo', currentModel === 'ooo');

    if (layout && window.LayoutEngine) {
        try {
            if (!layoutEngine) {
                layoutEngine = new window.LayoutEngine(svg);
            }
            currentLayout = layout;
            layoutEngine.renderLayout(layout, null);
            // Re-apply saved wire-layer toggles once the OoO wire DOM is (re)built.
            if (currentModel === 'ooo') applyWireLayers();
            return;
        } catch (e) {
            console.warn('Layout engine error, falling back:', e);
        }
    }

    // Fallback to auto-layout
    currentLayout = null;
    renderTopologyFallback(topo);
}

// ── Cycle state display ──────────────────────────────────────────
function displayCycle(idx) {
    if (!cycleData.length) return;
    currentCycle = Math.max(0, Math.min(idx, cycleData.length - 1));
    slider.value = currentCycle;
    const state = cycleData[currentCycle];
    // A live window's indices are buffer-relative; `_cycle` is the absolute
    // clock. Finite traces carry the same numbers, so the label is identical.
    const absCycle = (state && typeof state._cycle === 'number')
        ? state._cycle : currentCycle;
    cycleLabel.textContent = `Cycle ${absCycle}`;

    // Update via layout engine or fallback
    if (layoutEngine && currentLayout) {
        const instrMap = buildInstrMap(state);
        layoutEngine.updateState(state, instrMap);
    } else {
        // Fallback: update node detail text
        svg.selectAll('.node').each(function(d) {
            const compState = state[d.id];
            if (!compState) return;
            d3.select(this).select('.node-detail').text(summarize(d.id, compState));
        });
        svg.selectAll('.node').classed('node--active', d => !!state[d.id]);
    }

    updateRegisters(state);
    updateFlags(state);
    updateMemoryView(state);
    if (fullMemOpen) renderFullMem(state);
    updateCacheView(state);
    renderConsole();
    if (window.DevicesUI && DevicesUI.render) DevicesUI.render(state, currentCycle);

    if (currentModel === 'pipeline') {
        updatePipelineView(state);
    } else if (currentModel === 'ooo') {
        updateOoOView(state);
    }

    // Update program listing badges
    if (listingVisible) {
        renderProgramListing(state);
    }

    // Update detail panel if open
    if (detailPanelOpen && detailCompId) {
        renderDetailContent(detailCompId, state);
    }
}

function summarize(compId, state) {
    if (compId === 'fetch')   return state.pc !== undefined ? `PC=${state.pc}` : '';
    if (compId === 'imem')    return state.data !== undefined ? `${state.data}` : '';
    if (compId === 'decode')  return `rd=${state.rd ?? '?'} ${state.alu_op || ''}`;
    if (compId === 'alu')     return state.result !== undefined ? `${state.result}` : '';
    if (compId === 'branch')  return state.branch_taken ? 'TAKEN' : '';
    if (compId === 'dmem')    return state.wen ? 'WRITE' : '';
    if (compId === 'wb')      return `${state.sel || ''}`;
    if (compId === 'bpred')   return String(state.prediction || '');
    if (compId === 'if_id')   return state.instr !== undefined ? `I=${state.instr}` : '';
    if (compId === 'id_ex')   return state.alu_op !== undefined ? `op=${state.alu_op}` : '';
    if (compId === 'ex_mem')  return state.alu_result !== undefined ? `R=${state.alu_result}` : '';
    if (compId === 'mem_wb')  return state.rd !== undefined ? `rd=${state.rd}` : '';
    if (compId === 'hazard_det') return state.stall === 'STALL' ? 'STALL' : '';
    if (compId === 'flags_reg')  return state.zero_out ? 'Z' : '';
    if (compId === 'rob')  return state.count !== undefined ? `entries=${state.count}` : '';
    if (compId === 'rs')   return state.exec_valid ? 'EXEC' : '';
    // Handle decode_0, decode_1 etc. for superscalar
    if (compId.startsWith('decode_')) return `rd=${state.rd ?? '?'}`;
    if (compId.startsWith('alu_'))   return state.result !== undefined ? `${state.result}` : '';
    return '';
}

// Registers of the cycle immediately BEFORE the one being displayed. Diffing
// against this (rather than the last-displayed view) keeps the change-highlight
// correct when the slider is scrubbed non-sequentially. Mirrors the memory view.
function prevCycleRegs() {
    if (currentCycle > 0 && cycleData[currentCycle - 1]) {
        const pr = cycleData[currentCycle - 1].regfile;
        if (pr && pr.registers) return pr.registers;
    }
    return null;
}

function updateRegisters(state) {
    const regState = state.regfile;
    if (!regState || !regState.registers) return;
    const regs = regState.registers;
    const prev = prevCycleRegs();

    let html = '';
    for (let i = 0; i < regs.length; i++) {
        const name = (currentRegNames.length > i) ? currentRegNames[i] : `r${i}`;
        const val = regs[i];
        const changed = prev && prev[i] !== val;
        html += `<div class="reg ${changed ? 'reg--changed' : ''}">`;
        html += `<span class="reg__name">${name}</span>`;
        html += `<span class="reg__val">${val}</span>`;
        html += '</div>';
    }
    regPanel.innerHTML = html;
}

// ── Condition flags (ARM NZCV / x86 EFLAGS) ──────────────────────
// RISC-V has no flags register. The ARM/x86 datapath models the zero,
// sign and signed-overflow flags; C/CF remains unmodeled (shown as —).
function flagsSource(state) {
    if (!state) return null;
    return state.committed_flags || state.flags_reg || null;
}

function flagsResultValue(flags) {
    const raw = flags.result;
    if (typeof raw === 'number') return raw >>> 0;
    if (typeof raw === 'string') {
        const n = parseInt(raw, 16);
        return Number.isFinite(n) ? (n >>> 0) : 0;
    }
    return 0;
}

function updateFlags(state) {
    if (!flagsSection) return;
    const flags = flagsSource(state);
    if (!flags || flags.zero === undefined) {
        flagsSection.style.display = 'none';
        return;
    }
    const isX86 = currentISA === 'x86';
    flagsSection.style.display = '';
    flagsTitle.textContent = isX86 ? 'EFLAGS' : 'NZCV';

    const result = flagsResultValue(flags);
    const zero = Number(flags.zero) ? 1 : 0;
    const overflow = Number(flags.overflow) ? 1 : 0;
    const negative = (result >>> 31) & 1;

    const prev = flagsSource(currentCycle > 0 ? cycleData[currentCycle - 1] : null);
    const prevNeg = prev ? ((flagsResultValue(prev) >>> 31) & 1) : null;
    const prevZero = prev ? (Number(prev.zero) ? 1 : 0) : null;
    const prevOverflow = prev ? (Number(prev.overflow) ? 1 : 0) : null;

    const changed = (now, before) => before !== null && before !== now;
    const bits = isX86
        ? [
            { name: 'SF', on: negative, was: prevNeg,
              desc: 'Sign flag: result is negative' },
            { name: 'ZF', on: zero, was: prevZero,
              desc: 'Zero flag: result is zero' },
            { name: 'CF', on: null, desc: 'Carry flag (not modeled by this simulator)' },
            { name: 'OF', on: overflow, was: prevOverflow,
              desc: 'Overflow flag: signed arithmetic overflow' },
        ]
        : [
            { name: 'N', on: negative, was: prevNeg,
              desc: 'Negative: result < 0' },
            { name: 'Z', on: zero, was: prevZero,
              desc: 'Zero: result = 0' },
            { name: 'C', on: null, desc: 'Carry (not modeled by this simulator)' },
            { name: 'V', on: overflow, was: prevOverflow,
              desc: 'Overflow: signed arithmetic overflow' },
        ];

    let html = '<div class="flags-chips">';
    for (const b of bits) {
        let cls = 'flag-chip';
        let val = '—';
        if (b.on !== null) {
            cls += b.on ? ' flag-chip--on' : ' flag-chip--off';
            if (changed(b.on, b.was)) cls += ' flag-chip--changed';
            val = b.on ? '1' : '0';
        } else {
            cls += ' flag-chip--na';
        }
        html += `<span class="${cls}" title="${b.desc}">${b.name}<b>${val}</b></span>`;
    }
    html += '</div>';
    html += '<div class="flags-meta"><span class="flags-meta__k">last flag-set result</span>'
          + `<span class="flags-meta__v">0x${result.toString(16).padStart(8, '0')}</span></div>`;
    flagsPanel.innerHTML = html;
}

// ── Pipeline view ────────────────────────────────────────────────
function updatePipelineView(state) {
    const stages = [
        { id: 'stage-if',  label: 'IF',  comp: 'fetch',  pipeReg: 'if_id' },
        { id: 'stage-id',  label: 'ID',  comp: 'decode', pipeReg: 'id_ex' },
        { id: 'stage-ex',  label: 'EX',  comp: 'alu',    pipeReg: 'ex_mem' },
        { id: 'stage-mem', label: 'MEM', comp: 'dmem',   pipeReg: 'mem_wb' },
        { id: 'stage-wb',  label: 'WB',  comp: 'wb',     pipeReg: null },
    ];
    stages.forEach(s => {
        const el = document.getElementById(s.id);
        if (!el) return;
        el.className = 'pipeline-stage';

        let info = '';
        const hazard = state['hazard_det'];
        if (hazard && (hazard.stall === 'STALL' || hazard.stall === 1) && (s.id === 'stage-if' || s.id === 'stage-id')) {
            el.classList.add('pipeline-stage--stall');
            info = 'STALL';
        } else {
            const branch = state['branch'];
            if (branch && branch.mispredict && (s.id === 'stage-if' || s.id === 'stage-id' || s.id === 'stage-ex')) {
                el.classList.add('pipeline-stage--flush');
                info = 'FLUSH';
            } else {
                const pipeState = s.pipeReg ? state[s.pipeReg] : null;
                if (pipeState && pipeState.valid === 'BUBBLE') {
                    el.classList.add('pipeline-stage--bubble');
                    info = 'BUBBLE';
                } else if (state[s.comp]) {
                    el.classList.add('pipeline-stage--valid');
                    // Extract instruction summary from pipeline register state.
                    // instr / alu_result are already hex strings; rd / alu_op ints.
                    if (pipeState) {
                        if (s.pipeReg === 'if_id' && pipeState.instr !== undefined) {
                            info = pipeState.instr;
                        } else if (s.pipeReg === 'id_ex') {
                            const parts = [];
                            if (pipeState.alu_op) parts.push(`op=${pipeState.alu_op}`);
                            if (pipeState.rd !== undefined) parts.push(`rd=${pipeState.rd}`);
                            info = parts.join(' ');
                        } else if (s.pipeReg === 'ex_mem' && pipeState.alu_result !== undefined) {
                            info = `R=${pipeState.alu_result}`;
                        } else if (s.pipeReg === 'mem_wb' && pipeState.rd !== undefined) {
                            info = `rd=${pipeState.rd}`;
                        }
                    }
                    // WB stage: show writeback source
                    if (!s.pipeReg && state[s.comp]) {
                        info = state[s.comp].sel || '';
                    }
                }
            }
        }

        el.innerHTML = `${s.label}<span class="stage-info">${info}</span>`;
    });
}

// ── OoO view ─────────────────────────────────────────────────────
function updateOoOView(state) {
    const robDiv = document.getElementById('rob-table');
    const rsDiv = document.getElementById('rs-table');

    const robState = state['rob'];
    if (robState && robState.entries) {
        let html = '';
        robState.entries.forEach((entry, i) => {
            const ready = entry.ready ? 'rob-entry--ready' : '';
            html += `<div class="rob-entry ${ready}">`;
            html += `#${i}: ${entry.op || '?'}`;
            if (entry.dest !== undefined) html += ` rd=${entry.dest}`;
            if (entry.value !== undefined) html += ` =${entry.value}`;
            html += '</div>';
        });
        robDiv.innerHTML = html;
    } else {
        robDiv.innerHTML = '<div class="rob-entry">No ROB data</div>';
    }

    const rsState = state['rs'];
    if (rsState && rsState.entries) {
        let html = '';
        rsState.entries.forEach((entry, i) => {
            const ready = entry.ready ? 'rs-entry--ready' : '';
            html += `<div class="rs-entry ${ready}">`;
            html += `#${i}: ${entry.op || '?'}`;
            if (entry.src1 !== undefined) html += ` s1=${entry.src1}`;
            if (entry.src2 !== undefined) html += ` s2=${entry.src2}`;
            html += '</div>';
        });
        rsDiv.innerHTML = html;
    } else {
        rsDiv.innerHTML = '<div class="rs-entry">No RS data</div>';
    }
}

// ── Memory viewer ────────────────────────────────────────────────
btnMemDmem.addEventListener('click', () => switchMemView('dmem'));
btnMemImem.addEventListener('click', () => switchMemView('imem'));

function switchMemView(mode) {
    memViewMode = mode;
    btnMemDmem.classList.toggle('mem-tab--active', mode === 'dmem');
    btnMemImem.classList.toggle('mem-tab--active', mode === 'imem');
    if (cycleData.length) updateMemoryView(cycleData[currentCycle]);
}

memVisSlider.addEventListener('input', () => {
    memVisibleCount = parseInt(memVisSlider.value);
    // Force odd so center address is exact middle
    if (memVisibleCount % 2 === 0) memVisibleCount++;
    memVisCount.textContent = memVisibleCount;
    if (cycleData.length) updateMemoryView(cycleData[currentCycle]);
});

btnMemGo.addEventListener('click', () => memoryGoToSearch());
memSearch.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') memoryGoToSearch();
});

function memoryGoToSearch() {
    const raw = memSearch.value.trim();
    if (!raw) return;
    try {
        let addr;
        if (raw.toLowerCase().startsWith('0x')) {
            addr = parseInt(raw, 16);
        } else {
            addr = parseInt(raw, 10);
        }
        if (isNaN(addr) || addr < 0) return;
        // Convert byte address to word address
        memCenterAddr = addr >> 2;
        memFollow = false;  // manual Go pins the view; toggle Follow to resume tracking
        setMemFollowUI();
        if (cycleData.length) updateMemoryView(cycleData[currentCycle]);
    } catch (_) { /* ignore bad input */ }
}

// ── Memory inspector: Follow toggle + last-write readout ─────────
function setMemFollowUI() {
    if (!btnMemFollow) return;
    btnMemFollow.classList.toggle('mem-follow--on', memFollow);
    btnMemFollow.setAttribute('aria-pressed', String(memFollow));
    btnMemFollow.title = memFollow
        ? 'Following writes — auto-centering on the changed address (click to pin)'
        : 'Pinned to a fixed address (click to follow writes again)';
}

if (btnMemFollow) {
    btnMemFollow.addEventListener('click', () => {
        memFollow = !memFollow;
        if (memFollow && memLastWriteByte !== null) memCenterAddr = memLastWriteByte >> 2;
        setMemFollowUI();
        if (cycleData.length) updateMemoryView(cycleData[currentCycle]);
    });
    setMemFollowUI();
}

function _memAscii(v) {
    let s = '';
    for (let i = 0; i < 4; i++) {                 // little-endian bytes
        const c = (v >>> (i * 8)) & 0xFF;
        s += (c >= 0x20 && c < 0x7F) ? String.fromCharCode(c) : '·';
    }
    return s;
}

// Live readout of the most-recently-changed data-memory word (old -> new).
function updateMemInspectorReadout() {
    if (!memInspector) return;
    const cur = cycleData[currentCycle] && cycleData[currentCycle].dmem;
    if (memViewMode !== 'dmem' || memLastWriteByte === null || !cur || !cur.memory) {
        memInspector.hidden = true;
        return;
    }
    const word = memLastWriteByte >> 2;
    const nv = dmemWordAt(cur, word);
    let ov = 0;
    const prev = currentCycle > 0 && cycleData[currentCycle - 1] && cycleData[currentCycle - 1].dmem;
    if (prev && prev.memory) ov = dmemWordAt(prev, word);
    const hex = (v) => '0x' + v.toString(16).padStart(8, '0').toUpperCase();

    memInspector.hidden = false;
    memInspector.innerHTML =
        '<span class="mi-label">last write</span>' +
        `<span class="mi-addr">[0x${(memLastWriteByte >>> 0).toString(16).padStart(4, '0').toUpperCase()}]</span>` +
        `<span class="mi-old">${hex(ov)}</span><span class="mi-arrow">&rarr;</span>` +
        `<span class="mi-new">${hex(nv)}</span>` +
        `<span class="mi-dec">${nv}</span>` +
        `<span class="mi-ascii">&lsquo;${_memAscii(nv)}&rsquo;</span>`;

    // Re-trigger the flash animation when this word actually changed this cycle.
    if (ov !== nv) {
        memInspector.classList.remove('mem-inspector--flash');
        void memInspector.offsetWidth;
        memInspector.classList.add('mem-inspector--flash');
    }
}

function updateMemoryView(state) {
    if (memViewMode === 'imem') {
        if (memInspector) memInspector.hidden = true;  // inspector tracks data memory only
        updateImemView(state);
    } else {
        updateDmemView(state);
    }
}

function updateImemView(state) {
    // Try word-addressed IMEM first, then byte-addressed (x86)
    const imemState = state['imem'];
    if (!imemState) {
        memGrid.innerHTML = '<span style="color:var(--text-muted);font-size:0.75rem;padding:8px;">No instruction memory data</span>';
        return;
    }

    // Get current fetch PC for highlighting
    const fetchState = state['fetch'];
    let fetchPC = -1;
    if (fetchState && fetchState.pc !== undefined) {
        fetchPC = typeof fetchState.pc === 'string' ? parseInt(fetchState.pc, 16) : fetchState.pc;
    }

    if (imemState.program) {
        // Word-addressed (RISC-V, ARM)
        const prog = imemState.program;
        const half = Math.floor(memVisibleCount / 2);
        const startAddr = Math.max(0, memCenterAddr - half);
        const endAddr = Math.min(prog.length, startAddr + memVisibleCount);

        if (startAddr >= prog.length) {
            memGrid.innerHTML = `<div class="mem-oob-msg">Address out of bounds. Program size: ${prog.length} words.</div>`;
            return;
        }

        let html = '';
        for (let waddr = startAddr; waddr < endAddr; waddr++) {
            const val = prog[waddr] || 0;
            const byteAddr = waddr * 4;

            let cls = 'mem-cell';
            if (waddr === memCenterAddr) cls += ' mem-cell--center';
            if (val !== 0) cls += ' mem-cell--nonzero';
            if (byteAddr === fetchPC) cls += ' mem-cell--fetch';

            const hexVal = '0x' + ((val >>> 0) & 0xFFFFFFFF).toString(16).padStart(8, '0').toUpperCase();

            html += `<div class="${cls}">`;
            html += `<span class="mem-addr">0x${byteAddr.toString(16).padStart(4, '0')}</span>`;
            html += `<span class="mem-val">${hexVal}</span>`;
            html += '</div>';
        }
        memGrid.innerHTML = html;
    } else if (imemState.program_bytes) {
        // Byte-addressed (x86)
        const prog = imemState.program_bytes;
        // Show 4 bytes per cell for consistency
        const numWords = Math.ceil(prog.length / 4);
        const half = Math.floor(memVisibleCount / 2);
        const startAddr = Math.max(0, memCenterAddr - half);
        const endAddr = Math.min(numWords, startAddr + memVisibleCount);

        if (startAddr >= numWords) {
            memGrid.innerHTML = `<div class="mem-oob-msg">Address out of bounds. Program size: ${prog.length} bytes.</div>`;
            return;
        }

        let html = '';
        for (let waddr = startAddr; waddr < endAddr; waddr++) {
            const byteAddr = waddr * 4;
            // Pack 4 bytes LE into a word
            let val = 0;
            for (let b = 0; b < 4; b++) {
                const idx = byteAddr + b;
                if (idx < prog.length) val |= (prog[idx] & 0xFF) << (b * 8);
            }

            let cls = 'mem-cell';
            if (waddr === memCenterAddr) cls += ' mem-cell--center';
            if (val !== 0) cls += ' mem-cell--nonzero';
            if (byteAddr === fetchPC) cls += ' mem-cell--fetch';

            // Show individual bytes
            let bytesStr = '';
            for (let b = 0; b < 4; b++) {
                const idx = byteAddr + b;
                bytesStr += idx < prog.length ? ((prog[idx] & 0xFF).toString(16).padStart(2, '0')).toUpperCase() : '90';
                if (b < 3) bytesStr += ' ';
            }

            html += `<div class="${cls}">`;
            html += `<span class="mem-addr">0x${byteAddr.toString(16).padStart(4, '0')}</span>`;
            html += `<span class="mem-val">${bytesStr}</span>`;
            html += '</div>';
        }
        memGrid.innerHTML = html;
    } else {
        memGrid.innerHTML = '<span style="color:var(--text-muted);font-size:0.75rem;padding:8px;">No program data available</span>';
    }
}

// Read one data-memory word from a cycle's dmem snapshot. The snapshot is a
// dense low window (`memory`) plus a sparse high map (`memory_hi`, keyed by word
// index) so the 64 KB memory doesn't bloat every cycle — the software stack
// lives in the high map. Any consumer must go through this to see high words.
function dmemWordAt(dmemState, word) {
    const mem = dmemState.memory || [];
    if (word < mem.length) return (mem[word] >>> 0);
    const hi = dmemState.memory_hi;
    const v = hi ? hi[word] : undefined;
    return ((v === undefined || v === null) ? 0 : v) >>> 0;
}

function updateDmemView(state) {
    const dmemState = state['dmem'];
    if (!dmemState || !dmemState.memory) {
        memGrid.innerHTML = '<span style="color:var(--text-muted);font-size:0.75rem;padding:8px;">No memory data</span>';
        return;
    }

    const mem = dmemState.memory;
    const memSize = dmemState.size || mem.length;
    const half = Math.floor(memVisibleCount / 2);

    // Determine if a real memory operation is happening this cycle
    // Check decoder state for mem_read / mem_write signals
    let isMemRead = false;
    let isMemWrite = false;
    for (const key of Object.keys(state)) {
        const comp = state[key];
        if (comp && typeof comp === 'object') {
            if (comp.mem_read === 1 || comp.mem_read === true) isMemRead = true;
            if (comp.mem_write === 1 || comp.mem_write === true) isMemWrite = true;
        }
    }

    // Active address — only meaningful when a load or store is happening
    let activeWordAddr = -1;
    if ((isMemRead || isMemWrite) && dmemState.addr) {
        const addrVal = typeof dmemState.addr === 'string' ? parseInt(dmemState.addr, 16) : dmemState.addr;
        activeWordAddr = addrVal >> 2;
    }

    // Compare against previous cycle's memory to find changed cells
    let prevDmem = null;
    if (currentCycle > 0 && cycleData[currentCycle - 1]) {
        const pd = cycleData[currentCycle - 1]['dmem'];
        if (pd && pd.memory) prevDmem = pd;
    }

    // Track the word written this cycle (memory only changes via a store, so a
    // diff against the previous cycle pinpoints the written address). Auto-follow
    // recenters the view on it — "as if you ran Addr -> Go" on the live write.
    // Scan the dense window first, then the sparse high map (where the compiled
    // software stack lives) so a store high in memory still triggers auto-follow.
    let changedWord = -1;
    if (prevDmem) {
        for (let w = 0; w < mem.length; w++) {
            if (dmemWordAt(dmemState, w) !== dmemWordAt(prevDmem, w)) { changedWord = w; break; }
        }
        if (changedWord < 0) {
            const keys = new Set();
            for (const k in (dmemState.memory_hi || {})) keys.add(+k);
            for (const k in (prevDmem.memory_hi || {})) keys.add(+k);
            for (const w of keys) {
                if (dmemWordAt(dmemState, w) !== dmemWordAt(prevDmem, w)) { changedWord = w; break; }
            }
        }
    }
    if (changedWord >= 0) {
        memLastWriteByte = changedWord * 4;
        if (memFollow) memCenterAddr = changedWord;
    }
    updateMemInspectorReadout();

    // Clamp center so we don't go below 0
    const startAddr = Math.max(0, memCenterAddr - half);
    const endAddr = Math.min(memSize, startAddr + memVisibleCount);

    // Out-of-bounds check
    if (startAddr >= memSize) {
        const maxByte = (memSize - 1) * 4;
        memGrid.innerHTML = `<div class="mem-oob-msg">Address 0x${(memCenterAddr * 4).toString(16).padStart(8, '0').toUpperCase()} is out of bounds. Valid range: 0x00000000 &ndash; 0x${maxByte.toString(16).padStart(8, '0').toUpperCase()}</div>`;
        return;
    }

    let html = '';
    for (let waddr = startAddr; waddr < endAddr; waddr++) {
        const val = dmemWordAt(dmemState, waddr);
        const byteAddr = waddr * 4;

        let cls = 'mem-cell';
        if (waddr === memCenterAddr) cls += ' mem-cell--center';
        if (val !== 0) cls += ' mem-cell--nonzero';

        // Highlight writes (rose) and reads (amber) only for real memory ops
        if (waddr === activeWordAddr) {
            if (isMemWrite) cls += ' mem-cell--write';
            else if (isMemRead) cls += ' mem-cell--active';
        }

        // Highlight cells that changed from previous cycle (teal)
        if (prevDmem && dmemWordAt(prevDmem, waddr) !== val) {
            cls += ' mem-cell--changed';
        }

        const hexVal = '0x' + ((val >>> 0) & 0xFFFFFFFF).toString(16).padStart(8, '0').toUpperCase();
        const decVal = val === 0 ? '0' : (val >>> 0).toString(10);

        html += `<div class="${cls}">`;
        html += `<span class="mem-addr">0x${byteAddr.toString(16).padStart(4, '0')}</span>`;
        html += `<span class="mem-val">${hexVal}</span>`;
        html += `<span class="mem-dec">${decVal}</span>`;
        html += '</div>';
    }

    memGrid.innerHTML = html;

    // Scroll to keep the center cell visible
    const centerIdx = memCenterAddr - startAddr;
    if (centerIdx >= 0 && centerIdx < memVisibleCount) {
        const cells = memGrid.children;
        if (cells[centerIdx]) {
            cells[centerIdx].scrollIntoView({ inline: 'center', block: 'nearest', behavior: 'smooth' });
        }
    }
}

// ── Full memory modal ─────────────────────────────────────────────
// A single compact dump of the whole address space: 8 words per row with
// a byte-address gutter. Zero words stay dim text (no element), so the DOM
// cost tracks real memory usage rather than the 64 KB capacity.
const FULLMEM_WORDS_PER_ROW = 8;

function openFullMem() {
    fullMemOpen = true;
    fullMemTab = memViewMode === 'imem' ? 'imem' : 'dmem';
    syncFullMemTabs();
    fullMemWindow.classList.add('active');
    if (cycleData.length) {
        renderFullMem(cycleData[currentCycle]);
    } else {
        fullMemGrid.textContent = 'Run a simulation to see memory.';
        fullMemStats.textContent = '';
    }
}

function closeFullMem() {
    fullMemOpen = false;
    fullMemWindow.classList.remove('active');
}

function syncFullMemTabs() {
    btnFullMemDmem.classList.toggle('mem-tab--active', fullMemTab === 'dmem');
    btnFullMemImem.classList.toggle('mem-tab--active', fullMemTab === 'imem');
}

function renderFullMem(state) {
    if (!fullMemOpen || !state) return;
    if (fullMemTab === 'imem') renderFullImem(state);
    else renderFullDmem(state);
}

function _fmHex8(v) {
    return ((v >>> 0) & 0xFFFFFFFF).toString(16).padStart(8, '0').toUpperCase();
}

function _fmAddr(byteAddr) {
    return '0x' + (byteAddr >>> 0).toString(16).padStart(4, '0').toUpperCase();
}

// One 8-hex-digit word; returns plain text for zeros so dense dumps stay cheap.
function _fmWord(hex, val, changed, isWrite, isLast, isActive) {
    let cls = '';
    if (val !== 0) cls += 'fm-nz ';
    if (changed) cls += 'fm-changed ';
    if (isWrite) cls += 'fm-write ';
    else if (isActive) cls += 'fm-active ';
    else if (isLast) cls += 'fm-last ';
    cls = cls.trim();
    return cls ? `<span class="${cls}">${hex}</span>` : hex;
}

function _fmFullRows(size, wordAt, classesAt) {
    const lines = [];
    for (let base = 0; base < size; base += FULLMEM_WORDS_PER_ROW) {
        const cells = [];
        for (let i = 0; i < FULLMEM_WORDS_PER_ROW && base + i < size; i++) {
            const w = base + i;
            const val = wordAt(w);
            const c = classesAt(w, val);
            cells.push(_fmWord(_fmHex8(val), val, c.changed, c.write,
                               c.last, c.active));
        }
        while (cells.length < FULLMEM_WORDS_PER_ROW) cells.push('        ');
        lines.push(`<span class="fm-addr">${_fmAddr(base * 4)}</span>  `
            + cells.join(' '));
    }
    return lines;
}

function renderFullDmem(state) {
    const dmem = state['dmem'];
    if (!dmem || !dmem.memory) {
        fullMemGrid.textContent = 'No memory data';
        fullMemStats.textContent = '';
        return;
    }
    const size = dmem.size || dmem.memory.length;
    const prev = currentCycle > 0
        ? (cycleData[currentCycle - 1] || {})['dmem'] : null;
    const writeWord = dmem.wen && dmem.write_addr !== undefined
        ? (Number(dmem.write_addr) >> 2) : -1;
    const lastWord = memLastWriteByte != null ? (memLastWriteByte >> 2) : -1;
    const wordAt = (w) => dmemWordAt(dmem, w);

    let nonzero = 0;
    const lines = [];
    if (fullMemNonzero.checked) {
        // One word per line: address -> value lookup, maximally compact.
        for (let w = 0; w < size; w++) {
            const val = wordAt(w);
            if (!val) continue;
            nonzero++;
            const changed = prev ? dmemWordAt(prev, w) !== val : false;
            lines.push(`<span class="fm-addr">${_fmAddr(w * 4)}</span>  `
                + _fmWord(_fmHex8(val), val, changed, w === writeWord,
                          w === lastWord, false));
        }
        if (!lines.length) {
            fullMemGrid.innerHTML = '<span class="fm-gap">(all words zero)</span>';
        } else {
            fullMemGrid.innerHTML = lines.join('\n');
        }
    } else {
        const rows = _fmFullRows(size, wordAt, (w, val) => {
            if (val) nonzero++;
            return {
                changed: prev ? dmemWordAt(prev, w) !== val : false,
                write: w === writeWord,
                last: w === lastWord,
                active: false,
            };
        });
        fullMemGrid.innerHTML = rows.join('\n');
    }

    const kb = (size * 4 / 1024).toFixed(0);
    let stats = `${size.toLocaleString()} words · ${kb} KB · `
        + `${nonzero.toLocaleString()} non-zero`;
    if (dmem.wen && dmem.write_addr !== undefined) {
        stats += ` · writing 0x${(Number(dmem.write_addr) >>> 0).toString(16)
            .padStart(4, '0').toUpperCase()}`;
    }
    fullMemStats.textContent = stats;
}

function renderFullImem(state) {
    const imem = state['imem'];
    const fetchPC = state['fetch'] && state['fetch'].pc !== undefined
        ? _pcToNum(state['fetch'].pc) : -1;
    const fetchWord = fetchPC >= 0 ? (fetchPC >> 2) : -1;

    if (imem && imem.program) {
        const prog = imem.program;
        const lines = _fmFullRows(prog.length,
            (w) => prog[w] || 0,
            (w, val) => ({
                changed: false, write: false, last: false,
                active: w === fetchWord,
            }));
        fullMemGrid.innerHTML = lines.length
            ? lines.join('\n')
            : '<span class="fm-gap">(empty program)</span>';
        fullMemStats.textContent = `${prog.length} words`;
    } else if (imem && imem.program_bytes) {
        const prog = imem.program_bytes;
        const numWords = Math.ceil(prog.length / 4);
        const lines = _fmFullRows(numWords, (w) => {
            let val = 0;
            for (let b = 0; b < 4; b++) {
                const idx = w * 4 + b;
                if (idx < prog.length) val |= (prog[idx] & 0xFF) << (b * 8);
            }
            return val >>> 0;
        }, (w, val) => ({
            changed: false, write: false, last: false,
            active: w === fetchWord,
        }));
        fullMemGrid.innerHTML = lines.length
            ? lines.join('\n')
            : '<span class="fm-gap">(empty program)</span>';
        fullMemStats.textContent = `${prog.length} bytes`;
    } else {
        fullMemGrid.textContent = 'No instruction memory data';
        fullMemStats.textContent = '';
    }
}

btnMemFull.addEventListener('click', openFullMem);
btnCloseFullMem.addEventListener('click', closeFullMem);

// Drag the floating window by its header; interactive controls don't drag.
let fullMemDrag = null;
fullMemHeader.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 || e.target.closest('button, input, label')) return;
    const r = fullMemWindow.getBoundingClientRect();
    // Switch from the CSS right/bottom anchor to explicit left/top so the
    // window follows the pointer smoothly regardless of resizing.
    fullMemWindow.style.left = `${r.left}px`;
    fullMemWindow.style.top = `${r.top}px`;
    fullMemWindow.style.right = 'auto';
    fullMemWindow.style.bottom = 'auto';
    fullMemDrag = { dx: e.clientX - r.left, dy: e.clientY - r.top };
    document.body.classList.add('fullmem-dragging');
    e.preventDefault();
});
document.addEventListener('pointermove', (e) => {
    if (!fullMemDrag) return;
    const w = fullMemWindow.offsetWidth;
    const h = fullMemWindow.offsetHeight;
    const maxX = Math.max(4, window.innerWidth - w - 4);
    const maxY = Math.max(4, window.innerHeight - h - 4);
    const x = Math.min(maxX, Math.max(4, e.clientX - fullMemDrag.dx));
    const y = Math.min(maxY, Math.max(4, e.clientY - fullMemDrag.dy));
    fullMemWindow.style.left = `${x}px`;
    fullMemWindow.style.top = `${y}px`;
});
document.addEventListener('pointerup', () => {
    if (!fullMemDrag) return;
    fullMemDrag = null;
    document.body.classList.remove('fullmem-dragging');
});
btnFullMemDmem.addEventListener('click', () => {
    fullMemTab = 'dmem';
    syncFullMemTabs();
    if (cycleData.length) renderFullMem(cycleData[currentCycle]);
});
btnFullMemImem.addEventListener('click', () => {
    fullMemTab = 'imem';
    syncFullMemTabs();
    if (cycleData.length) renderFullMem(cycleData[currentCycle]);
});
fullMemNonzero.addEventListener('change', () => {
    if (cycleData.length) renderFullMem(cycleData[currentCycle]);
});

// ── Component help (localized description in the detail panel) ────
// Signal names come from the live /topology payload, so inputs/outputs stay
// accurate for every model; only the prose is translated.
function componentFamily(compId) {
    return String(compId || '').replace(/_\d+$/, '');
}

function populateComponentHelpLanguages(languages, current) {
    if (!detailLangSel || !Array.isArray(languages)) return;
    const signature = languages.map(l => l.code).join(',');
    if (detailLangSel.dataset.signature !== signature) {
        detailLangSel.innerHTML = '';
        for (const l of languages) {
            const opt = document.createElement('option');
            opt.value = l.code;
            opt.textContent = (l.native_name && l.native_name !== l.name)
                ? `${l.name} (${l.native_name})` : (l.name || l.code);
            detailLangSel.appendChild(opt);
        }
        detailLangSel.dataset.signature = signature;
    }
    detailLangSel.value = current || 'en';
}

async function loadComponentHelp(lang) {
    const requested = lang || componentHelpLanguage;
    try {
        const res = await fetch(`${API}/component-help?lang=${encodeURIComponent(requested)}`);
        const data = await res.json();
        if (data.error) {
            // One English retry, mirroring loadProgramHelp. Do not persist the
            // fallback: the saved language may still work elsewhere.
            if (res.status === 400 && requested !== 'en') {
                return loadComponentHelp('en');
            }
            console.error('Component help error:', data.error);
            return;
        }
        componentHelpData = data;
        componentHelpLanguage = data.language || 'en';
        const ui = data.ui || {};
        if (detailLangLabel) detailLangLabel.textContent = ui.language_label || 'Language';
        if (detailLangSel) detailLangSel.title = ui.language_label || 'Help language';
        populateComponentHelpLanguages(data.languages, componentHelpLanguage);
        if (detailPanelOpen && detailCompId && cycleData.length) {
            renderDetailContent(detailCompId, cycleData[currentCycle]);
        }
    } catch (e) {
        console.error('Component help load failed:', e);
    }
}

function portsForComponent(compId) {
    if (!topology || !Array.isArray(topology.nodes)) return null;
    const family = componentFamily(compId);
    let node = topology.nodes.find(n => n.id === compId);
    if (!node) node = topology.nodes.find(n => n.id === family);
    if (!node || !node.ports) return null;
    const ins = new Map();
    const outs = new Map();
    for (const [name, port] of Object.entries(node.ports)) {
        // Collapse per-lane duplicates (pc_in_0/pc_in_1 -> pc_in) so wide
        // pipeline registers and multi-port memory stay readable.
        const base = name.replace(/_\d+$/, '');
        const target = port.direction === 'out' ? outs : ins;
        const seen = target.get(base);
        if (seen) seen.count += 1;
        else target.set(base, { name: base, width: port.width, count: 1 });
    }
    return { ins: [...ins.values()], outs: [...outs.values()] };
}

function renderPortGroup(label, ports) {
    if (!ports.length) return '';
    let html = `<div class="detail-help__port-group"><div class="detail-help__port-label">${escapeCheatsheetHtml(label)}</div><div class="detail-help__chips">`;
    for (const p of ports) {
        const count = p.count > 1 ? `<span class="detail-help__chip-count">×${p.count}</span>` : '';
        const width = (p.width && p.width !== 32) ? `<span class="detail-help__chip-width">${p.width}b</span>` : '';
        html += `<span class="detail-help__chip"><code>${escapeCheatsheetHtml(p.name)}</code>${width}${count}</span>`;
    }
    html += '</div></div>';
    return html;
}

function renderComponentHelp(compId) {
    if (!componentHelpData) return '';
    const ui = componentHelpData.ui || {};
    const family = componentFamily(compId);
    const entry = (componentHelpData.components || {})[family];

    let html = '<div class="detail-help">';
    html += `<div class="detail-section__title">${escapeCheatsheetHtml(ui.title || 'What this component does')}</div>`;
    if (!entry) {
        html += `<p class="detail-help__missing">${escapeCheatsheetHtml(ui.missing || '')}</p></div>`;
        return html;
    }

    html += `<div class="detail-help__name">${escapeCheatsheetHtml(entry.name || family)}</div>`;
    html += `<p class="detail-help__summary">${renderHelpMarkup(entry.summary || '')}</p>`;

    const ports = portsForComponent(compId);
    if (ports && (ports.ins.length || ports.outs.length)) {
        html += '<div class="detail-help__ports">';
        html += renderPortGroup(ui.inputs || 'Inputs', ports.ins);
        html += renderPortGroup(ui.outputs || 'Outputs', ports.outs);
        html += '</div>';
    } else if (ui.ports_unavailable) {
        html += `<p class="detail-help__ports-unavailable">${escapeCheatsheetHtml(ui.ports_unavailable)}</p>`;
    }

    if (entry.how) {
        html += `<div class="detail-help__how"><div class="detail-help__how-title">${escapeCheatsheetHtml(ui.how_it_works || 'How it works')}</div>`;
        html += `<p>${renderHelpMarkup(entry.how)}</p></div>`;
    }
    html += '</div>';
    return html;
}

if (detailLangSel) {
    detailLangSel.addEventListener('change', () => {
        const lang = detailLangSel.value || 'en';
        componentHelpLanguage = lang;
        cheatsheetLang = lang;
        programHelpLanguage = lang;
        localStorage.setItem('cpu_sim_lang', lang);
        // Keep every help surface on the same language.
        loadComponentHelp(lang);
        loadCheatsheet();
        loadProgramHelp(lang);
    });
}

loadComponentHelp();

// ── Component detail panel ────────────────────────────────────────
btnCloseDetail.addEventListener('click', () => closeDetailPanel());
detailOverlay.addEventListener('click', () => closeDetailPanel());

// Listen for custom event from layout engine
document.addEventListener('comp-detail-click', (e) => {
    openDetailPanel(e.detail.compId, e.detail.label);
});

function openDetailPanel(compId, label) {
    detailCompId = compId;
    detailCompLabel = label;
    detailTitle.textContent = label || compId;
    detailPanelOpen = true;
    detailPanel.classList.add('active');
    detailOverlay.classList.add('active');
    if (cycleData.length) {
        renderDetailContent(compId, cycleData[currentCycle]);
    }
}

function closeDetailPanel() {
    detailPanelOpen = false;
    detailPanel.classList.remove('active');
    detailOverlay.classList.remove('active');
    if (layoutEngine) layoutEngine.clearSelection();
}

function renderDetailContent(compId, state) {
    const compState = state[compId];
    let html = '';
    if (!compState) {
        html += '<p style="color:var(--text-muted)">No state data for this component.</p>';
        html += renderComponentHelp(compId);
        detailContent.innerHTML = html;
        return;
    }

    // Check for register array
    if (compState.registers && Array.isArray(compState.registers)) {
        html += renderDetailRegisters(compState.registers);
    }

    // Check for memory array
    if (compState.memory && Array.isArray(compState.memory)) {
        html += renderDetailMemory(compState);
    }

    // Check for program array (IMEM)
    if (compState.program && Array.isArray(compState.program)) {
        html += renderDetailProgram(compState.program, state);
    }
    if (compState.program_bytes && Array.isArray(compState.program_bytes)) {
        html += renderDetailProgramBytes(compState.program_bytes, state);
    }

    // Check for entries array (ROB, RS)
    if (compState.entries && Array.isArray(compState.entries)) {
        html += renderDetailEntries(compState.entries);
    }

    // Check for lane_N objects (superscalar pipeline registers)
    const laneKeys = Object.keys(compState).filter(k => k.startsWith('lane_')).sort();
    if (laneKeys.length > 0) {
        html += '<div class="detail-section"><div class="detail-section__title">Lanes</div>';
        for (const lk of laneKeys) {
            const lane = compState[lk];
            html += `<div style="margin-bottom:8px"><strong style="color:var(--accent);font-size:0.72rem;">${lk.toUpperCase()}</strong>`;
            html += '<div>';
            for (const [k, v] of Object.entries(lane)) {
                html += `<div class="detail-kv"><span class="detail-kv__key">${k}</span><span class="detail-kv__val">${formatDetailValue(v)}</span></div>`;
            }
            html += '</div></div>';
        }
        html += '</div>';
    }

    // Check for hazard conflicting registers
    if (compState.conflicting_regs && Array.isArray(compState.conflicting_regs)) {
        html += '<div class="detail-section"><div class="detail-section__title" style="color:var(--rose)">Hazard Detail</div>';
        html += `<div class="detail-kv"><span class="detail-kv__key">Type</span><span class="detail-kv__val" style="color:var(--rose)">${compState.hazard_type || 'RAW'}</span></div>`;
        const rdIdx = compState.stall_rd;
        const rdName = (currentRegNames.length > rdIdx) ? currentRegNames[rdIdx] : `r${rdIdx}`;
        html += `<div class="detail-kv"><span class="detail-kv__key">Load Dest</span><span class="detail-kv__val" style="color:var(--rose)">${rdName} (r${rdIdx})</span></div>`;
        html += `<div class="detail-kv"><span class="detail-kv__key">Waiting On</span><span class="detail-kv__val" style="color:var(--rose)">`;
        html += compState.conflicting_regs.map(r => {
            const name = (currentRegNames.length > r) ? currentRegNames[r] : `r${r}`;
            return `${name} (r${r})`;
        }).join(', ');
        html += '</span></div></div>';
    }

    // Scalar fields
    const skipKeys = new Set(['registers', 'memory', 'memory_hi', 'window', 'program', 'program_bytes', 'entries', 'size',
                              'conflicting_regs', 'hazard_type', 'stall_rd', ...laneKeys]);
    const scalarKeys = Object.keys(compState).filter(k => !skipKeys.has(k));
    if (scalarKeys.length > 0) {
        html += '<div class="detail-section"><div class="detail-section__title">Properties</div>';
        for (const k of scalarKeys) {
            html += `<div class="detail-kv"><span class="detail-kv__key">${k}</span><span class="detail-kv__val">${formatDetailValue(compState[k])}</span></div>`;
        }
        html += '</div>';
    }

    html += renderComponentHelp(compId);
    detailContent.innerHTML = html;
}

function formatDetailValue(v) {
    if (typeof v === 'number') {
        return `0x${(v >>> 0).toString(16).toUpperCase().padStart(8, '0')}  (${v})`;
    }
    return String(v);
}

function renderDetailRegisters(regs) {
    let html = '<div class="detail-section"><div class="detail-section__title">Registers</div>';
    html += '<table class="detail-table"><thead><tr><th>#</th><th>Name</th><th>Hex</th><th>Dec</th></tr></thead><tbody>';
    const prev = prevCycleRegs();
    for (let i = 0; i < regs.length; i++) {
        const name = (currentRegNames.length > i) ? currentRegNames[i] : `r${i}`;
        const val = regs[i];
        const rawVal = typeof val === 'string' ? parseInt(val, 16) : val;
        const isNonZero = rawVal !== 0;
        const changed = prev && prev[i] !== val;
        let cls = '';
        if (changed) cls = 'detail-row--changed';
        else if (isNonZero) cls = 'detail-row--nonzero';
        const hexStr = typeof val === 'string' ? val : `0x${(val >>> 0).toString(16).padStart(8, '0').toUpperCase()}`;
        const decStr = typeof val === 'string' ? parseInt(val, 16) : val;
        html += `<tr class="${cls}"><td>${i}</td><td>${name}</td><td>${hexStr}</td><td>${decStr}</td></tr>`;
    }
    html += '</tbody></table></div>';
    return html;
}

function renderDetailMemory(dmemState) {
    const mem = dmemState.memory || [];
    const hi = dmemState.memory_hi || {};
    // Show only non-zero entries, dense window + sparse high map, in order.
    const nonZero = [];
    for (let i = 0; i < mem.length; i++) {
        if (mem[i] !== 0) nonZero.push({ addr: i, val: mem[i] });
    }
    for (const k in hi) {
        if (hi[k] !== 0) nonZero.push({ addr: +k, val: hi[k] });
    }
    nonZero.sort((a, b) => a.addr - b.addr);

    let html = '<div class="detail-section"><div class="detail-section__title">Memory</div>';
    if (nonZero.length === 0) {
        html += '<p style="color:var(--text-muted);font-size:0.75rem;">All zeros</p>';
    } else {
        html += '<table class="detail-table"><thead><tr><th>Addr</th><th>Hex</th><th>Dec</th></tr></thead><tbody>';
        for (const entry of nonZero) {
            const byteAddr = entry.addr * 4;
            const hexStr = `0x${(entry.val >>> 0).toString(16).padStart(8, '0').toUpperCase()}`;
            html += `<tr class="detail-row--nonzero"><td>0x${byteAddr.toString(16).padStart(4, '0')}</td><td>${hexStr}</td><td>${entry.val}</td></tr>`;
        }
        html += '</tbody></table>';
    }
    const total = dmemState.size || mem.length;
    html += `<p style="color:var(--text-dim);font-size:0.65rem;margin-top:4px;">${total} words total</p></div>`;
    return html;
}

function renderDetailProgram(prog, state) {
    const fetchState = state['fetch'];
    let fetchPC = -1;
    if (fetchState && fetchState.pc !== undefined) {
        fetchPC = typeof fetchState.pc === 'string' ? parseInt(fetchState.pc, 16) : fetchState.pc;
    }

    let html = '<div class="detail-section"><div class="detail-section__title">Program</div>';
    html += '<table class="detail-table"><thead><tr><th>Addr</th><th>Instruction</th></tr></thead><tbody>';
    for (let i = 0; i < prog.length; i++) {
        const byteAddr = i * 4;
        const hexStr = `0x${(prog[i] >>> 0).toString(16).padStart(8, '0').toUpperCase()}`;
        const cls = byteAddr === fetchPC ? 'detail-row--changed' : 'detail-row--nonzero';
        html += `<tr class="${cls}"><td>0x${byteAddr.toString(16).padStart(4, '0')}</td><td>${hexStr}</td></tr>`;
    }
    html += '</tbody></table></div>';
    return html;
}

function renderDetailProgramBytes(prog, state) {
    const fetchState = state['fetch'];
    let fetchPC = -1;
    if (fetchState && fetchState.pc !== undefined) {
        fetchPC = typeof fetchState.pc === 'string' ? parseInt(fetchState.pc, 16) : fetchState.pc;
    }

    let html = '<div class="detail-section"><div class="detail-section__title">Program Bytes</div>';
    html += '<table class="detail-table"><thead><tr><th>Addr</th><th>Bytes</th></tr></thead><tbody>';
    // Group by 4 bytes
    for (let i = 0; i < prog.length; i += 4) {
        let bytesStr = '';
        for (let b = 0; b < 4 && (i + b) < prog.length; b++) {
            bytesStr += ((prog[i + b] & 0xFF).toString(16).padStart(2, '0')).toUpperCase() + ' ';
        }
        const cls = i === fetchPC ? 'detail-row--changed' : 'detail-row--nonzero';
        html += `<tr class="${cls}"><td>0x${i.toString(16).padStart(4, '0')}</td><td>${bytesStr.trim()}</td></tr>`;
    }
    html += '</tbody></table></div>';
    return html;
}

function renderDetailEntries(entries) {
    if (!entries.length) return '<div class="detail-section"><div class="detail-section__title">Entries</div><p style="color:var(--text-muted);font-size:0.75rem;">Empty</p></div>';

    // Collect all keys across entries
    const allKeys = new Set();
    entries.forEach(e => Object.keys(e).forEach(k => allKeys.add(k)));
    const keys = [...allKeys];

    let html = '<div class="detail-section"><div class="detail-section__title">Entries</div>';
    html += '<table class="detail-table"><thead><tr><th>#</th>';
    for (const k of keys) html += `<th>${k}</th>`;
    html += '</tr></thead><tbody>';
    entries.forEach((entry, i) => {
        const ready = entry.ready ? 'detail-row--nonzero' : '';
        html += `<tr class="${ready}"><td>${i}</td>`;
        for (const k of keys) {
            html += `<td>${entry[k] !== undefined ? formatDetailValue(entry[k]) : '-'}</td>`;
        }
        html += '</tr>';
    });
    html += '</tbody></table></div>';
    return html;
}

// ── Branch predictor loader ──────────────────────────────────────
async function loadPredictors() {
    try {
        const res = await fetch(`${API}/predictors`);
        const data = await res.json();
        // Clear all except the "None" option
        while (bpSel.options.length > 1) bpSel.remove(1);
        for (const p of data.predictors) {
            const opt = document.createElement('option');
            opt.value = p.name;
            opt.textContent = p.label;
            bpSel.appendChild(opt);
        }
        // Restore saved predictor, or default to always_taken
        const savedBp = localStorage.getItem('cpu_sim_bp');
        bpSel.value = savedBp || 'always_taken';
        if (!bpSel.value || bpSel.selectedIndex < 0) bpSel.selectedIndex = 0;
        // Sync stage toggle UI to restored bpStage
        bpStageBtns.forEach(b => {
            b.classList.toggle('toggle-btn--active', b.dataset.bpStage === bpStage);
        });
        updateBpStageVisibility();
    } catch (e) {
        console.error('Failed to load predictors:', e);
    }
}

// ── Prediction-stage toggle ──────────────────────────────────────
function updateBpStageVisibility() {
    const show = bpSel.value && (currentModel === 'pipeline' || currentModel === 'superscalar');
    bpStageCtrl.style.display = show ? '' : 'none';
}

bpStageBtns.forEach(btn => {
    btn.addEventListener('click', () => {
        bpStageBtns.forEach(b => b.classList.remove('toggle-btn--active'));
        btn.classList.add('toggle-btn--active');
        bpStage = btn.dataset.bpStage;
        localStorage.setItem('cpu_sim_bp_stage', bpStage);
    });
});

bpSel.addEventListener('change', () => {
    localStorage.setItem('cpu_sim_bp', bpSel.value);
    updateBpStageVisibility();
});

// ── Instruction listing ──────────────────────────────────────────
const BADGE_COLORS = {
    IF:  '#60a5fa', // accent blue
    ID:  '#2dd4bf', // teal
    EX:  '#a78bfa', // purple
    MEM: '#fbbf24', // amber
    WB:  '#4ade80', // green
    ROB: '#fb923c', // orange
    ACT: '#60a5fa', // single-cycle active
};

/**
 * Estimate x86 instruction byte size from assembly text.
 * Must match the x86 assembler's actual encoding sizes.
 */
function _estimateX86Size(line) {
    const code = line.replace(/;.*$/, '').trim().replace(/^\w+:\s*/, '');
    if (!code) return 1;
    const parts = code.split(/[,\s]+/).filter(Boolean);
    const mnem = parts[0].toUpperCase();

    // NOP = 1 byte
    if (mnem === 'NOP') return 1;
    // RET = 1 byte
    if (mnem === 'RET') return 1;
    // PUSH/POP reg = 1 byte
    if (mnem === 'PUSH' || mnem === 'POP') return 1;

    // JMP/Jcc rel8 = 2 bytes
    if (/^J/.test(mnem) && mnem !== 'JALR') return 2;

    // CALL rel32 = 5 bytes
    if (mnem === 'CALL') return 5;

    if (parts.length < 2) return 2;
    const dst = parts[1];
    const src = parts.length > 2 ? parts[2] : null;

    // MOV reg, imm32 = 5 bytes (B8+rd imm32)
    if (mnem === 'MOV' && src && /^\d|^-|^0x/.test(src) && !/^\[/.test(dst)) return 5;
    // MOV reg, reg = 2 bytes
    if (mnem === 'MOV' && src && /^E[A-Z]{2}$/i.test(src) && /^E[A-Z]{2}$/i.test(dst)) return 2;
    // MOV reg, [reg+off] or MOV [reg+off], reg = 2-3 bytes
    if (mnem === 'MOV' && src && (/\[/.test(src) || /\[/.test(dst))) {
        const memOp = /\[/.test(src) ? src : dst;
        return /\+/.test(memOp) ? 3 : 2;
    }

    // ALU reg, imm8 (ADD/SUB/CMP/AND/OR/XOR reg, imm) = 3 bytes (83 modrm imm8)
    if (src && /^\d|^-|^0x/.test(src)) return 3;
    // ALU reg, reg = 2 bytes
    if (src && /^E[A-Z]{2}$/i.test(src)) return 2;

    return 2; // fallback
}

function buildInstructionListing() {
    instructionListing = [];
    const text = progInput.value;
    const lines = text.split('\n');

    if (currentInputMode === 'asm') {
        // Assembly mode: skip labels, blanks, comment-only lines
        let addr = 0;
        const isX86 = currentISA === 'x86';
        for (const raw of lines) {
            const code = raw.replace(/;.*$/, '').replace(/#.*$/, '').trim();
            if (!code) continue;
            // Labels end with ':'
            if (/^\w+:\s*$/.test(code)) continue;
            // Keep the full line (with comments), just strip any leading label
            let display = raw.trim().replace(/^\w+:\s*/, '');
            instructionListing.push({ addr, text: display });
            addr += isX86 ? _estimateX86Size(raw) : 4;
        }
    } else {
        // Hex mode
        if (currentProgramFormat === 'bytes') {
            // x86 byte format: count bytes per line
            let addr = 0;
            for (const raw of lines) {
                const stripped = raw.split('#')[0].split(';')[0].trim();
                if (!stripped) continue;
                const tokens = stripped.split(/\s+/).filter(t => t);
                const byteCount = tokens.length;
                const hexStr = tokens.join(' ');
                const comment = raw.includes('#') ? raw.split('#')[1].trim() : '';
                instructionListing.push({
                    addr,
                    text: comment || hexStr,
                    bytes: byteCount,
                });
                addr += byteCount;
            }
        } else {
            // Word format (RISC-V, ARM): 4 bytes each
            let addr = 0;
            for (const raw of lines) {
                const stripped = raw.split('#')[0].trim();
                if (!stripped) continue;
                const comment = raw.includes('#') ? raw.split('#')[1].trim() : '';
                instructionListing.push({
                    addr,
                    text: comment || stripped,
                });
                addr += 4;
            }
        }
    }
}

function _pcToNum(pcVal) {
    if (typeof pcVal === 'string') return parseInt(pcVal, 16);
    return pcVal >>> 0;
}

function computePipelineBadges(state) {
    // Returns Map<addr_number, [{label, color}]>
    const badges = new Map();
    function addBadge(pc, label, color) {
        const addr = _pcToNum(pc);
        if (!badges.has(addr)) badges.set(addr, []);
        badges.get(addr).push({ label, color });
    }

    if (currentModel === 'single_cycle') {
        const fetch = state['fetch'];
        if (fetch && fetch.pc !== undefined) {
            addBadge(fetch.pc, 'Active', BADGE_COLORS.ACT);
        }
    } else if (currentModel === 'multicycle') {
        const ctrl = state['mc_ctrl'];
        const pcLatch = state['pc_latch'];
        if (ctrl && pcLatch && pcLatch.pc) {
            const phaseLabels = ['FET', 'DEC', 'EXE', 'MEM'];
            const phaseColors = [BADGE_COLORS.IF, BADGE_COLORS.ID, BADGE_COLORS.EX, BADGE_COLORS.MEM];
            const phase = ctrl.phase;
            addBadge(pcLatch.pc, phaseLabels[phase], phaseColors[phase]);
        }
    } else if (currentModel === 'pipeline') {
        // Fetch stage
        const fetch = state['fetch'];
        if (fetch && fetch.pc !== undefined) addBadge(fetch.pc, 'IF', BADGE_COLORS.IF);
        // IF/ID
        const ifid = state['if_id'];
        if (ifid && ifid.pc && ifid.valid !== 'BUBBLE') addBadge(ifid.pc, 'ID', BADGE_COLORS.ID);
        // ID/EX
        const idex = state['id_ex'];
        if (idex && idex.pc && idex.valid !== 'BUBBLE') addBadge(idex.pc, 'EX', BADGE_COLORS.EX);
        // EX/MEM
        const exmem = state['ex_mem'];
        if (exmem && exmem.pc && exmem.valid !== 'BUBBLE') addBadge(exmem.pc, 'MEM', BADGE_COLORS.MEM);
        // MEM/WB
        const memwb = state['mem_wb'];
        if (memwb && memwb.pc && memwb.valid !== 'BUBBLE') addBadge(memwb.pc, 'WB', BADGE_COLORS.WB);
    } else if (currentModel === 'ooo') {
        const fetch = state['fetch'];
        if (fetch && fetch.pc !== undefined) addBadge(fetch.pc, 'IF', BADGE_COLORS.IF);
        // ROB entries
        const rob = state['rob'];
        if (rob && rob.entries) {
            rob.entries.forEach((entry, i) => {
                if (entry.valid && entry.pc !== undefined) {
                    const label = entry.ready ? `ROB #${i} (ready)` : `ROB #${i}`;
                    addBadge(entry.pc, label, BADGE_COLORS.ROB);
                }
            });
        }
    } else if (currentModel === 'superscalar') {
        // Fetch — add badge for each lane's PC
        const fetch = state['fetch'];
        if (fetch) {
            for (let i = 0; i < numLanes; i++) {
                const lanePC = fetch[`pc_lane_${i}`];
                if (lanePC !== undefined) {
                    addBadge(lanePC, `IF L${i}`, BADGE_COLORS.IF);
                }
            }
        }
        // Wide pipeline registers: if_id, id_ex, ex_mem, mem_wb each have lane_N
        const stageMap = [
            { comp: 'if_id',   stage: 'ID',  color: BADGE_COLORS.ID },
            { comp: 'id_ex',   stage: 'EX',  color: BADGE_COLORS.EX },
            { comp: 'ex_mem',  stage: 'MEM', color: BADGE_COLORS.MEM },
            { comp: 'mem_wb',  stage: 'WB',  color: BADGE_COLORS.WB },
        ];
        for (const { comp, stage, color } of stageMap) {
            const cs = state[comp];
            if (!cs) continue;
            for (let i = 0; i < numLanes; i++) {
                const lane = cs[`lane_${i}`];
                if (lane && lane.pc && lane.valid !== 'BUBBLE') {
                    addBadge(lane.pc, `${stage} L${i}`, color);
                }
            }
        }
    }

    return badges;
}

function buildInstrMap(state) {
    if (!instructionListing.length) return {};

    // PC → instruction text lookup
    const pcToInstr = {};
    for (const entry of instructionListing) {
        pcToInstr[entry.addr] = entry.text;
    }

    function lookup(pcField, validField) {
        if (validField === 'BUBBLE') return '';
        if (!pcField && pcField !== 0) return '';
        const addr = _pcToNum(pcField);
        return pcToInstr[addr] || '';
    }

    const map = {};

    if (currentModel === 'single_cycle') {
        const instr = lookup(state.fetch?.pc);
        for (const id of Object.keys(state)) {
            if (id !== '_cycle') map[id] = instr;
        }
    } else if (currentModel === 'multicycle') {
        const pcLatch = state['pc_latch'];
        const instr = pcLatch ? lookup(pcLatch.pc) : '';
        for (const id of Object.keys(state)) {
            if (id !== '_cycle') map[id] = instr;
        }
    } else if (currentModel === 'pipeline') {
        const ifInstr  = lookup(state.fetch?.pc);
        const idInstr  = lookup(state.if_id?.pc,  state.if_id?.valid);
        const exInstr  = lookup(state.id_ex?.pc,   state.id_ex?.valid);
        const memInstr = lookup(state.ex_mem?.pc,  state.ex_mem?.valid);
        const wbInstr  = lookup(state.mem_wb?.pc,  state.mem_wb?.valid);

        map['fetch'] = ifInstr;  map['imem'] = ifInstr;
        map['if_id'] = idInstr;  map['decode'] = idInstr; map['regfile'] = idInstr;
        map['id_ex'] = exInstr;  map['forwarding'] = exInstr;
        map['alu_mux'] = exInstr; map['alu'] = exInstr;
        map['ex_mem'] = memInstr; map['branch'] = memInstr; map['dmem'] = memInstr;
        map['mem_wb'] = wbInstr;  map['wb'] = wbInstr;
    } else if (currentModel === 'superscalar') {
        const ifInstr = lookup(state.fetch?.pc);
        map['fetch'] = ifInstr; map['imem'] = ifInstr;

        // Wide pipeline registers: show all valid lane instructions joined
        const wideRegs = ['if_id', 'id_ex', 'ex_mem', 'mem_wb'];
        for (const reg of wideRegs) {
            const cs = state[reg];
            if (!cs) continue;
            const parts = [];
            for (let i = 0; i < numLanes; i++) {
                const lane = cs[`lane_${i}`];
                if (lane && lane.valid !== 'BUBBLE') {
                    parts.push(`L${i}:` + lookup(lane.pc));
                }
            }
            map[reg] = parts.filter(p => !p.endsWith(':')).join(' | ');
        }

        // Per-lane decode/alu/wb components
        for (let i = 0; i < numLanes; i++) {
            const ifidLane = state.if_id?.[`lane_${i}`];
            const idInstr = ifidLane && ifidLane.valid !== 'BUBBLE' ? lookup(ifidLane.pc) : '';
            map[`decode_${i}`] = idInstr;

            const idexLane = state.id_ex?.[`lane_${i}`];
            const exInstr = idexLane && idexLane.valid !== 'BUBBLE' ? lookup(idexLane.pc) : '';
            map[`alu_mux_${i}`] = exInstr;
            map[`alu_${i}`] = exInstr;

            const memwbLane = state.mem_wb?.[`lane_${i}`];
            const wbInstr = memwbLane && memwbLane.valid !== 'BUBBLE' ? lookup(memwbLane.pc) : '';
            map[`wb_${i}`] = wbInstr;
        }
    } else if (currentModel === 'ooo') {
        const ifInstr = lookup(state.fetch?.pc);
        map['fetch'] = ifInstr; map['imem'] = ifInstr;
        map['decode'] = ifInstr;
        // ROB/RS/RAT are shared, don't assign a single instruction
    }

    return map;
}

function renderProgramListing(state) {
    if (!instructionListing.length) return;
    const badges = computePipelineBadges(state);

    // Build set of all active fetch PCs (single PC for most models, N for superscalar)
    const fetchPCs = new Set();
    const fetch = state['fetch'];
    if (fetch) {
        if (currentModel === 'superscalar') {
            for (let i = 0; i < numLanes; i++) {
                const lpc = fetch[`pc_lane_${i}`];
                if (lpc !== undefined) fetchPCs.add(_pcToNum(lpc));
            }
        } else if (fetch.pc !== undefined) {
            fetchPCs.add(_pcToNum(fetch.pc));
        }
    }

    // Detect hazard registers for highlighting
    const hazard = state['hazard_det'];
    const hazardRegs = new Set();
    let stalledPC = -1;
    if (hazard && hazard.stall === 'STALL' && hazard.conflicting_regs) {
        for (const r of hazard.conflicting_regs) {
            hazardRegs.add(r);
        }
        // The stalled instruction is in IF/ID
        const ifid = state['if_id'];
        if (ifid && ifid.valid !== 'BUBBLE') {
            stalledPC = _pcToNum(ifid.pc);
        }
    }

    // Build register name set for highlighting
    const hazardRegNames = new Set();
    for (const r of hazardRegs) {
        // Add all forms: x1/X1/r1/R1 for RISC-V, X1 for ARM, eax/EAX for x86
        if (currentRegNames.length > r) {
            hazardRegNames.add(currentRegNames[r].toLowerCase());
        }
        hazardRegNames.add(`x${r}`);
        hazardRegNames.add(`r${r}`);
    }

    let html = '';
    for (const entry of instructionListing) {
        const isFetch = fetchPCs.has(entry.addr);
        const isStalled = entry.addr === stalledPC;
        let rowCls = 'plist-row';
        if (isStalled) rowCls += ' plist-row--stall';
        else if (isFetch) rowCls += ' plist-row--fetch';
        const addrHex = entry.addr.toString(16).padStart(4, '0');

        let badgeHtml = '';
        const entryBadges = badges.get(entry.addr);
        if (entryBadges) {
            for (const b of entryBadges) {
                badgeHtml += `<span class="plist-badge" style="--badge-color:${b.color}">${b.label}</span>`;
            }
        }
        if (isStalled) {
            badgeHtml += `<span class="plist-badge" style="--badge-color:var(--rose)">STALL</span>`;
        }

        // Highlight conflicting registers in the instruction text
        let instrHtml = escapeHtml(entry.text);
        if (isStalled && hazardRegNames.size > 0) {
            instrHtml = highlightHazardRegs(instrHtml, hazardRegNames);
        }

        html += `<div class="${rowCls}">`;
        html += `<span class="plist-addr">${addrHex}</span>`;
        html += `<span class="plist-instr">${instrHtml}</span>`;
        html += `<span class="plist-badges">${badgeHtml}</span>`;
        html += '</div>';
    }
    progListing.innerHTML = html;

    // Follow the active line as execution advances. Scroll only the listing
    // pane itself (never scrollIntoView, which would also move the page).
    if (listingVisible) {
        const activeRow = progListing.querySelector(
            '.plist-row--fetch, .plist-row--stall');
        if (activeRow) scrollRowIntoPane(progListing, activeRow);
    }
}

function scrollRowIntoPane(pane, row) {
    const cRect = pane.getBoundingClientRect();
    const rRect = row.getBoundingClientRect();
    const pad = 8;   // keep a little breathing room at the edges
    if (rRect.top < cRect.top + pad) {
        pane.scrollTop -= (cRect.top + pad) - rRect.top;
    } else if (rRect.bottom > cRect.bottom - pad) {
        pane.scrollTop += rRect.bottom - (cRect.bottom - pad);
    }
}

function highlightHazardRegs(html, hazardRegNames) {
    // Match register operands (word boundaries) and wrap matches in highlight span
    return html.replace(/\b([A-Za-z]+\d+)\b/g, (match) => {
        if (hazardRegNames.has(match.toLowerCase())) {
            return `<span class="plist-hazard-reg">${match}</span>`;
        }
        return match;
    });
}

function escapeHtml(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

// ── Core-C console ───────────────────────────────────────────────
function resetConsole(events) {
    consoleEvents = Array.isArray(events) ? events.slice() : [];
    renderConsole();
}

function appendConsoleEvents(events) {
    if (!Array.isArray(events) || !events.length) return;
    consoleEvents.push(...events);
    renderConsole();
}

function renderConsole() {
    if (!consoleOutput || !consoleStatus) return;
    if (!consoleOpen) {
        consoleStatus.textContent = `${consoleEvents.length} line${consoleEvents.length === 1 ? '' : 's'}`;
        return;
    }
    const state = cycleData[currentCycle];
    const absCycle = state && typeof state._cycle === 'number' ? state._cycle : currentCycle;
    let lo = 0;
    let hi = consoleEvents.length;
    while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (consoleEvents[mid].cycle <= absCycle) lo = mid + 1;
        else hi = mid;
    }
    const shown = consoleEvents.slice(0, lo);
    const pending = consoleEvents.length - lo;
    let html = '';
    shown.forEach((e, i) => {
        const latest = i === shown.length - 1;
        html += `<div class="console__line${latest ? ' console__line--latest' : ''}">` +
            `<span class="console__cycle">cyc ${e.cycle}</span>` +
            `<span class="console__val">${escapeHtml(String(e.value))}</span></div>`;
    });
    if (!consoleEvents.length) {
        html = '<div class="console__empty">no output — call print(expr) in Core-C</div>';
    } else if (!shown.length) {
        html = `<div class="console__pending">first print at cycle ${consoleEvents[0].cycle} — scrub forward</div>` + html;
    }
    if (pending) {
        html += `<div class="console__pending">… ${pending} more later in the run</div>`;
    }
    consoleOutput.innerHTML = html;
    consoleStatus.textContent = pending
        ? `${shown.length} / ${consoleEvents.length} lines`
        : `${shown.length} line${shown.length === 1 ? '' : 's'}`;
    if (consoleOutput.parentElement && currentCycle >= cycleData.length - 1) {
        consoleOutput.parentElement.scrollTop = consoleOutput.parentElement.scrollHeight;
    }
}

function bringConsoleFront() {
    if (!consoleWindow) return;
    consoleWindow.style.zIndex = String(++consoleZ);
}

function clampConsoleWindow() {
    if (!consoleWindow) return;
    const r = consoleWindow.getBoundingClientRect();
    const maxX = Math.max(4, window.innerWidth - r.width - 6);
    const maxY = Math.max(4, window.innerHeight - r.height - 6);
    consoleWindow.style.left = Math.min(maxX, Math.max(4, r.left)) + 'px';
    consoleWindow.style.top = Math.min(maxY, Math.max(4, r.top)) + 'px';
    consoleWindow.style.right = 'auto';
    consoleWindow.style.bottom = 'auto';
}

function setConsoleOpen(open) {
    if (!consoleWindow || !btnConsole) return;
    consoleOpen = open;
    consoleWindow.classList.toggle('open', open);
    btnConsole.classList.toggle('is-active', open);
    btnConsole.setAttribute('aria-expanded', String(open));
    if (open) {
        bringConsoleFront();
        clampConsoleWindow();
        renderConsole();
    }
}

if (btnConsole && consoleWindow) {
    btnConsole.addEventListener('click', () => setConsoleOpen(!consoleOpen));
    document.getElementById('btn-console-close').addEventListener('click', () => setConsoleOpen(false));
    document.getElementById('btn-console-clear').addEventListener('click', () => resetConsole([]));
    consoleWindow.addEventListener('pointerdown', bringConsoleFront);
    const consoleHeader = consoleWindow.querySelector('[data-console-drag]');
    consoleHeader.addEventListener('pointerdown', (e) => {
        if (e.button !== 0 || e.target.closest('button, input, label')) return;
        const r = consoleWindow.getBoundingClientRect();
        consoleWindow.style.left = r.left + 'px';
        consoleWindow.style.top = r.top + 'px';
        consoleWindow.style.right = 'auto';
        consoleWindow.style.bottom = 'auto';
        consoleDrag = {dx: e.clientX - r.left, dy: e.clientY - r.top};
        document.body.classList.add('console-dragging');
        e.preventDefault();
    });
    document.addEventListener('pointermove', (e) => {
        if (!consoleDrag) return;
        const r = consoleWindow.getBoundingClientRect();
        const maxX = Math.max(4, window.innerWidth - r.width - 4);
        const maxY = Math.max(4, window.innerHeight - r.height - 4);
        consoleWindow.style.left = Math.min(maxX, Math.max(4, e.clientX - consoleDrag.dx)) + 'px';
        consoleWindow.style.top = Math.min(maxY, Math.max(4, e.clientY - consoleDrag.dy)) + 'px';
    });
    document.addEventListener('pointerup', () => {
        if (!consoleDrag) return;
        consoleDrag = null;
        document.body.classList.remove('console-dragging');
    });
    document.addEventListener('pointercancel', () => {
        consoleDrag = null;
        document.body.classList.remove('console-dragging');
    });
}

function showProgramListing() {
    if (!listingVisible && instructionListing.length) {
        progInput.style.display = 'none';
        progListing.style.display = 'block';
        listingVisible = true;
    }
}

function hideProgramListing() {
    progInput.style.display = '';
    progListing.style.display = 'none';
    listingVisible = false;
}

// Click listing to go back to edit mode
progListing.addEventListener('click', () => hideProgramListing());

// ── Program parsing ──────────────────────────────────────────────
function parseProgram() {
    const lines = progInput.value.split('\n');
    const program = [];

    if (currentProgramFormat === 'bytes') {
        for (const line of lines) {
            const trimmed = line.split('#')[0].split(';')[0].trim();
            if (!trimmed) continue;
            const tokens = trimmed.split(/\s+/);
            for (const token of tokens) {
                if (token) program.push(parseInt(token, 16));
            }
        }
    } else {
        for (const line of lines) {
            const trimmed = line.split('#')[0].trim();
            if (trimmed) program.push(trimmed);
        }
    }
    return program;
}

// ── API calls ────────────────────────────────────────────────────
async function loadTopology() {
    const preset = getPresetName();
    try {
        let url = `${API}/topology/${preset}`;
        const params = new URLSearchParams();
        if (currentModel === 'superscalar') params.set('num_lanes', numLanes);
        if (bpSel.value) {
            params.set('branch_predictor', bpSel.value);
            params.set('prediction_stage', bpStage);
        }
        if (params.toString()) url += `?${params}`;
        const res = await fetch(url);
        if (!res.ok) {
            const err = await res.json();
            console.warn('Topology load failed:', err.error || res.statusText);
            svg.selectAll('*').remove();
            return;
        }
        const topo = await res.json();
        renderTopology(topo);
    } catch (e) {
        console.error('Failed to load topology:', e);
    }
}

async function runSimulation() {
    // Source (C) mode: Run means compile-and-run — the editor holds C source,
    // which must never reach the assembler or the hex parser. compileAndRun
    // switches to Assembly mode itself before re-invoking us (no recursion).
    if (currentInputMode === 'c' &&
            typeof CompilerTab !== 'undefined' && CompilerTab.compileAndRun) {
        await CompilerTab.compileAndRun();
        return;
    }
    const preset = getPresetName();
    const autoCycles = !!(autoCyclesChk && autoCyclesChk.checked);
    const cycles = Math.max(1, Math.min(parseInt(numCyclesIn.value) || 20, 2000));
    const initialInput = readInitialInput();
    if (initialInput === undefined) {
        alert('C input must be a signed decimal or 0x hexadecimal 32-bit integer.');
        return;
    }

    const body = { preset, cycles, num_lanes: numLanes, initial_input: initialInput };
    if (autoCycles) body.run_to_completion = true;
    if (currentModel === 'configurable') body.cycle_costs = cfgCosts();
    const cacheCfg = cacheRequestConfig();
    if (cacheCfg) body.cache = cacheCfg;
    // Any open device window opts the run into the MMIO bus (and re-plays the
    // scripted keyboard/button events accumulated so far).
    if (window.DevicesUI && DevicesUI.requestSpec) {
        const devSpec = DevicesUI.requestSpec();
        if (devSpec) body.devices = devSpec;
    }

    const bpValue = bpSel.value;
    if (bpValue) {
        body.branch_predictor = bpValue;
        body.prediction_stage = bpStage;
    }

    if (currentInputMode === 'asm') {
        body.input_mode = 'asm';
        body.asm_text = progInput.value;
    } else {
        body.program = parseProgram();
    }

    stopLiveSession();
    if (isLiveBudget()) {
        await startLiveRun(body);
        return;
    }
    await runFiniteSimulation(body);
}

async function runFiniteSimulation(body) {
    const autoCycles = !!body.run_to_completion;
    try {
        btnRun.disabled = true;
        btnRun.textContent = 'Running...';
        const res = await fetch(`${API}/simulate`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(body),
        });
        const data = await res.json();
        if (data.error) {
            alert(data.error);
            return;
        }

        if (data.reg_names) currentRegNames = data.reg_names;

        cycleData = data.cycles;
        resetConsole(data.console_events || []);
        lastRunRequest = body;
        lastRunKind = 'finite';
        if (window.DevicesUI && DevicesUI.onRun) DevicesUI.onRun(data);
        if (data.time_model) updateCfgReadout(data.time_model);
        updateCacheReadout(data.cache_stats);
        // Auto mode: report how many cycles the run actually took (and warn
        // if the program never settled within the server's 10k-cycle cap).
        if (autoCycles && numCyclesIn) {
            numCyclesIn.value = Math.max(0, cycleData.length - 1);
            if (data.completed === false) {
                console.warn('Run did not settle within the 10,000-cycle cap;' +
                             ' showing the first 10,000 cycles.');
            }
        }
        currentCycle = 0;
        slider.max = cycleData.length - 1;
        slider.disabled = false;
        btnPrev.disabled = false;
        btnNext.disabled = false;
        btnPlay.disabled = false;

        // Build instruction listing and show it
        buildInstructionListing();
        showProgramListing();

        displayCycle(0);
        if (restoreCycleAfterRun != null) {
            // 'end' = land on the new trace's last cycle (input injection and
            // post-run window opens); a number = an explicit cycle. A plain
            // Run clears nothing here and stays at 0 so stepping works.
            const target = restoreCycleAfterRun === 'end'
                ? cycleData.length - 1
                : Math.min(restoreCycleAfterRun, cycleData.length - 1);
            restoreCycleAfterRun = null;
            displayCycle(target);
        }
    } catch (e) {
        console.error('Simulation failed:', e);
        alert('Simulation failed: ' + e.message);
    } finally {
        btnRun.disabled = false;
        btnRun.textContent = 'Run';
    }
}

// ── Live ("Unlimited") runs ──────────────────────────────────────
// A live session keeps the CPU on the server; each poll returns only the new
// cycles. The page retains a rolling window so memory stays bounded while the
// run itself can continue indefinitely.
function isLiveBudget() {
    return !!(cycleBudgetSel && cycleBudgetSel.value === 'live'
        && !(autoCyclesChk && autoCyclesChk.checked));
}

function liveSpeed() {
    return LIVE_SPEEDS[(liveSpeedSel && liveSpeedSel.value) || '1']
        || LIVE_SPEEDS['1'];
}

function liveSnapshot() {
    return (liveSnapshotSel && liveSnapshotSel.value) === 'tick' ? 'tick' : 'cycle';
}

function liveWindowSize() {
    if (liveSnapshot() === 'tick') return LIVE_WINDOW_STREAM;
    // Each tick's first state carries the only full display baseline, so a
    // window smaller than the chunk would drop it and the replay would start
    // from zeros (sprites lose their pattern/palette). Cover at least one tick.
    return Math.max(LIVE_WINDOW, liveSpeed().chunk);
}

function syncLiveControls() {
    if (liveControls) liveControls.hidden = !isLiveBudget();
}

function stopLiveSession() {
    if (liveTimer) { clearTimeout(liveTimer); liveTimer = null; }
    if (liveSession) {
        const sid = liveSession;
        liveSession = null;
        fetch(`${API}/live/stop`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({session: sid}),
        }).catch(() => {});
    }
    if (lastRunKind === 'live') {
        lastRunRequest = null;
        lastRunKind = null;
    }
    if (btnRun.textContent === 'Stop') btnRun.textContent = 'Run';
}

async function startLiveRun(body) {
    btnRun.disabled = true;
    btnRun.textContent = 'Starting...';
    try {
        const res = await fetch(`${API}/live/start`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(body),
        });
        const data = await res.json();
        if (data.error) { alert(data.error); return; }
        if (data.reg_names) currentRegNames = data.reg_names;
        cycleData = data.cycles || [];
        resetConsole(data.console_events || []);
        if (window.DevicesUI && DevicesUI.onRun) DevicesUI.onRun(data);
        if (data.cache_stats) updateCacheReadout(data.cache_stats);
        currentCycle = 0;
        slider.max = Math.max(0, cycleData.length - 1);
        slider.disabled = false;
        btnPrev.disabled = false;
        btnNext.disabled = false;
        btnPlay.disabled = false;
        buildInstructionListing();
        showProgramListing();
        displayCycle(0);
        restoreCycleAfterRun = null;
        liveSession = data.session;
        lastRunRequest = body;
        lastRunKind = 'live';
        btnRun.textContent = 'Stop';
        liveTimer = setTimeout(liveTick, liveSpeed().poll);
    } catch (e) {
        console.error('Live start failed:', e);
        alert('Live start failed: ' + e.message);
    } finally {
        btnRun.disabled = false;
    }
}

async function liveTick() {
    liveTimer = null;
    if (!liveSession) return false;
    if (liveInFlight) {
        // A previous session's tick was still returning when this one was
        // scheduled (Run->Stop->Run); retry rather than stall the new session.
        liveTimer = setTimeout(liveTick, 50);
        return false;
    }
    liveInFlight = true;
    const sid = liveSession;
    const speed = liveSpeed();
    try {
        const res = await fetch(`${API}/live/tick`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({session: sid, cycles: speed.chunk,
                                  snapshot: liveSnapshot()}),
        });
        const data = await res.json();
        if (liveSession !== sid) return false;   // stopped while this tick was queued
        if (data.error) { stopLiveSession(); return false; }
        if (data.cache_stats) updateCacheReadout(data.cache_stats);
        appendConsoleEvents(data.console_events || []);
        appendLiveStates(data.cycles || []);
    } catch (e) {
        console.warn('Live tick failed:', e);
        stopLiveSession();
        return false;
    } finally {
        liveInFlight = false;
        // Self-schedule: the wait starts after the response, so it never
        // overlaps a tick and 'Max' (0 ms) runs as fast as the server answers.
        if (liveSession === sid && liveTimer === null) {
            liveTimer = setTimeout(liveTick, liveSpeed().poll);
        }
    }
    return true;
}

function appendLiveStates(states) {
    if (!states.length) return;
    const atEnd = currentCycle >= cycleData.length - 1;
    cycleData = cycleData.concat(states);
    const windowSize = liveWindowSize();
    if (cycleData.length > windowSize) {
        const dropped = cycleData.length - windowSize;
        cycleData.splice(0, dropped);
        currentCycle = Math.max(0, currentCycle - dropped);
        // Device replay caches are index-based; shift them with the window.
        if (window.DevicesUI && DevicesUI.onWindowSlide) DevicesUI.onWindowSlide(dropped);
    }
    slider.max = Math.max(0, cycleData.length - 1);
    displayCycle(atEnd ? cycleData.length - 1 : currentCycle);
}

// ── Event handlers ───────────────────────────────────────────────
btnRun.addEventListener('click', async () => {
    if (liveSession) { stopLiveSession(); return; }
    if (!topology) await loadTopology();
    await runSimulation();
});

slider.addEventListener('input', () => displayCycle(parseInt(slider.value)));
btnPrev.addEventListener('click', () => displayCycle(currentCycle - 1));
btnNext.addEventListener('click', () => displayCycle(currentCycle + 1));
// Playback rate in trace cycles per second. The player is time-based on
// requestAnimationFrame: at high rates it advances several cycles per screen
// refresh, so it is not limited by the 4 ms setTimeout/setInterval clamp.
// Skipped cycles are just not painted; the trace is precomputed, so playback
// speed never changes the simulated results.
const PLAY_RATES = {
    '1': 2.5, '4': 10, '10': 25, '30': 75,
    '100': 250, '300': 750, 'max': 3600,
};
function playRate() {
    return PLAY_RATES[playSpeedSel.value] || PLAY_RATES['1'];
}
function stopPlayback() {
    if (playRaf) cancelAnimationFrame(playRaf);
    playRaf = null;
}
function playbackFrame(now) {
    // Cap the delta so returning from a background tab does not leap forward.
    const dt = Math.min(200, now - playLast);
    playLast = now;
    playAcc += dt * playRate() / 1000;
    const steps = Math.floor(playAcc);
    if (steps > 0) {
        playAcc -= steps;
        displayCycle(Math.min(currentCycle + steps, cycleData.length - 1));
    }
    if (currentCycle >= cycleData.length - 1) {
        playing = false;
        playRaf = null;
        btnPlay.innerHTML = '&#9654; Play';
        if (window.DevicesUI && DevicesUI.onPlay) DevicesUI.onPlay(false);
        return;
    }
    playRaf = requestAnimationFrame(playbackFrame);
}
function startPlayback() {
    stopPlayback();
    playAcc = 0;
    playLast = performance.now();
    playRaf = requestAnimationFrame(playbackFrame);
}
btnPlay.addEventListener('click', () => {
    if (playing) {
        playing = false;
        stopPlayback();
        btnPlay.innerHTML = '&#9654; Play';
        if (window.DevicesUI && DevicesUI.onPlay) DevicesUI.onPlay(false);
    } else {
        playing = true;
        btnPlay.innerHTML = '&#9646;&#9646; Pause';
        if (window.DevicesUI && DevicesUI.onPlay) DevicesUI.onPlay(true);
        startPlayback();
    }
});
playSpeedSel.addEventListener('change', () => {
    if (playing) startPlayback();
});

// Keyboard shortcuts
document.addEventListener('keydown', e => {
    // Close full-screen editor on Escape (even from within textarea)
    if (e.key === 'Escape' && fsOverlay.classList.contains('active')) {
        closeFullscreenEditor(false);
        return;
    }
    if (e.key === 'Escape' && fullMemWindow.classList.contains('active')) {
        closeFullMem();
        return;
    }
    if (e.key === 'Escape' && exampleOverlay.classList.contains('active')) {
        closeExamplesModal();
        return;
    }
    if (e.target.tagName === 'TEXTAREA' || e.target.tagName === 'INPUT') return;
    if (e.key === 'ArrowLeft')  displayCycle(currentCycle - 1);
    if (e.key === 'ArrowRight') displayCycle(currentCycle + 1);
    if (e.key === ' ') { e.preventDefault(); btnPlay.click(); }
    if (e.key === 'Escape') {
        if (detailPanelOpen) closeDetailPanel();
        else if (programHelpOpen) setProgramHelpOpen(false);
        else if (helpMenuList && !helpMenuList.hidden) setHelpMenu(false);
        else toggleCheatsheet(false);
    }
});

// ── Copy-to-clipboard buttons ────────────────────────────────────
function flashCopied(btn) {
    btn.classList.add('copied');
    btn.textContent = 'Copied!';
    setTimeout(() => {
        btn.classList.remove('copied');
        btn.textContent = 'Copy';
    }, 1200);
}

document.getElementById('btn-copy-code').addEventListener('click', () => {
    const text = progInput.value;
    navigator.clipboard.writeText(text).then(() => {
        flashCopied(document.getElementById('btn-copy-code'));
    });
});

document.getElementById('btn-clear-code').addEventListener('click', () => {
    progInput.value = '';
    hideProgramListing();
    // Drop the C/asm buffers too, or a mode round-trip would restore the
    // program that was just cleared.
    if (typeof CompilerTab !== 'undefined' && CompilerTab.clearBuffers) {
        CompilerTab.clearBuffers();
    }
    progInput.focus();
});

document.getElementById('btn-copy-regs').addEventListener('click', () => {
    if (!cycleData.length) return;
    const state = cycleData[currentCycle];
    let text = `Cycle ${currentCycle} — Registers\n`;
    for (const key of Object.keys(state)) {
        const comp = state[key];
        if (comp && typeof comp === 'object' && comp.registers) {
            const regs = comp.registers;
            for (let i = 0; i < regs.length; i++) {
                const name = i < currentRegNames.length ? currentRegNames[i] : `r${i}`;
                const hex = '0x' + ((regs[i] >>> 0) & 0xFFFFFFFF).toString(16).padStart(8, '0').toUpperCase();
                text += `${name.padEnd(6)} ${hex}  (${regs[i]})\n`;
            }
            break;
        }
    }
    navigator.clipboard.writeText(text).then(() => {
        flashCopied(document.getElementById('btn-copy-regs'));
    });
});

document.getElementById('btn-copy-mem').addEventListener('click', () => {
    if (!cycleData.length) return;
    const state = cycleData[currentCycle];
    const label = memViewMode === 'dmem' ? 'Data Memory' : 'Instruction Memory';
    let text = `Cycle ${currentCycle} — ${label}\n`;
    if (memViewMode === 'dmem') {
        const dmem = state['dmem'];
        if (dmem && dmem.memory) {
            const mem = dmem.memory;
            const hi = dmem.memory_hi || {};
            const cells = [];
            for (let i = 0; i < mem.length; i++) if (mem[i] !== 0) cells.push([i, mem[i]]);
            for (const k in hi) if (hi[k] !== 0) cells.push([+k, hi[k]]);
            cells.sort((a, b) => a[0] - b[0]);
            for (const [i, v] of cells) {
                const addr = '0x' + (i * 4).toString(16).padStart(4, '0');
                const hex = '0x' + ((v >>> 0) & 0xFFFFFFFF).toString(16).padStart(8, '0').toUpperCase();
                text += `${addr}: ${hex}  (${v})\n`;
            }
            if (!cells.length) text += '(all zeros)\n';
        }
    } else {
        const imem = state['imem'];
        if (imem && imem.program) {
            for (let i = 0; i < imem.program.length; i++) {
                const addr = '0x' + (i * 4).toString(16).padStart(4, '0');
                const hex = '0x' + ((imem.program[i] >>> 0) & 0xFFFFFFFF).toString(16).padStart(8, '0').toUpperCase();
                text += `${addr}: ${hex}\n`;
            }
        }
    }
    navigator.clipboard.writeText(text).then(() => {
        flashCopied(document.getElementById('btn-copy-mem'));
    });
});

// ── Navigation state ───────────────────────────────────────────────
function snapshotRunSettings() {
    return {
        cycles: numCyclesIn ? numCyclesIn.value : null,
        budget: cycleBudgetSel ? cycleBudgetSel.value : null,
        auto: !!(autoCyclesChk && autoCyclesChk.checked),
        initialInput: initialInputIn ? initialInputIn.value : '0',
        cfg: cfgCosts(),
        cache: cacheEnableChk ? {
            enabled: cacheEnableChk.checked,
            config: cacheRequestConfig(),
        } : null,
    };
}

async function restoreRunSettings(settings) {
    if (!settings || typeof settings !== 'object') return;
    if (autoCyclesChk) autoCyclesChk.checked = !!settings.auto;
    if (cycleBudgetSel && settings.budget != null) {
        const value = String(settings.budget);
        if (Array.from(cycleBudgetSel.options).some(o => o.value === value)) {
            cycleBudgetSel.value = value;
        }
    }
    if (numCyclesIn && settings.cycles != null) numCyclesIn.value = String(settings.cycles);
    if (initialInputIn && settings.initialInput != null) {
        initialInputIn.value = String(settings.initialInput);
    }
    if (numCyclesIn) {
        numCyclesIn.disabled = !!(autoCyclesChk && autoCyclesChk.checked)
            || !!(cycleBudgetSel && cycleBudgetSel.value === 'live');
    }
    syncLiveControls();

    if (settings.cfg && typeof settings.cfg === 'object') {
        cfgRanges.forEach(r => {
            const value = parseInt(settings.cfg[r.dataset.class], 10);
            if (Number.isFinite(value)) r.value = value;
        });
        cfgSyncLabels();
    }

    const cache = settings.cache;
    if (cache && cacheEnableChk) {
        cacheEnableChk.checked = !!cache.enabled;
        if (cache.config && typeof cache.config === 'object') {
            await cacheMetaReady;
            for (const key of ['size_kb', 'line_bytes', 'assoc', 'miss_penalty']) {
                if (cache.config[key] != null) cacheSetKnob(key, cache.config[key]);
            }
            if (cachePolicySel && cache.config.policy) {
                cachePolicySel.value = cache.config.policy;
            }
            if (cacheWriteSel && cache.config.write_policy) {
                cacheWriteSel.value = cache.config.write_policy;
            }
            if (cacheTimingChk) cacheTimingChk.checked = !!cache.config.timing_enabled;
        }
        if (cacheBody) cacheBody.style.display = cacheEnableChk.checked ? 'block' : 'none';
        cacheSyncLabels();
        cacheSyncTimingAvailability();
        if (!cacheEnableChk.checked) updateCacheReadout(null);
    }
}

function saveNavigationState() {
    try {
        sessionStorage.setItem(NAV_STATE_KEY, JSON.stringify({
            version: 1,
            isa: currentISA,
            model: currentModel,
            inputMode: currentInputMode,
            program: progInput.value,
            listingVisible,
            currentCycle,
            settings: snapshotRunSettings(),
            compiler: window.CompilerTab && CompilerTab.snapshot
                ? CompilerTab.snapshot() : null,
            devices: window.DevicesUI && DevicesUI.snapshot
                ? DevicesUI.snapshot() : null,
            run: lastRunRequest ? {kind: lastRunKind, request: lastRunRequest} : null,
            liveSession,
        }));
    } catch (e) {
        console.warn('Could not save simulator navigation state:', e);
    }
}

function loadNavigationState() {
    try {
        const raw = sessionStorage.getItem(NAV_STATE_KEY);
        if (!raw) return null;
        const saved = JSON.parse(raw);
        if (!saved || saved.version !== 1
                || saved.isa !== currentISA || saved.model !== currentModel) {
            sessionStorage.removeItem(NAV_STATE_KEY);
            return null;
        }
        if (saved.run && saved.run.request
                && saved.run.request.preset !== `${currentISA}/${currentModel}`) {
            sessionStorage.removeItem(NAV_STATE_KEY);
            return null;
        }
        return saved;
    } catch (e) {
        console.warn('Could not restore simulator navigation state:', e);
        return null;
    }
}

async function restoreNavigationState(saved) {
    await restoreRunSettings(saved.settings);
    if (window.CompilerTab && CompilerTab.restore) CompilerTab.restore(saved.compiler);
    if (window.DevicesUI && DevicesUI.restore) DevicesUI.restore(saved.devices);

    const mode = saved.inputMode === 'hex' || saved.inputMode === 'c'
        ? saved.inputMode : 'asm';
    if (mode !== currentInputMode) switchInputMode(mode);
    if (typeof saved.program === 'string') progInput.value = saved.program;

    if (!saved.run || !saved.run.request) {
        if (saved.listingVisible === false) hideProgramListing();
        return;
    }

    if (saved.run.kind === 'finite') {
        restoreCycleAfterRun = Number.isFinite(saved.currentCycle) ? saved.currentCycle : 0;
        await runFiniteSimulation(saved.run.request);
        if (saved.listingVisible === false) hideProgramListing();
        return;
    }

    if (saved.run.kind === 'live') {
        const request = saved.run.request;
        if (typeof saved.liveSession === 'string' && saved.liveSession) {
            lastRunRequest = request;
            lastRunKind = 'live';
            liveSession = saved.liveSession;
            btnRun.textContent = 'Stop';
            slider.disabled = false;
            btnPrev.disabled = false;
            btnNext.disabled = false;
            btnPlay.disabled = false;
            buildInstructionListing();
            if (saved.listingVisible) showProgramListing();
            const resumed = await liveTick();
            if (!resumed) {
                console.info('Saved live session expired; restarting from its request.');
                await startLiveRun(request);
            }
        } else {
            await startLiveRun(request);
        }
        if (saved.listingVisible === false) hideProgramListing();
    }
}

if (btnLab) btnLab.addEventListener('click', saveNavigationState);
window.addEventListener('pagehide', saveNavigationState);

// ── Initialization ───────────────────────────────────────────────
async function init() {
    const labHandoff = !!window.__labHandoffActive;
    if (labHandoff) {
        delete window.__labHandoffActive;
        try { sessionStorage.removeItem(NAV_STATE_KEY); } catch (_) { /* storage blocked */ }
    }
    try {
        const res = await fetch(`${API}/isa/${currentISA}`);
        const info = await res.json();
        currentRegNames = info.reg_names;
        currentProgramFormat = info.program_format;
        // Default to assembly mode with assembly text
        if (info.demo_program_asm) {
            progInput.value = info.demo_program_asm;
            switchInputMode('asm');
        } else {
            progInput.value = info.demo_program_text;
            switchInputMode('hex');
        }
    } catch (e) {
        console.error('Failed to load initial ISA info:', e);
    }
    // Program Lab handoff (stashed by the inline consumer in the template):
    // the lab's compiled assembly replaces the demo program for this load.
    if (window.__labHandoffAsm) {
        progInput.value = window.__labHandoffAsm;
        switchInputMode('asm');
        delete window.__labHandoffAsm;
    }
    if (window.__labHandoffInput != null && initialInputIn) {
        initialInputIn.value = String(window.__labHandoffInput);
        delete window.__labHandoffInput;
    }
    updatePanelVisibility();
    // Populate predictors BEFORE the first topology load: loadTopology() builds
    // its query from bpSel.value, so the initial diagram must see the
    // default/saved predictor (otherwise the first paint omits it).
    await loadPredictors();
    await loadTopology();
    loadCheatsheet();
    // Initialize the Core-C compiler tab (null-guarded inside the module).
    if (typeof CompilerTab !== 'undefined' && CompilerTab.init) {
        CompilerTab.init();
    }
    if (!labHandoff) {
        const saved = loadNavigationState();
        if (saved) await restoreNavigationState(saved);
    }
}

// ── Interface for compiler_tab.js (separate script) ──────────────
// compiler_tab.js runs in its own script scope and cannot see this module's
// const/let/functions directly, so the few it needs are exposed here. This is
// the documented, minimal surface (keep it stable if either file changes).
window.CpuSim = {
    get API() { return API; },
    get currentISA() { return currentISA; },
    get progInput() { return progInput; },
    switchInputMode: (m) => switchInputMode(m),
    loadTopology: () => loadTopology(),
    runSimulation: () => runSimulation(),
};

init();
