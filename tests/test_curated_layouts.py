"""Contracts for the ISA-aware curated datapath layouts."""
import json
import os
import shutil
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sim.component import generate_topology
from sim.harness import build_cpu

ROOT = os.path.join(os.path.dirname(__file__), "..")
ISAS = ("riscv", "rv32e", "rv32im", "rv32em", "arm", "x86")
FLAG_COMPONENTS = {
    "flags_reg", "flag_mux", "flags_select", "committed_flags",
    "branch_alu", "flagset_gate",
}
ARCH_FLAG_COMPONENTS = FLAG_COMPONENTS - {"branch_alu"}

LAYOUT_SCRIPT = r"""
const fs = require('fs');
const vm = require('vm');
const root = process.argv[1];
const context = { window: {} };
vm.createContext(context);
for (const name of ['single_cycle', 'multicycle', 'pipeline', 'superscalar', 'ooo']) {
    const file = `${root}/ui/static/js/layouts/${name}.js`;
    vm.runInContext(fs.readFileSync(file, 'utf8'), context, { filename: file });
}
const layouts = {};
for (const isa of ['riscv', 'rv32e', 'rv32im', 'rv32em', 'arm', 'x86']) {
    layouts[`${isa}/single_cycle`] = context.window.getSingleCycleLayout(isa);
    layouts[`${isa}/configurable`] = context.window.getSingleCycleLayout(isa);
    layouts[`${isa}/multicycle`] = context.window.getMulticycleLayout(isa);
    layouts[`${isa}/pipeline`] = context.window.getPipelineLayout(isa);
    layouts[`${isa}/ooo`] = context.window.getOoOLayout(isa);
    for (let lanes = 1; lanes <= 6; lanes++) {
        layouts[`${isa}/superscalar/${lanes}`] = context.window.getSuperscalarLayout(lanes, isa);
    }
}
process.stdout.write(JSON.stringify(layouts));
"""

LAYOUT_SELECTOR_SCRIPT = r"""
const fs = require('fs');
const vm = require('vm');
const root = process.argv[1];

function extractFunction(source, name) {
    const start = source.indexOf(`function ${name}(`);
    if (start < 0) throw new Error(`missing function ${name}`);
    const bodyStart = source.indexOf('{', start);
    let depth = 0;
    for (let i = bodyStart; i < source.length; i++) {
        if (source[i] === '{') depth++;
        if (source[i] === '}' && --depth === 0) return source.slice(start, i + 1);
    }
    throw new Error(`unterminated function ${name}`);
}

for (const [file, name, extra] of [
    ['cpu_simulator.js', 'getLayoutForModel', { numLanes: 3 }],
    ['program_lab.js', 'layoutForModel', { lanesSel: { value: '3' } }],
]) {
    const path = `${root}/ui/static/js/${file}`;
    const source = extractFunction(fs.readFileSync(path, 'utf8'), name);
    for (const isa of ['riscv', 'rv32e', 'rv32im', 'rv32em', 'arm', 'x86']) {
        const window = {
            getSingleCycleLayout: value => ({ model: 'single_cycle', isa: value }),
        };
        const context = { window, isaSel: { value: isa }, console, ...extra };
        vm.createContext(context);
        vm.runInContext(source, context, { filename: path });
        const layout = context[name]('configurable');
        if (!layout || layout.model !== 'single_cycle' || layout.isa !== isa) {
            throw new Error(`${file}: configurable did not use the ${isa} single-cycle layout`);
        }
    }
}
"""


@unittest.skipUnless(shutil.which("node"), "Node.js is required to execute layout contracts")
class TestCuratedLayouts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        result = subprocess.run(
            ["node", "-e", LAYOUT_SCRIPT, ROOT],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode:
            raise RuntimeError(result.stderr or "layout evaluation failed")
        cls.layouts = json.loads(result.stdout)

    def layout(self, isa, model, lanes=None):
        key = f"{isa}/{model}"
        if lanes is not None:
            key += f"/{lanes}"
        return self.layouts[key]

    def test_configurable_uses_single_cycle_layout_in_both_frontends(self):
        result = subprocess.run(
            ["node", "-e", LAYOUT_SELECTOR_SCRIPT, ROOT],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr or "layout selector evaluation failed")

    @staticmethod
    def edges(layout):
        return {(wire["from"], wire["to"]) for wire in layout["wires"]}

    def assert_edges(self, layout, expected):
        missing = set(expected) - self.edges(layout)
        self.assertFalse(missing, f"missing curated wires: {sorted(missing)}")

    def test_every_wire_endpoint_resolves(self):
        for name, layout in self.layouts.items():
            for wire in layout["wires"]:
                for endpoint in (wire["from"], wire["to"]):
                    component, port = endpoint.split(".")
                    self.assertIn(component, layout["components"], name)
                    self.assertIn(port, layout["components"][component]["ports"], f"{name}: {endpoint}")

    def test_riscv_layouts_have_no_architectural_flag_blocks(self):
        for isa in ISAS[:4]:
            for name, layout in self.layouts.items():
                if not name.startswith(f"{isa}/"):
                    continue
                self.assertFalse(ARCH_FLAG_COMPONENTS.intersection(layout["components"]), name)
                if name.endswith("/ooo"):
                    self.assertIn("branch_alu", layout["components"], name)

    def test_arm_in_order_layouts_route_comparator_or_latched_flags(self):
        expected = {
            ("alu.overflow", "flags_reg.alu_overflow_in"),
            ("decode.sets_flags", "flags_reg.write_flags"),
            ("decode.branch_compare", "flag_mux.select"),
            ("alu.zero", "flag_mux.a_zero"),
            ("alu.result", "flag_mux.a_result"),
            ("alu.overflow", "flag_mux.a_overflow"),
            ("flags_reg.zero_out", "flag_mux.b_zero"),
            ("flags_reg.result_out", "flag_mux.b_result"),
            ("flags_reg.overflow_out", "flag_mux.b_overflow"),
            ("flag_mux.zero_out", "branch.alu_zero"),
            ("flag_mux.result_out", "branch.alu_result"),
            ("flag_mux.overflow_out", "branch.alu_overflow"),
        }
        for model in ("single_cycle", "configurable", "multicycle"):
            with self.subTest(model=model):
                layout = self.layout("arm", model)
                self.assertIn("flag_mux", layout["components"])
                self.assert_edges(layout, expected)

    def test_arm_pipeline_carries_selected_flags_with_the_branch(self):
        expected = {
            ("alu.overflow", "flags_reg.alu_overflow_in"),
            ("id_ex.write_flags_out", "flags_reg.write_flags"),
            ("id_ex.branch_compare_out", "flag_mux.select"),
            ("alu.overflow", "flag_mux.a_overflow"),
            ("flags_reg.overflow_out", "flag_mux.b_overflow"),
            ("flag_mux.overflow_out", "ex_mem.flags_overflow_in"),
            ("ex_mem.flags_overflow_out", "branch.alu_overflow"),
        }
        self.assert_edges(self.layout("arm", "pipeline"), expected)

    def test_arm_superscalar_selects_all_flags_from_the_same_lane(self):
        for lanes in range(1, 7):
            with self.subTest(lanes=lanes):
                layout = self.layout("arm", "superscalar", lanes)
                expected = {
                    ("flags_select.alu_overflow_out", "flags_reg.alu_overflow_in"),
                    ("flags_select.write_flags_out", "flags_reg.write_flags"),
                    ("ex_mem.branch_compare_out_0", "flag_mux.select"),
                    ("ex_mem.alu_overflow_out_0", "flag_mux.a_overflow"),
                    ("flags_reg.overflow_out", "flag_mux.b_overflow"),
                    ("flag_mux.overflow_out", "branch.alu_overflow"),
                }
                for lane in range(lanes):
                    expected.update({
                        (f"alu_{lane}.overflow", f"ex_mem.alu_overflow_in_{lane}"),
                        (f"ex_mem.alu_overflow_out_{lane}", f"flags_select.alu_overflow_{lane}"),
                        (f"ex_mem.write_flags_out_{lane}", f"flags_select.write_flags_{lane}"),
                    })
                self.assert_edges(layout, expected)

    def test_arm_ooo_commits_flags_before_branch_resolution(self):
        expected = {
            ("decode.sets_flags", "flagset_gate.a"),
            ("decode.branch", "flagset_gate.b"),
            ("flagset_gate.out", "rob.dispatch_write_flags"),
            ("alu.overflow", "rob.complete_overflow"),
            ("rob.commit_write_flags", "committed_flags.commit_write_flags"),
            ("rob.commit_value", "committed_flags.commit_value"),
            ("rob.commit_overflow", "committed_flags.commit_overflow"),
            ("decode.branch_compare", "flag_mux.select"),
            ("branch_alu.overflow", "flag_mux.a_overflow"),
            ("committed_flags.overflow_out", "flag_mux.b_overflow"),
            ("flag_mux.overflow_out", "branch.alu_overflow"),
            ("alu_mux.alu_a", "branch_alu.a"),
            ("alu_mux.alu_b", "branch_alu.b"),
            ("decode.alu_op", "branch_alu.op"),
        }
        self.assert_edges(self.layout("arm", "ooo"), expected)

    def test_x86_in_order_layouts_use_the_flags_register(self):
        expected = {
            ("alu.overflow", "flags_reg.alu_overflow_in"),
            ("decode.write_flags", "flags_reg.write_flags"),
            ("flags_reg.zero_out", "branch.alu_zero"),
            ("flags_reg.result_out", "branch.alu_result"),
            ("flags_reg.overflow_out", "branch.alu_overflow"),
        }
        for model in ("single_cycle", "configurable", "multicycle"):
            with self.subTest(model=model):
                layout = self.layout("x86", model)
                self.assertNotIn("flag_mux", layout["components"])
                self.assert_edges(layout, expected)

    def test_x86_pipeline_carries_overflow_into_the_branch_stage(self):
        expected = {
            ("alu.overflow", "flags_reg.alu_overflow_in"),
            ("id_ex.write_flags_out", "flags_reg.write_flags"),
            ("flags_reg.overflow_out", "ex_mem.flags_overflow_in"),
            ("ex_mem.flags_overflow_out", "branch.alu_overflow"),
        }
        self.assert_edges(self.layout("x86", "pipeline"), expected)

    def test_x86_ooo_uses_committed_flags_without_a_branch_comparator(self):
        layout = self.layout("x86", "ooo")
        self.assertNotIn("branch_alu", layout["components"])
        self.assertNotIn("flag_mux", layout["components"])
        self.assert_edges(layout, {
            ("decode.write_flags", "rob.dispatch_write_flags"),
            ("alu.overflow", "rob.complete_overflow"),
            ("rob.commit_write_flags", "committed_flags.commit_write_flags"),
            ("rob.commit_value", "committed_flags.commit_value"),
            ("rob.commit_overflow", "committed_flags.commit_overflow"),
            ("committed_flags.zero_out", "branch.alu_zero"),
            ("committed_flags.result_out", "branch.alu_result"),
            ("committed_flags.overflow_out", "branch.alu_overflow"),
        })

    def test_x86_superscalar_remains_without_flags(self):
        for lanes in range(1, 7):
            with self.subTest(lanes=lanes):
                layout = self.layout("x86", "superscalar", lanes)
                self.assertFalse(FLAG_COMPONENTS.intersection(layout["components"]))
                self.assertNotIn("alu_overflow", layout["components"]["branch"]["ports"])

    def test_ooo_never_feeds_speculative_alu_flags_to_the_branch(self):
        forbidden = {
            ("alu.zero", "branch.alu_zero"),
            ("alu.result", "branch.alu_result"),
            ("alu.overflow", "branch.alu_overflow"),
        }
        for isa in ISAS:
            with self.subTest(isa=isa):
                self.assertFalse(forbidden.intersection(self.edges(self.layout(isa, "ooo"))))

    def test_flag_layout_endpoints_exist_in_backend_topologies(self):
        models = ("single_cycle", "configurable", "multicycle", "pipeline", "superscalar", "ooo")
        for isa in ("arm", "x86"):
            for model in models:
                with self.subTest(isa=isa, model=model):
                    lanes = 3 if model == "superscalar" else None
                    layout = self.layout(isa, model, lanes)
                    cpu = build_cpu(f"{isa}/{model}", [0], num_lanes=lanes or 2)
                    topology = generate_topology(cpu)
                    ports = {node["id"]: set(node["ports"]) for node in topology["nodes"]}
                    for component in FLAG_COMPONENTS.intersection(layout["components"]):
                        self.assertIn(component, ports)
                    for wire in layout["wires"]:
                        endpoints = (wire["from"], wire["to"])
                        relevant = any(
                            endpoint.split(".")[0] in FLAG_COMPONENTS
                            or any(token in endpoint.split(".")[1]
                                   for token in ("overflow", "write_flags", "branch_compare", "sets_flags"))
                            for endpoint in endpoints
                        )
                        if not relevant:
                            continue
                        for endpoint in endpoints:
                            component, port = endpoint.split(".")
                            self.assertIn(component, ports, endpoint)
                            self.assertIn(port, ports[component], endpoint)

    def test_layout_summary_shows_overflow_and_branch_comparator_results(self):
        with open(os.path.join(ROOT, "ui", "static", "js", "layout_engine.js")) as handle:
            source = handle.read()
        self.assertIn("case 'branch_alu':", source)
        self.assertIn("const of = state.overflow ? ' OF=1' : '';", source)
        self.assertIn("const source = state.select ? 'CMP' : 'FLAGS';", source)


if __name__ == "__main__":
    unittest.main()
