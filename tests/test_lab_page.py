"""Route/asset tests for the Program Lab page (/lab)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from api.app import app

ROOT = os.path.join(os.path.dirname(__file__), "..")


class TestLabPage(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_lab_route_serves_page(self):
        res = self.client.get("/lab")
        self.assertEqual(res.status_code, 200)
        body = res.get_data(as_text=True)
        self.assertIn("Program Lab", body)
        self.assertIn("/static/js/program_lab.js", body)
        self.assertIn("/static/css/program_lab.css", body)

    def test_lab_assets_exist_and_are_served(self):
        for path in ("/static/js/program_lab.js", "/static/css/program_lab.css"):
            res = self.client.get(path)
            self.assertEqual(res.status_code, 200, path)

    def test_simulator_page_links_to_lab(self):
        """The two pages cross-link.

        The hrefs are emitted via url_for so the UI stays correct when mounted
        under a URL prefix, so assert against the RESOLVED urls rather than
        hardcoded paths (both routes carry an alias: / + /rtl_cpu, /lab +
        /program_lab, and url_for picks one of each).
        """
        with app.test_request_context():
            from flask import url_for
            lab_url = url_for("program_lab")
            index_url = url_for("index")

        body = self.client.get("/").get_data(as_text=True)
        self.assertIn(f'href="{lab_url}"', body)
        # The lab links back to the simulator.
        lab = self.client.get("/lab").get_data(as_text=True)
        self.assertIn(f'href="{index_url}"', lab)

    def test_simulator_lab_link_saves_navigation_state(self):
        body = self.client.get("/").get_data(as_text=True)
        self.assertIn('id="btn-lab"', body)
        with open(os.path.join(ROOT, "ui", "static", "js", "cpu_simulator.js")) as f:
            js = f.read()
        for token in ("cpu_sim_nav_state_v1", "sessionStorage.setItem",
                      "pagehide", "runFiniteSimulation"):
            self.assertIn(token, js)

    def test_explicit_lab_handoff_overrides_saved_simulator_state(self):
        body = self.client.get("/").get_data(as_text=True)
        self.assertIn("window.__labHandoffActive = true", body)
        with open(os.path.join(ROOT, "ui", "static", "js", "cpu_simulator.js")) as f:
            js = f.read()
        self.assertIn("sessionStorage.removeItem(NAV_STATE_KEY)", js)

    def test_simulator_flag_panel_exposes_signed_overflow(self):
        body = self.client.get("/").get_data(as_text=True)
        for element_id in ("flags-section", "flags-title", "flags-panel"):
            self.assertIn(f'id="{element_id}"', body)
        with open(os.path.join(ROOT, "ui", "static", "js", "cpu_simulator.js")) as f:
            js = f.read()
        for token in ("state.committed_flags || state.flags_reg",
                      "const overflow = Number(flags.overflow)",
                      "name: 'OF', on: overflow", "name: 'V', on: overflow",
                      "name: 'CF', on: null", "name: 'C', on: null"):
            self.assertIn(token, js)

    def test_compiler_mode_round_trip_preserves_both_editor_buffers(self):
        """Source (C) must not reuse the asm/hex textarea contents.

        The same textarea backs all three Program modes, so compiler_tab.js
        needs an explicit asm/hex buffer; otherwise entering C shows assembly
        and leaving C blanks the asm/hex tabs before the first compile.
        """
        with open(os.path.join(ROOT, "ui", "static", "js", "compiler_tab.js")) as f:
            js = f.read()
        for token in ("let lastAssemblyBuffer = null",
                      "if (p.value.trim()) lastAssemblyBuffer = p.value",
                      "p.value = DEMO_C",
                      "p.value = lastAssemblyBuffer != null",
                      "assemblyBuffer: lastAssemblyBuffer",
                      "state.assemblyBuffer"):
            self.assertIn(token, js)

    def test_page_cross_links_resolve(self):
        """Whatever url_for picked, the emitted links must actually serve."""
        with app.test_request_context():
            from flask import url_for
            urls = [url_for("index"), url_for("program_lab")]
        for url in urls:
            self.assertEqual(self.client.get(url).status_code, 200, url)

    def test_help_menu_offers_instruction_program_and_tour(self):
        """The ? control is a submenu: Instruction Help, Program Help, Tour."""
        body = self.client.get("/").get_data(as_text=True)
        for element_id in ("help-menu", "btn-help", "help-menu-list",
                           "help-instructions", "help-program", "help-tour",
                           "program-help-window", "program-help-title",
                           "program-help-body", "program-help-lang",
                           "btn-close-program-help"):
            self.assertIn(f'id="{element_id}"', body)
        # Tour is advertised but deliberately unimplemented.
        import re
        tour_tag = re.search(r'<button id="help-tour"[^>]*>', body).group(0)
        self.assertIn("disabled", tour_tag)
        self.assertIn("Coming soon", body)
        # The window body is rendered from the translatable payload, and every
        # menu label carries the key that localizes it.
        for key in ("instruction_help", "program_help", "tour"):
            self.assertIn(f'data-help-label="{key}"', body)
        with open(os.path.join(ROOT, "ui", "static", "js", "cpu_simulator.js")) as f:
            js = f.read()
        for token in ("function setHelpMenu(open)", "function setProgramHelpOpen(open)",
                      "function positionHelpMenu()",
                      "function loadProgramHelp(", "function renderProgramHelp(",
                      "data-help-drag", "programHelpDrag",
                      "[data-help-label]", "HELP_ALLOWED_TAG",
                      "toggleCheatsheet(true)"):
            self.assertIn(token, js)
        # The submenu is a body-level fixed popover; nested in the header it was
        # painted underneath the page (backdrop-filter stacking context).
        with open(os.path.join(ROOT, "ui", "static", "css", "cpu_simulator.css")) as f:
            css = f.read()
        self.assertIn("z-index: 2000", css)
        self.assertIn("position: fixed", css)
        header = body[body.index('<header class="cpu-sim__header">'):body.index('</header>')]
        self.assertNotIn('id="help-menu-list"', header)

    def test_program_help_api_serves_english_and_ukrainian(self):
        en = self.client.get("/program-help")
        self.assertEqual(en.status_code, 200)
        data = en.get_json()
        self.assertEqual(data["language"], "en")
        self.assertEqual(data["languages"][0]["code"], "en")
        self.assertIn("uk", [l["code"] for l in data["languages"]])
        self.assertTrue(data["sections"])
        self.assertTrue(data["ui"]["title"].strip())

        uk = self.client.get("/program-help?lang=uk").get_json()
        self.assertEqual(uk["language"], "uk")
        import re
        cyrillic = re.compile(r"[\u0400-\u04FF]")
        self.assertTrue(cyrillic.search(uk["ui"]["title"]))
        for key in ("instruction_help", "program_help"):
            self.assertTrue(cyrillic.search(uk["menu"][key]), key)
        for section in uk["sections"]:
            self.assertTrue(cyrillic.search(section["title"]), section["id"])
            for item in section["items"]:
                self.assertTrue(cyrillic.search(item["text"]), section["id"])

    def test_program_help_rejects_unknown_language(self):
        res = self.client.get("/program-help?lang=zz")
        self.assertEqual(res.status_code, 400)
        self.assertIn("error", res.get_json())

    def test_component_detail_panel_has_translated_help(self):
        """Clicking a datapath block opens the detail panel, which shows live
        state and then a translated description (with a language selector)."""
        body = self.client.get("/").get_data(as_text=True)
        for element_id in ("comp-detail-panel", "detail-help-lang",
                           "detail-help-lang-label"):
            self.assertIn(f'id="{element_id}"', body)
        with open(os.path.join(ROOT, "ui", "static", "js", "cpu_simulator.js")) as f:
            js = f.read()
        for token in ("function renderComponentHelp", "function portsForComponent",
                      "function componentFamily", "async function loadComponentHelp",
                      "function populateComponentHelpLanguages", "componentHelpData"):
            self.assertIn(token, js)
        with open(os.path.join(ROOT, "ui", "static", "css", "cpu_simulator.css")) as f:
            css = f.read()
        for token in (".detail-help__chips", ".detail-help__how-title",
                      ".detail-help__port-label"):
            self.assertIn(token, css)

    def test_component_help_api_serves_english_and_ukrainian(self):
        en = self.client.get("/component-help")
        self.assertEqual(en.status_code, 200)
        data = en.get_json()
        self.assertEqual(data["language"], "en")
        self.assertEqual(data["languages"][0]["code"], "en")
        self.assertTrue(data["components"])
        self.assertTrue(data["ui"]["title"].strip())
        alu = data["components"]["alu"]
        self.assertEqual(set(alu), {"name", "summary", "how"})
        self.assertTrue(all(v.strip() for v in alu.values()))

        uk = self.client.get("/component-help?lang=uk").get_json()
        self.assertEqual(uk["language"], "uk")
        import re
        cyrillic = re.compile(r"[\u0400-\u04FF]")
        for key, value in uk["ui"].items():
            self.assertTrue(cyrillic.search(value), key)
        for comp_id, entry in uk["components"].items():
            for field, value in entry.items():
                self.assertTrue(cyrillic.search(value), f"{comp_id}.{field}")

    def test_component_help_rejects_unknown_language(self):
        res = self.client.get("/component-help?lang=zz")
        self.assertEqual(res.status_code, 400)
        self.assertIn("error", res.get_json())

    def test_clear_editor_button_discards_all_buffers(self):
        """Clear empties the editor AND the C/asm buffers, so a mode
        round-trip cannot resurrect the deleted program."""
        body = self.client.get("/").get_data(as_text=True)
        self.assertIn('id="btn-clear-code"', body)
        with open(os.path.join(ROOT, "ui", "static", "js", "cpu_simulator.js")) as f:
            js = f.read()
        for token in ("btn-clear-code", "hideProgramListing()",
                      "CompilerTab.clearBuffers"):
            self.assertIn(token, js)
        with open(os.path.join(ROOT, "ui", "static", "js", "compiler_tab.js")) as f:
            cjs = f.read()
        for token in ("function clearBuffers()", "lastCSource = null",
                      "lastCompiledAsm = null", "lastAssemblyBuffer = null",
                      "loadSource, clearBuffers, sourceIdentity"):
            self.assertIn(token, cjs)

    def test_lab_page_ids_match_js_contract(self):
        """Every getElementById in program_lab.js must exist in the template
        (the JS is not null-guarded — it owns this page)."""
        import re
        with open(os.path.join(ROOT, "ui", "static", "js", "program_lab.js")) as f:
            js = f.read()
        with open(os.path.join(ROOT, "ui", "templates", "program_lab.html")) as f:
            html = f.read()
        ids = set(re.findall(r"\$\('([\w-]+)'\)", js))
        self.assertTrue(ids, "expected $('id') lookups in program_lab.js")
        missing = [i for i in sorted(ids) if f'id="{i}"' not in html]
        self.assertEqual(missing, [], f"HTML is missing ids used by the JS: {missing}")


if __name__ == "__main__":
    unittest.main()
