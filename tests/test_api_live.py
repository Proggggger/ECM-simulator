"""
API tests for the live-session routes (/live/start, /live/tick, /live/event,
/live/stop).

A live session keeps the CPU on the server so a run can continue indefinitely;
each tick returns only the new per-cycle snapshots. These tests pin the
absolute cycle numbering, session lifecycle, input validation, device input
injection, and that two sessions advance independently.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from api.app import app

SPIN = """
ADDI x1, x0, 0
loop:
ADDI x1, x1, 1
BEQ x0, x0, loop
"""


class LiveSessionAPITest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        cls.client = app.test_client()

    def setUp(self):
        self._sessions = []

    def tearDown(self):
        for sid in self._sessions:
            self.client.post("/live/stop", json={"session": sid})
        self._sessions = []

    def _start(self, **extra):
        body = {
            "preset": "riscv/single_cycle",
            "input_mode": "asm",
            "asm_text": SPIN,
        }
        body.update(extra)
        resp = self.client.post("/live/start", json=body)
        self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
        data = resp.get_json()
        self._sessions.append(data["session"])
        return data

    def _tick(self, sid, cycles):
        resp = self.client.post("/live/tick",
                                json={"session": sid, "cycles": cycles})
        return resp

    def test_start_returns_reset_frame_and_meta(self):
        data = self._start()
        self.assertEqual(len(data["cycles"]), 1)
        self.assertEqual(data["cycles"][0]["_cycle"], 0)
        self.assertEqual(data["isa"], "riscv")
        self.assertEqual(data["model"], "single_cycle")
        self.assertTrue(data["reg_names"])
        self.assertIsInstance(data["session"], str)

    def test_ticks_keep_absolute_cycle_numbers(self):
        data = self._start()
        sid = data["session"]

        first = self._tick(sid, 10).get_json()
        self.assertEqual([s["_cycle"] for s in first["cycles"]],
                         list(range(1, 11)))
        self.assertEqual(first["cycle_start"], 1)
        self.assertEqual(first["cycle_end"], 10)

        second = self._tick(sid, 5).get_json()
        self.assertEqual([s["_cycle"] for s in second["cycles"]],
                         list(range(11, 16)))
        self.assertEqual(second["cycle_start"], 11)
        self.assertEqual(second["cycle_end"], 15)

    def test_program_keeps_executing_across_ticks(self):
        sid = self._start()["session"]
        state = self._tick(sid, 12).get_json()["cycles"][-1]
        x1 = state["regfile"]["registers"][1]
        self.assertGreater(x1, 0)

    def test_devices_stay_attached_to_the_session(self):
        data = self._start(devices={"enabled": True})
        self.assertTrue(data["devices_enabled"])
        self.assertIn("device_summary", data)
        sid = data["session"]
        states = self._tick(sid, 4).get_json()["cycles"]
        self.assertIn("devices", states[-1]["dmem"])
        # The first snapshot of every tick seeds the client's sliding window
        # with the full framebuffer/palette/pattern content.
        base = states[0]["dmem"]["devices"]["display"]["baseline"]
        self.assertEqual(len(base["framebuffers"]), 2)
        self.assertEqual(len(base["framebuffers"][0]), 128 * 96 // 4)
        self.assertEqual(len(base["palette"]), 256)
        self.assertEqual(len(base["patterns"]), 2048)

    def test_stop_ends_the_session(self):
        sid = self._start()["session"]
        stopped = self.client.post("/live/stop", json={"session": sid})
        self.assertTrue(stopped.get_json()["stopped"])
        self._sessions.remove(sid)
        again = self._tick(sid, 2)
        self.assertEqual(again.status_code, 400)
        self.assertIn("error", again.get_json())

    def test_sessions_advance_independently(self):
        a = self._start()["session"]
        b = self._start()["session"]
        self._tick(a, 7)
        state_b = self._tick(b, 3).get_json()["cycles"][-1]
        self.assertEqual(state_b["_cycle"], 3)

    def test_live_input_lands_on_the_next_cycle(self):
        sid = self._start(devices={"enabled": True})["session"]
        self._tick(sid, 5)

        queued = self.client.post("/live/event", json={
            "session": sid,
            "events": [{"keyboard": {"key": 0x41}},
                       {"buttons": {"mask": 0x05}}],
        })
        self.assertEqual(queued.status_code, 200, queued.get_data(as_text=True))
        body = queued.get_json()
        self.assertEqual(body["queued"], 2)
        self.assertEqual(body["at_cycle"], 5)     # no restart, just the head

        data = self._tick(sid, 3).get_json()
        self.assertEqual(data["cycle_start"], 6)  # numbering keeps going
        states = data["cycles"]
        dev = states[-1]["dmem"]["devices"]
        self.assertEqual(dev["keyboard"]["fifo"], [0x41])
        self.assertEqual(dev["keyboard"]["held"], [0x41])
        self.assertEqual(dev["buttons"]["state"], 0x05)
        # The event is stamped on the cycle where it fired, so scrubbing back
        # still shows it among the retained snapshots.
        fired = [s for s in states if s["dmem"]["devices"]["inputs"]]
        self.assertEqual(len(fired), 1)
        self.assertEqual(fired[0]["_cycle"], 6)
        self.assertEqual(fired[0]["dmem"]["devices"]["keyboard"]["level"], 1)

        released = self.client.post("/live/event", json={
            "session": sid,
            "events": [{"keyboard": {"key": 0x41, "down": False}}],
        })
        self.assertEqual(released.status_code, 200)
        dev = self._tick(sid, 1).get_json()["cycles"][-1]["dmem"]["devices"]
        self.assertEqual(dev["keyboard"]["held"], [])
        self.assertEqual(dev["keyboard"]["fifo"], [0x41])   # only ACK pops

    def test_live_event_validation(self):
        sid = self._start(devices={"enabled": True})["session"]
        no_devices = self._start()["session"]
        stopped = self._start(devices={"enabled": True})["session"]
        self.client.post("/live/stop", json={"session": stopped})
        self._sessions.remove(stopped)

        cases = [
            self.client.post("/live/event", json=["not", "an", "object"]),
            self.client.post("/live/event",
                             json={"session": 5, "events": [{"buttons": {"mask": 1}}]}),
            self.client.post("/live/event",
                             json={"session": "does-not-exist",
                                   "events": [{"buttons": {"mask": 1}}]}),
            self.client.post("/live/event",
                             json={"session": stopped,
                                   "events": [{"buttons": {"mask": 1}}]}),
            self.client.post("/live/event",
                             json={"session": no_devices,
                                   "events": [{"buttons": {"mask": 1}}]}),
            self.client.post("/live/event", json={"session": sid, "events": []}),
            self.client.post("/live/event", json={"session": sid,
                                                  "events": [{}]}),
            self.client.post("/live/event", json={"session": sid,
                                                  "events": [{"nope": 1}]}),
            self.client.post("/live/event", json={"session": sid,
                                                  "events": [{"keyboard": {}}]}),
            self.client.post("/live/event", json={"session": sid,
                                                  "events": [{"buttons": {"mask": "x"}}]}),
            self.client.post("/live/event", json={"session": sid,
                                                  "events": [{"seg7": {"digits": ["x"]}}]}),
            self.client.post("/live/event",
                             json={"session": sid,
                                   "events": [{"buttons": {"mask": 1}}] * 65}),
        ]
        for resp in cases:
            self.assertEqual(resp.status_code, 400, resp.get_data(as_text=True))
            self.assertIn("error", resp.get_json())

    def _tick_stream(self, sid, cycles):
        return self.client.post("/live/tick",
                                json={"session": sid, "cycles": cycles,
                                      "snapshot": "tick"})

    def test_stream_tick_returns_only_the_chunk_end(self):
        sid = self._start()["session"]
        data = self._tick_stream(sid, 20).get_json()
        self.assertEqual(len(data["cycles"]), 1)
        self.assertEqual(data["cycles"][0]["_cycle"], 20)
        self.assertEqual(data["cycle_start"], 20)
        self.assertEqual(data["cycle_end"], 20)

        second = self._tick_stream(sid, 15).get_json()
        self.assertEqual(len(second["cycles"]), 1)
        self.assertEqual(second["cycles"][0]["_cycle"], 35)

    def test_stream_matches_per_cycle_registers(self):
        full = self._start()["session"]
        stream = self._start()["session"]
        full_state = self._tick(full, 40).get_json()["cycles"][-1]
        self._tick_stream(stream, 20)
        stream_state = self._tick_stream(stream, 20).get_json()["cycles"][-1]
        self.assertEqual(stream_state["regfile"]["registers"],
                         full_state["regfile"]["registers"])

    def test_stream_folds_device_deltas_and_flushes_them(self):
        asm = """
LUI  t0, 0x00110
ADDI t1, x0, 0x11
SW   t1, 0(t0)
SW   t1, 4(t0)
LUI  t2, 0x00107
SW   t1, 256(t2)
LUI  t3, 0x00117
ADDI t4, x0, 0x41
SW   t4, 0(t3)
loop:
BEQ  x0, x0, loop
"""
        resp = self.client.post("/live/start", json={
            "preset": "riscv/single_cycle", "input_mode": "asm",
            "asm_text": asm, "devices": {"enabled": True}})
        sid = resp.get_json()["session"]
        self._sessions.append(sid)

        disp = self._tick_stream(sid, 20).get_json()["cycles"][-1]["dmem"]["devices"]["display"]
        self.assertEqual(sorted(w for w, v in disp["framebuffers"][0]["dirty"]), [0, 1])
        self.assertEqual(disp["palette_updates"], [[0, 0x11]])
        self.assertEqual(disp["text_updates"], [[0, 0x41]])

        # The next chunk writes nothing; its snapshot must start clean.
        disp = self._tick_stream(sid, 20).get_json()["cycles"][-1]["dmem"]["devices"]["display"]
        self.assertEqual(disp["framebuffers"][0]["dirty"], [])
        self.assertEqual(disp["palette_updates"], [])
        self.assertEqual(disp["text_updates"], [])

    def test_stream_reports_inputs_applied_during_the_chunk(self):
        sid = self._start(devices={"enabled": True})["session"]
        self._tick(sid, 5)
        self.client.post("/live/event", json={
            "session": sid, "events": [{"keyboard": {"key": 0x41}}]})
        state = self._tick_stream(sid, 4).get_json()["cycles"][-1]
        dev = state["dmem"]["devices"]
        self.assertEqual(dev["keyboard"]["fifo"], [0x41])
        self.assertTrue(dev["inputs"])

    def test_tick_rejects_unknown_snapshot_mode(self):
        sid = self._start()["session"]
        for bad in ("nope", 5, None):
            resp = self.client.post("/live/tick",
                                    json={"session": sid, "cycles": 2,
                                          "snapshot": bad})
            self.assertEqual(resp.status_code, 400, resp.get_data(as_text=True))
            self.assertIn("error", resp.get_json())

    def test_tick_clamps_the_chunk_size(self):
        sid = self._start()["session"]
        data = self._tick(sid, 10 ** 9).get_json()
        self.assertEqual(len(data["cycles"]), 2000)
        self.assertEqual(data["cycle_end"], 2000)

    def test_tick_without_a_session_is_400(self):
        resp = self._tick("does-not-exist", 5)
        self.assertEqual(resp.status_code, 400)
        self.assertIn("error", resp.get_json())

    def test_bad_requests_are_400_json(self):
        cases = [
            self.client.post("/live/start", json=["not", "an", "object"]),
            self.client.post("/live/start", json={"preset": "nope/nope"}),
            self.client.post("/live/tick", json={"session": 5, "cycles": 5}),
        ]
        sid = self._start()["session"]
        cases.append(self._tick(sid, "many"))
        for resp in cases:
            self.assertEqual(resp.status_code, 400, resp.get_data(as_text=True))
            self.assertIn("error", resp.get_json())


if __name__ == "__main__":
    unittest.main()
