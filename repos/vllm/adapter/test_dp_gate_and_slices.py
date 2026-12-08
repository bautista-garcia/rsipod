"""CPU golden tests of what the DP client (dp_client.py) needs from one rank's host: the gate
between prepare and commit, and capture slices. The toy engine and the stand-in runner are
those of test_host.py and test_recapture.py; Host, Side, recapture.py and the kernel are the
real code. Run as test_host.py says."""
import gc
import os
import threading
import time
import unittest

from . import host as H
from . import recapture as RC
from .test_host import plan
from .test_recapture import host


def wait_for(path, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not os.path.exists(path):
        if time.monotonic() > deadline:
            raise AssertionError(f"{path} never appeared")
        time.sleep(0.001)


class GateTest(unittest.TestCase):
    def gated(self, h, txn):
        reply = {}
        cmd = {"op": "txn", "plan": plan(txn), "dp_gate": True, "dp_gate_timeout_s": 5}
        thread = threading.Thread(target=lambda: reply.update(h.handle(cmd)))
        h.loop_thread = thread          # this thread stands in for the engine's busy loop
        thread.start()
        wait_for(H.gate_path(h.root, txn, "prepared"))
        return thread, reply

    def test_a_gated_transaction_commits_only_when_the_gate_opens(self):
        """Input: 2 ranks, `txn` with `dp_gate`. Expected: the host writes
        `gate/<txn>.prepared` and has not committed (a step still runs "base"); after
        `gate/<txn>.go` it commits ("v1") and removes the gate files. Pain point: the DP
        client paused the engine before the prepare, so parse and compile time was pause
        time."""
        h, rs, _ = host(self, "gate")
        thread, reply = self.gated(h, "g1")
        self.assertEqual(rs[0].step(8), ("base", "FULL"))
        self.assertTrue(thread.is_alive())
        open(H.gate_path(h.root, "g1", "go"), "w").close()
        thread.join(10)
        self.assertEqual(reply["outcome"], "committed", reply)
        self.assertEqual(os.listdir(os.path.join(h.root, "gate")), [])

    def test_abort_at_the_gate_changes_nothing(self):
        """Input: the same, then `gate/<txn>.abort` (a peer rank failed its prepare).
        Expected: outcome aborted, the host is at base and takes the next transaction (the
        gate is not left armed for it)."""
        h, rs, _ = host(self, "gateabort")
        thread, reply = self.gated(h, "g2")
        open(H.gate_path(h.root, "g2", "abort"), "w").close()
        thread.join(10)
        h.loop_thread = threading.current_thread()
        self.assertEqual((reply["ok"], reply["outcome"]), (False, "aborted"))
        self.assertTrue(h.handle({"op": "at_base"})["ok"])
        self.assertEqual(h.handle({"op": "txn", "plan": plan("g3")})["outcome"], "committed")

    def test_a_gate_nobody_opens_times_out_as_an_abort(self):
        """Input: `dp_gate` with a 0.2 s timeout and no client. Expected: aborted after the
        timeout, at base. Pain point: a client that died would leave the host's control
        channel blocked for ever."""
        h, _, _ = host(self, "gatetimeout")
        r = h.handle({"op": "txn", "plan": plan("g4"), "dp_gate": True, "dp_gate_timeout_s": 0.2})
        self.assertEqual((r["ok"], r["outcome"]), (False, "aborted"))
        self.assertTrue(h.handle({"op": "at_base"})["ok"])


class SliceTest(unittest.TestCase):
    def test_an_empty_capture_opens_no_capture_session(self):
        """Input: a rebuild with `sizes: []` (the DP client's commit step), then
        `recapture_extend` of size 8 with `light_gc`. Expected: the commit opens no capture
        session on any rank and every size runs eager on "v1"; the extend opens one, reports
        `light_gc: True`, and size 8 replays a "v1" graph. Pain point: the empty capture paid
        a full session (vLLM's gc freeze: two full collections) inside the commit pause."""
        h, rs, _ = host(self, "slices")
        opened = []
        for r in rs:
            session = r.engine.session
            r.engine.session = lambda session=session: opened.append(1) or session()
        r = h.handle({"op": "txn", "plan": plan("s1", rebuild=["recapture"], recapture={"sizes": []})})
        self.assertEqual((r["outcome"], opened), ("committed", []))
        self.assertEqual([x.step(8) for x in rs], [("v1", "NONE")] * 2)
        e = h.handle({"op": "recapture_extend", "txn": "s1", "sizes": [8], "light_gc": True})
        self.assertTrue(e["ok"], e)
        self.assertEqual(([x["session"]["light_gc"] for x in e["ranks"]], len(opened)), ([True, True], 2))
        self.assertEqual([x.step(8) for x in rs], [("v1", "FULL")] * 2)

    def test_a_light_slice_turns_the_collector_off_and_back_on(self):
        """Input: `_freeze(vllm_freeze)` with and without the light flag. Expected: light: the
        collector is off inside and on after, and vLLM's freeze is not called; not light:
        vLLM's freeze is what runs."""
        calls = []
        token = RC._LIGHT_GC.set(True)
        try:
            with RC._freeze(lambda: calls.append("vllm")):
                inside = gc.isenabled()
        finally:
            RC._LIGHT_GC.reset(token)
        self.assertEqual((inside, gc.isenabled(), calls), (False, True, []))
        self.assertIsNone(RC._freeze(lambda: calls.append("vllm")))
        self.assertEqual(calls, ["vllm"])


if __name__ == "__main__":
    unittest.main()
