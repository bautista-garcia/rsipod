"""CPU tests of the data parallel fan-out client (dp_client.py): no engine, no GPU. The hosts
and the engine's pause endpoint are fakes that record what they were sent."""
import os
import tempfile
import time
import unittest
from unittest import mock

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from adapter import dp_client  # noqa: E402


class FanOutTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name
        os.makedirs(os.path.join(self.root, "dp1"))
        os.makedirs(os.path.join(self.root, "reply"))       # not a rank folder
        self.sent, self.http = [], []
        self.fail = {}                                       # (rank, op) -> reply at the commit
        self.prepare_fail = {}                               # (rank, op) -> reply before the gate
        self.left, self.gate_opened_after = None, []         # sizes without graphs after a commit
        self.capture_s = 0.5                                 # a rank's capture seconds per size

        def send(root, cmd, timeout=300.0, **_kw):
            rank = 1 if root.endswith("dp1") else 0
            self.sent.append((rank, cmd["op"], cmd))
            if (rank, cmd["op"]) in self.prepare_fail:
                return self.prepare_fail[(rank, cmd["op"])]
            if cmd["op"] == "txn":                           # like the host: wait at the gate
                txn, gate = cmd["plan"]["id"], os.path.join(root, "gate")
                os.makedirs(gate, exist_ok=True)
                open(os.path.join(gate, f"{txn}.prepared"), "w").close()
                deadline = time.monotonic() + 5
                while not os.path.exists(os.path.join(gate, f"{txn}.go")):
                    if os.path.exists(os.path.join(gate, f"{txn}.abort")) or time.monotonic() > deadline:
                        return {"ok": False, "outcome": "aborted", "txn": txn}
                    time.sleep(0.001)
                self.gate_opened_after.append(list(self.http))
            if (rank, cmd["op"]) in self.fail:
                return self.fail[(rank, cmd["op"])]
            if cmd["op"] == "txn":
                left = self.left if cmd["plan"].get("rebuild") else None
                receipt = {"rebuild": {"ranks": {"0": {"ok": True, "eager": {"FULL": left}}}}} if left else {}
                return {"ok": True, "outcome": "committed", "txn": cmd["plan"]["id"], "receipt": receipt}
            if cmd["op"] == "recapture_extend":
                return {"ok": True, "seconds": self.capture_s * len(cmd["sizes"] or [0])}
            return {"ok": True}

        for target, fake in ((dp_client.client, "send"),):
            patcher = mock.patch.object(target, fake, send)
            patcher.start(); self.addCleanup(patcher.stop)
        patcher = mock.patch.object(dp_client, "_http", lambda port, path, **kw: self.http.append(path) or {})
        patcher.start(); self.addCleanup(patcher.stop)

    def ops(self):
        return sorted((rank, op) for rank, op, _ in self.sent)

    def test_roots_are_the_rank_folders_in_rank_order(self):
        """Input: <root> with dp1/ and reply/. Expected: rank 0 is <root>, rank 1 is
        <root>/dp1; reply/ is not a rank."""
        self.assertEqual(dp_client.roots(self.root), [self.root, os.path.join(self.root, "dp1")])

    def test_a_transaction_commits_on_every_rank_inside_one_pause(self):
        """Input: a plain plan, both ranks commit. Expected: pause, one `txn` per rank marked
        dp_fanout with the same id, resume; outcome committed."""
        r = dp_client.run(self.root, 1, {"op": "txn", "plan": {"modules": {}}})
        self.assertEqual((r["ok"], r["outcome"], r["dp"]), (True, "committed", 2))
        self.assertEqual(self.ops(), [(0, "txn"), (1, "txn")])
        self.assertTrue(all(cmd["dp_fanout"] for _, _, cmd in self.sent))
        self.assertEqual(len({cmd["plan"]["id"] for _, _, cmd in self.sent}), 1)
        self.assertEqual([p.split("?")[0] for p in self.http], ["/pause", "/resume"])

    def test_a_rank_that_fails_undoes_the_rank_that_committed(self):
        """Input: rank 1 rolls its commit back. Expected: rank 0 (committed) is undone inside
        the pause, the engine resumes, outcome rolled_back."""
        self.fail[(1, "txn")] = {"ok": False, "outcome": "rolled_back"}
        r = dp_client.run(self.root, 1, {"op": "txn", "plan": {"id": "t", "modules": {}}})
        self.assertEqual((r["ok"], r["outcome"]), (False, "rolled_back"))
        self.assertEqual(self.ops(), [(0, "txn"), (0, "undo"), (1, "txn")])
        self.assertEqual(self.http[-1], "/resume")

    def test_the_pause_starts_only_when_every_rank_is_prepared(self):
        """Input: a plain plan. Expected: each rank's commit starts after `/pause` and before
        `/resume` (its gate opens inside the pause). Pain point: the prepare work (parse,
        compile) ran inside the pause and made a 0.1 s edit a multi-second stall."""
        dp_client.run(self.root, 1, {"op": "txn", "plan": {"id": "t", "modules": {}}})
        self.assertEqual([[p.split("?")[0] for p in h] for h in self.gate_opened_after], [["/pause"]] * 2)

    def test_a_rank_that_fails_its_prepare_never_pauses_the_engine(self):
        """Input: rank 1 answers not-ok before its gate. Expected: rank 0 is told to abort at
        its gate, no pause, no undo, outcome aborted."""
        self.prepare_fail[(1, "txn")] = {"ok": False, "outcome": "aborted"}
        r = dp_client.run(self.root, 1, {"op": "txn", "plan": {"id": "t", "modules": {}}})
        self.assertEqual((r["ok"], r["outcome"], self.http, r["pause_s"]), (False, "aborted", [], 0.0))
        self.assertEqual(self.ops(), [(0, "txn"), (1, "txn")])

    def test_an_engine_that_does_not_pause_commits_nothing(self):
        """Input: `/pause` raises (the engine's output thread died, so the pause never
        completes). Expected: every rank is aborted at its gate, a resume is still sent, no
        commit and no undo, outcome aborted. Pain point: the client waited 300 s in `/pause`
        with every rank held at its gate."""
        def http(port, path, **kw):
            self.http.append(path)
            if path.startswith("/pause"):
                raise TimeoutError("timed out")
            return {}
        with mock.patch.object(dp_client, "_http", http):
            r = dp_client.run(self.root, 1, {"op": "txn", "plan": {"id": "t", "modules": {}}})
        self.assertEqual((r["ok"], r["outcome"], self.gate_opened_after), (False, "aborted", []))
        self.assertEqual([p.split("?")[0] for p in self.http], ["/pause", "/resume"])
        self.assertEqual(self.ops(), [(0, "txn"), (1, "txn")])

    def test_graphs_are_captured_in_growing_slices_after_the_commit_pause(self):
        """Input: a rebuild plan with no sizes; the commit leaves 7 sizes eager; the fake
        captures take no time (always under the slice target). Expected: the commit pause holds
        no capture; then slices of 1, 2 and 4 sizes, largest first, each in its own pause.
        Pain points: one pause held every capture (tens of seconds on a large model), and one
        pause per size paid the fixed cost of a capture call 64 times."""
        self.left, self.capture_s = [64, 32, 16, 8, 4, 2, 1], 0.0
        plan = {"id": "t", "modules": {}, "rebuild": ["R1"], "recapture": {}}
        r = dp_client.run(self.root, 1, {"op": "txn", "plan": plan}, capture_gap_s=0)
        self.assertTrue(r["ok"])
        ext = [cmd["sizes"] for rank, op, cmd in self.sent if op == "recapture_extend" and rank == 0]
        self.assertEqual(ext, [[64], [32, 16], [8, 4, 2, 1]])
        self.assertEqual([p.split("?")[0] for p in self.http], ["/pause", "/resume"] * 4)

    def test_a_slice_stops_growing_when_the_capture_call_reaches_the_target(self):
        """Input: 15 sizes at 0.5 s of capture per size and a 2 s target. Expected: slices of
        1, 2, 4 (2 s: stop growing), 4, 4 sizes. The growth reads the ranks' capture seconds,
        not the pause round trip (which also holds the wait for the step in flight)."""
        self.left = list(range(15, 0, -1))
        plan = {"id": "t", "modules": {}, "rebuild": ["R1"], "recapture": {}}
        dp_client.run(self.root, 1, {"op": "txn", "plan": plan}, capture_gap_s=0)
        ext = [len(cmd["sizes"]) for rank, op, cmd in self.sent if op == "recapture_extend" and rank == 0]
        self.assertEqual(ext, [1, 2, 4, 4, 4])

    def test_no_slice_target_captures_everything_in_one_pause(self):
        """Input: the same plan with `capture_slice_s=None`. Expected: one capture call with
        every size, in one pause after the commit pause."""
        self.left = [64, 32, 16, 8]
        plan = {"id": "t", "modules": {}, "rebuild": ["R1"], "recapture": {}}
        r = dp_client.run(self.root, 1, {"op": "txn", "plan": plan}, capture_slice_s=None)
        ext = [cmd["sizes"] for rank, op, cmd in self.sent if op == "recapture_extend" and rank == 0]
        self.assertEqual((r["ok"], ext, len(r["pauses"])), (True, [[64, 32, 16, 8]], 2))

    def test_a_rebuild_commits_with_an_empty_capture_then_captures_on_every_rank(self):
        """Input: a plan with `rebuild: ["R1"]` and sizes [8, 4]. Expected: step 1 sends the
        plan with `sizes: []` (no forward pass runs while a rank may still fail), step 2 sends
        `recapture_extend` with the asked sizes to every rank, largest first. Pain point: under MoE DP a rank
        that captured while its peer had failed blocked forever in a cross-rank collective."""
        plan = {"id": "t", "modules": {}, "rebuild": ["R1"], "recapture": {"sizes": [8, 4]}}
        r = dp_client.run(self.root, 1, {"op": "txn", "plan": plan})
        self.assertTrue(r["ok"])
        txns = [cmd for _, op, cmd in self.sent if op == "txn"]
        self.assertEqual([c["plan"]["recapture"]["sizes"] for c in txns], [[], []])
        ext = [cmd for rank, op, cmd in self.sent if op == "recapture_extend" and rank == 0]
        self.assertEqual([(c["txn"], c["sizes"], c["dp_fanout"]) for c in ext], [("t", [8], True), ("t", [4], True)])
        self.assertEqual(len(ext) * 2, len([1 for _, op, _ in self.sent if op == "recapture_extend"]))

    def test_a_rank_that_fails_step_one_stops_before_any_capture(self):
        """Input: a rebuild plan; rank 1 aborts in step 1. Expected: no `recapture_extend` is
        sent to any rank and rank 0 is undone."""
        self.fail[(1, "txn")] = {"ok": False, "outcome": "aborted"}
        plan = {"id": "t", "modules": {}, "rebuild": ["R1"]}
        r = dp_client.run(self.root, 1, {"op": "txn", "plan": plan})
        self.assertFalse(r["ok"])
        self.assertEqual(self.ops(), [(0, "txn"), (0, "undo"), (1, "txn")])

    def test_a_capture_that_fails_on_one_rank_undoes_every_rank(self):
        """Input: a rebuild plan; rank 1's capture fails in step 2. Expected: `undo` on both
        ranks (both had committed), outcome rolled_back."""
        self.fail[(1, "recapture_extend")] = {"ok": False, "error": "capture failed"}
        plan = {"id": "t", "modules": {}, "rebuild": ["R1"]}
        r = dp_client.run(self.root, 1, {"op": "txn", "plan": plan})
        self.assertEqual((r["ok"], r["outcome"]), (False, "rolled_back"))
        self.assertEqual([x for x in self.ops() if x[1] == "undo"], [(0, "undo"), (1, "undo")])

    def test_a_read_only_op_does_not_pause_the_engine(self):
        """Input: `ping`. Expected: sent to every rank, no pause."""
        r = dp_client.run(self.root, 1, {"op": "ping"})
        self.assertEqual((r["ok"], self.ops(), self.http), (True, [(0, "ping"), (1, "ping")], []))


if __name__ == "__main__":
    unittest.main()
