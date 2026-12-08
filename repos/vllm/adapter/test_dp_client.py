"""CPU tests of the data parallel fan-out client (dp_client.py): no engine, no GPU. The hosts
and the engine's pause endpoint are fakes that record what they were sent."""
import os
import tempfile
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
        self.fail = {}                                       # (rank, op) -> reply

        def send(root, cmd, timeout=300.0, **_kw):
            rank = 1 if root.endswith("dp1") else 0
            self.sent.append((rank, cmd["op"], cmd))
            if (rank, cmd["op"]) in self.fail:
                return self.fail[(rank, cmd["op"])]
            if cmd["op"] == "txn":
                return {"ok": True, "outcome": "committed", "txn": cmd["plan"]["id"]}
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

    def test_a_rebuild_commits_with_an_empty_capture_then_captures_on_every_rank(self):
        """Input: a plan with `rebuild: ["R1"]` and sizes [8, 4]. Expected: step 1 sends the
        plan with `sizes: []` (no forward pass runs while a rank may still fail), step 2 sends
        `recapture_extend` with the asked sizes to every rank. Pain point: under MoE DP a rank
        that captured while its peer had failed blocked forever in a cross-rank collective."""
        plan = {"id": "t", "modules": {}, "rebuild": ["R1"], "recapture": {"sizes": [8, 4]}}
        r = dp_client.run(self.root, 1, {"op": "txn", "plan": plan})
        self.assertTrue(r["ok"])
        txns = [cmd for _, op, cmd in self.sent if op == "txn"]
        self.assertEqual([c["plan"]["recapture"]["sizes"] for c in txns], [[], []])
        ext = [cmd for _, op, cmd in self.sent if op == "recapture_extend"]
        self.assertEqual([(c["txn"], c["sizes"], c["dp_fanout"]) for c in ext], [("t", [8, 4], True)] * 2)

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
