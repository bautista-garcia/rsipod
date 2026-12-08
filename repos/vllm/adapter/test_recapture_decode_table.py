"""CPU test of R1's key set on vLLM 0.34's graph manager, which dispatches uniform decode
batches through `_decode_descs` (a table indexed by request count) next to `_candidates`."""
import collections
import os
import unittest

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from adapter import recapture as R  # noqa: E402

Desc = collections.namedtuple("Desc", "cg_mode num_tokens num_reqs")


def table(descs):
    out = []
    for d in sorted(descs, key=lambda x: x.num_tokens):
        out.extend([d] * (d.num_reqs + 1 - len(out)))
    return out


class DecodeTableTest(unittest.TestCase):
    def test_a_decode_graph_that_is_not_recaptured_leaves_the_dispatch_table(self):
        """Input: FULL decode graphs for 2, 4 and 8 requests in `_decode_descs`, one PIECEWISE
        graph in `_candidates`; R1 empties the FULL keys, then captures 8 and then 2 again.
        Expected: with no FULL key the table is empty (decode steps cannot replay a graph of
        the old code); with 8 only, every request count up to 8 maps to the 8 graph; with 2
        back, counts 0..2 map to 2 and 3..8 to 8; the PIECEWISE candidates never change.
        Fails before the fix: `_decode_descs` was not filtered, so a decode step replayed a
        stale FULL graph (StaleGraphReplayError killed the engine on vLLM 0.34)."""
        d2, d4, d8, pw = Desc("FULL", 2, 2), Desc("FULL", 4, 4), Desc("FULL", 8, 8), Desc("PIECEWISE", 16, None)
        mgr = type("Mgr", (), {})()
        mgr._candidates = {(16, 0): [pw]}
        mgr._decode_descs = {(1, 0, 1): table([d2, d4, d8])}
        mgr._rsipod_orig_candidates = {k: list(v) for k, v in mgr._candidates.items()}
        mgr._rsipod_orig_decode = {k: list(v) for k, v in mgr._decode_descs.items()}
        mgr._rsipod_r1_keys = {"FULL": R._V2KeySet(mgr, "FULL", {d2, d4, d8}),
                               "PIECEWISE": R._V2KeySet(mgr, "PIECEWISE", {pw})}
        full = mgr._rsipod_r1_keys["FULL"]
        full.clear()
        self.assertEqual(mgr._decode_descs[(1, 0, 1)], [])
        full.add(d8)
        self.assertEqual(mgr._decode_descs[(1, 0, 1)], [d8] * 9)
        full.add(d2)
        self.assertEqual(mgr._decode_descs[(1, 0, 1)], [d2] * 3 + [d8] * 6)
        self.assertEqual(mgr._candidates[(16, 0)], [pw])


if __name__ == "__main__":
    unittest.main()
