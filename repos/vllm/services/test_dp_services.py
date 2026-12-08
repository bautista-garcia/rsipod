"""CPU tests of the data parallel paths of the services: live flag fan-out
(live_reconfig.request), control folders per DP rank (core_hook) and the weight daemon's
socket list (weights.py)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core_hook  # noqa: E402
import live_reconfig as LR  # noqa: E402
import weights  # noqa: E402
from weights import socket_paths  # noqa: E402


def _ranks(tmp_path, n, dp_size):
    for k in range(n):
        d = core_hook.dp_root(str(tmp_path), k)
        os.makedirs(d, exist_ok=True)
        LR._write_json(os.path.join(d, "ready.json"), {"dp_size": dp_size, "dp_index": k})
    return str(tmp_path)


def test_dp_roots_lists_rank_folders_and_filters_by_marker(tmp_path):
    """Input: root with dp1/ (ready), dp2/ (no ready.json) and reply/. Expected: every dp<k>
    folder in rank order; with the marker only the ranks that wrote it."""
    root = _ranks(tmp_path, 2, 3)
    os.makedirs(os.path.join(root, "dp2")); os.makedirs(os.path.join(root, "reply"))
    assert core_hook.dp_roots(root) == [root, os.path.join(root, "dp1"), os.path.join(root, "dp2")]
    assert core_hook.dp_roots(root, marker="ready.json") == [root, os.path.join(root, "dp1")]


def test_a_set_goes_to_every_rank_and_is_ok_only_when_all_are(tmp_path, monkeypatch):
    """Input: 2 ready ranks; `set`. Expected: one request per rank folder, the reply carries
    every rank's reply and is ok."""
    root, seen = _ranks(tmp_path, 2, 2), []
    monkeypatch.setattr(LR, "_request_one", lambda r, op, t, p: seen.append((r, op, p)) or {"ok": True, "before": {}})
    out = LR.request(root, "set", values={"max_num_seqs": 8})
    assert out["ok"] and out["dp"] == 2 and len(out["ranks"]) == 2
    assert [r for r, _, _ in seen] == [root, os.path.join(root, "dp1")]


def test_a_set_refused_by_one_rank_is_put_back_on_the_others(tmp_path, monkeypatch):
    """Input: rank 1 refuses the `set`; rank 0 applied it (before: 64). Expected: not ok, the
    error names dp1, and rank 0 gets a second `set` with its old value, so the ranks never
    keep different limits."""
    root, seen = _ranks(tmp_path, 2, 2), []

    def one(r, op, t, p):
        seen.append((r, p))
        if r.endswith("dp1"):
            return {"ok": False, "error": "above the boot value"}
        return {"ok": True, "before": {"target_max_num_seqs": 64}}
    monkeypatch.setattr(LR, "_request_one", one)
    out = LR.request(root, "set", values={"max_num_seqs": 8})
    assert not out["ok"] and "dp1" in out["error"]
    assert seen[-1] == (root, {"values": {"max_num_seqs": 64}}) and out["ranks"][0]["reverted"]


def test_missing_rank_agents_refuse_the_request(tmp_path):
    """Input: rank 0 says dp_size 2, but only rank 0 wrote ready.json. Expected: not ok, the
    error says how many ranks have an agent; nothing is sent."""
    root = _ranks(tmp_path, 1, 2)
    out = LR.request(root, "set", values={"max_num_seqs": 8})
    assert not out["ok"] and "1 of 2" in out["error"]


def test_the_weight_daemon_serves_tp_times_dp_gpus(tmp_path, monkeypatch):
    """Input: TP 2 x DP 2 with 4 visible GPUs. Expected: 4 socket paths (one per GPU of the
    engine), and the daemon command carries --data-parallel-size 2."""
    asked = []
    monkeypatch.setattr(weights, "gpu_uuids", lambda visible, n: asked.append(n) or [f"GPU-{i}" for i in range(n)])
    visible = ",".join(str(i) for i in range(4))
    assert len(socket_paths(str(tmp_path), visible, 2, 2)) == 4 and asked == [4]
    cmd = weights.daemon_cmd("m", str(tmp_path), tp=2, dp=2)
    assert cmd[cmd.index("--data-parallel-size") + 1] == "2"
    assert "--data-parallel-size" not in weights.daemon_cmd("m", str(tmp_path), tp=2)
