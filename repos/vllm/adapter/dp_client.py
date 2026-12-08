"""Fan-out client for data parallel (DP > 1): one transaction on every DP rank, atomically.

Each DP rank runs its own host (host.py) on its own channel folder: rank 0 on <dir>, rank k on
<dir>/dp<k>. A host commits atomically inside its own rank (engine core + TP workers) but knows
nothing of the other ranks. This client makes the change atomic across ranks with the engine's
own DP-aware pause (`POST /pause?mode=keep`, all ranks agree through an all-reduce and stop
stepping together):

    pause -> `txn` on every rank in parallel -> all committed? keep : undo the committed ones
          -> resume

No step runs between the first and the last commit, so no step mixes old and new code across
ranks. In-flight requests are kept and continue after the resume.

A plan with a graph rebuild (`"rebuild": ["R1"]`) runs in two steps inside the same pause:
commit with an empty capture on every rank, then `recapture_extend` on every rank at once. A
capture that fails on one rank undoes the transaction on every rank; a rank that hangs in a
capture (its peers wait in a collective) is not recovered here: respawn the engine.

    python3 -m adapter.dp_client <dir> <port> '{"op": "txn", "plan": {...}}'
    python3 -m adapter.dp_client <dir> <port> '{"op": "ping"}'
"""
import concurrent.futures as cf
import json
import os
import sys
import time
import urllib.request

from . import client

MUTATING = ("txn", "undo", "recapture_extend", "r1_extend")


def roots(root):
    """Channel folders of every DP rank that started a host, rank order."""
    from services import core_hook
    return core_hook.dp_roots(root)


def _http(port, path, method="POST", timeout=60.0):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method, data=b"" if method == "POST" else None)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode() or "{}"
    try:
        return json.loads(body)
    except ValueError:
        return {"raw": body}


def send_all(root, cmd, timeout=300.0):
    """Send `cmd` to every rank in parallel; replies in rank order."""
    rs = roots(root)
    with cf.ThreadPoolExecutor(len(rs)) as pool:
        futs = [pool.submit(client.send, r, dict(cmd), timeout) for r in rs]
        out = []
        for f in futs:
            try:
                out.append(f.result())
            except Exception as e:  # noqa: BLE001 - a rank that cannot answer is a failed rank
                out.append({"ok": False, "error": f"{type(e).__name__}: {e}"})
    return out


def _committed(reply):
    return bool(reply.get("ok")) and (reply.get("outcome") in (None, "committed"))


def run(root, port, cmd, timeout=300.0, capture_timeout=240.0):
    """Run `cmd` on every DP rank. Mutating ops run inside one engine pause and are undone on
    every rank when any rank fails. Returns {"ok", "ranks": [...], "dp": n, "timeline": {...}}."""
    op, rs = cmd.get("op"), roots(root)
    if op not in MUTATING or len(rs) == 1:
        replies = send_all(root, {**cmd, "dp_fanout": True}, timeout)
        return {"ok": all(r.get("ok") for r in replies), "dp": len(rs), "ranks": replies}
    plan = cmd.get("plan") or {}
    if op == "txn" and "id" not in plan:      # one id on every rank, so undo/prove can name it
        import uuid
        cmd = {**cmd, "plan": {**plan, "id": "dp-" + uuid.uuid4().hex[:12]}}
    # A plan with a graph rebuild runs in two steps. Capture runs forward passes, and under MoE
    # DP those hold cross-rank collectives: a rank that captures while a peer already failed
    # its commit blocks forever. So step 1 commits the code with an EMPTY capture on every rank
    # (nothing runs; a failed rank is undone safely), and step 2 captures on every rank at
    # once, when every rank is known to run the same code.
    spec_key = "recapture" if "recapture" in plan or "r1" not in plan else "r1"
    two_step = op == "txn" and bool(plan.get("rebuild"))
    if two_step:
        spec = dict(plan.get(spec_key) or {})
        sizes = spec.get("sizes")
        cmd = {**cmd, "plan": {**cmd["plan"], spec_key: {**spec, "sizes": []}}}
    tl = {"t0": time.time()}
    _http(port, "/pause?mode=keep&clear_cache=false", timeout=timeout)
    tl["paused"] = time.time()
    rolled_back = []
    try:
        replies = send_all(root, {**cmd, "dp_fanout": True}, timeout)
        tl["applied"] = time.time()
        ok = all(_committed(r) for r in replies)
        if ok and two_step:
            ext = send_all(root, {"op": "recapture_extend", "txn": cmd["plan"]["id"], "sizes": sizes,
                                  "gap_timeout_s": capture_timeout, "dp_fanout": True}, timeout)
            tl["captured"] = time.time()
            for reply, e in zip(replies, ext):
                reply["extend"] = e
            if not all(e.get("ok") for e in ext):
                # every rank committed: mark them all failed so the block below undoes them all
                ok = False
                for r in rs:
                    u = client.send(r, {"op": "undo", "txn": cmd["plan"]["id"], "dp_fanout": True}, timeout)
                    rolled_back.append({"root": r, "ok": bool(u.get("ok"))})
                for reply in replies:
                    reply["outcome"] = "rolled_back"
        if not ok and op == "txn":
            txn = cmd["plan"]["id"]
            for r, reply in zip(rs, replies):
                if _committed(reply):
                    u = client.send(r, {"op": "undo", "txn": reply.get("txn") or txn, "dp_fanout": True}, timeout)
                    rolled_back.append({"root": r, "ok": bool(u.get("ok"))})
            tl["rolled_back"] = time.time()
    finally:
        _http(port, "/resume", timeout=timeout)
        tl["resumed"] = time.time()
    return {"ok": ok, "dp": len(rs), "ranks": replies, "rolled_back": rolled_back,
            "outcome": "committed" if ok else ("rolled_back" if op == "txn" else "failed"),
            "pause_s": round(tl["resumed"] - tl["t0"], 4), "timeline": tl}


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], int(sys.argv[2]), json.loads(sys.argv[3])), indent=1))
