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

Not covered yet: CUDA graph recapture under MoE DP (capture runs forward passes that hold
cross-rank collectives; every rank would have to capture in lockstep). A plan that asks for a
rebuild is refused here when more than one rank exists.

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
    out = {0: os.fspath(root)}
    for name in os.listdir(root):
        if name.startswith("dp") and name[2:].isdigit() and os.path.isdir(os.path.join(root, name)):
            out[int(name[2:])] = os.path.join(root, name)
    return [out[k] for k in sorted(out)]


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


def run(root, port, cmd, timeout=300.0):
    """Run `cmd` on every DP rank. Mutating ops run inside one engine pause and are undone on
    every rank when any rank fails. Returns {"ok", "ranks": [...], "dp": n, "timeline": {...}}."""
    op, rs = cmd.get("op"), roots(root)
    if op not in MUTATING or len(rs) == 1:
        replies = send_all(root, {**cmd, "dp_fanout": True}, timeout)
        return {"ok": all(r.get("ok") for r in replies), "dp": len(rs), "ranks": replies}
    plan = cmd.get("plan") or {}
    if op != "undo" and (plan.get("rebuild") or op in ("recapture_extend", "r1_extend")):
        return {"ok": False, "dp": len(rs), "codes": ["dp_recapture_unsupported"], "ranks": [],
                "error": "CUDA graph recapture across DP ranks is not supported yet"}
    if op == "txn" and "id" not in plan:      # one id on every rank, so undo/prove can name it
        import uuid
        cmd = {**cmd, "plan": {**plan, "id": "dp-" + uuid.uuid4().hex[:12]}}
    tl = {"t0": time.time()}
    _http(port, "/pause?mode=keep&clear_cache=false", timeout=timeout)
    tl["paused"] = time.time()
    rolled_back = []
    try:
        replies = send_all(root, {**cmd, "dp_fanout": True}, timeout)
        tl["applied"] = time.time()
        ok = all(_committed(r) for r in replies)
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
