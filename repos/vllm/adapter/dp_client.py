"""Fan-out client for data parallel (DP > 1): one transaction on every DP rank, atomically.

Each DP rank runs its own host (host.py) on its own channel folder: rank 0 on <dir>, rank k on
<dir>/dp<k>. A host commits atomically inside its own rank (engine core + TP workers) but knows
nothing of the other ranks. This client makes the change atomic across ranks with the engine's
own DP-aware pause (`POST /pause?mode=keep`, all ranks agree through an all-reduce and stop
stepping together):

    prepare on every rank (the engine serves) -> pause -> commit on every rank
          -> all committed? keep : undo the committed ones -> resume

The pause holds only the commit. Each host does its phase 1 (parse, stage, compile a Triton or
C++ kernel) while the engine steps, then waits at a gate (`<dir>/gate/<txn>.prepared`); when
every rank waits there, the client pauses the engine and opens the gates (`.go`). A rank that
fails its prepare means `.abort` for the others: no rank commits and the engine is never
paused. No step runs between the first and the last commit, so no step mixes old and new code
across ranks. In-flight requests are kept and continue after the resume.

A plan with a graph rebuild (`"rebuild": ["R1"]`) commits with an empty capture on every rank
(steps then run eager, on the new code), and the graphs are captured afterwards in slices:
each slice is its own short pause with `recapture_extend` on every rank at once, largest sizes
first, and the engine serves between slices. So the edit is live after the commit pause and the
longest pause is one slice, not the whole capture (`capture_slice_s=None`: one pause for all). A capture that fails on one rank undoes the transaction on every rank; a rank that
hangs in a capture (its peers wait in a collective) is not recovered here: respawn the engine.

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


def _gate(root, txn, word):
    from services.core_hook import gate_path
    path = gate_path(root, txn, word)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()
    return path


def _prepare_all(pool, rs, cmd, timeout, gate_timeout):
    """Start the gated `txn` on every rank and wait until every rank is prepared and waits at
    its gate. Returns (futures, True), or (futures, False) when a rank answered before its
    gate (it failed) or did not get there in `timeout` seconds."""
    from services.core_hook import gate_path
    txn = cmd["plan"]["id"]
    for r in rs:
        for word in ("prepared", "go", "abort"):
            try:
                os.remove(gate_path(r, txn, word))
            except OSError:
                pass
    gated = {**cmd, "dp_fanout": True, "dp_gate": True, "dp_gate_timeout_s": gate_timeout}
    futs = [pool.submit(client.send, r, dict(gated), timeout) for r in rs]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if any(f.done() for f in futs):
            return futs, False
        if all(os.path.exists(gate_path(r, txn, "prepared")) for r in rs):
            return futs, True
        time.sleep(0.001)
    return futs, False


def _replies(futs):
    out = []
    for f in futs:
        try:
            out.append(f.result())
        except Exception as e:  # noqa: BLE001 - a rank that cannot answer is a failed rank
            out.append({"ok": False, "error": f"{type(e).__name__}: {e}"})
    return out


def _left_sizes(replies):
    """Sizes (num_tokens) the empty-capture commit left without graphs, largest first; None
    when a rank did not report them (then one extend captures everything)."""
    sizes = set()
    for reply in replies:
        ranks = (((reply.get("receipt") or {}).get("rebuild") or {}).get("ranks")) or {}
        if not ranks:
            return None
        for rank in ranks.values():
            if "eager" not in rank and not rank.get("skipped"):
                return None
            for mode_sizes in (rank.get("eager") or {}).values():
                sizes.update(int(s) for s in mode_sizes)
    return sorted(sizes, reverse=True)


def _undo_all(rs, txn, timeout):
    return [{"root": r, "ok": bool(client.send(r, {"op": "undo", "txn": txn, "dp_fanout": True}, timeout).get("ok"))}
            for r in rs]


def _capture_in_slices(root, port, rs, txn, sizes, replies, timeout, capture_timeout, slice_s, gap_s, pauses):
    """Capture `sizes` on every rank, one pause per slice. A capture call has a fixed cost
    (session, sync, collect) besides the cost per size, so slices grow: the first holds one
    size (the largest, the dearest), and each next one twice as many while twice the ranks'
    capture time still fits `slice_s`; a call over 1.5 x `slice_s` halves the next slice. `slice_s` None or 0:
    one slice with every size (the least total time, the longest pause).
    Returns (ok, rolled_back)."""
    todo = [None] if sizes is None else list(sizes)
    n, slices = (1 if slice_s else len(todo)), []
    for reply in replies:
        reply["extend"] = {"ok": True, "slices": slices}
    while todo:
        chunk, todo = todo[:n], todo[n:]
        t0 = time.time()
        _http(port, "/pause?mode=keep&clear_cache=false", timeout=timeout)
        try:
            # every slice but the last runs with the collector off (vLLM's gc freeze costs two
            # full collections per capture call); the last one freezes as vLLM does
            ext = send_all(root, {"op": "recapture_extend", "txn": txn, "sizes": None if chunk == [None] else chunk,
                                  "light_gc": bool(todo), "gap_timeout_s": capture_timeout, "dp_fanout": True}, timeout)
            ok = all(e.get("ok") for e in ext)
            rolled_back = [] if ok else _undo_all(rs, txn, timeout)
        finally:
            _http(port, "/resume", timeout=timeout)
        pauses.append(round(time.time() - t0, 4))
        slices.append({"sizes": chunk, "pause_s": pauses[-1], "seconds": [e.get("seconds") for e in ext],
                       "capture_s": [round(sum(c[2] for rank in (e.get("ranks") or []) for c in (rank.get("captured") or [])), 4) for e in ext],
                       "session": [[rank.get("session") for rank in (e.get("ranks") or [])] for e in ext],
                       "ok": ok, "errors": [e.get("error") for e in ext if not e.get("ok")]})
        if not ok:
            for reply, e in zip(replies, ext):
                reply["extend"] = {**e, "slices": slices}
                reply["outcome"] = "rolled_back"
            return False, rolled_back
        if slice_s:
            # the ranks' own capture time decides: the pause also holds the wait for the step
            # that was in flight, which a larger slice does not make longer
            spent = max((e.get("seconds") or 0.0) for e in ext)
            # double only when twice this slice still fits the target
            n = n * 2 if 2 * spent <= slice_s else (max(1, n // 2) if spent > 1.5 * slice_s else n)
        if todo:
            time.sleep(gap_s)
    return True, []


def run(root, port, cmd, timeout=300.0, capture_timeout=240.0, gate_timeout=120.0,
        capture_slice_s=2.0, capture_gap_s=0.25, pause_timeout=30.0):
    """Run `cmd` on every DP rank. `txn` prepares on every rank while the engine serves and
    commits inside one engine pause; a rank that fails undoes every rank. Graph rebuilds are
    captured after the commit in slices of about `capture_slice_s` seconds of pause each
    (None: all in one pause).
    Returns {"ok", "ranks": [...], "dp": n, "pause_s" (the commit pause), "pauses" (all of
    them), "max_pause_s", "total_s", "timeline"}."""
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
    rolled_back, pauses, futs = [], [], None
    pool = cf.ThreadPoolExecutor(len(rs))
    try:
        if op == "txn":
            txn = cmd["plan"]["id"]
            futs, ready = _prepare_all(pool, rs, cmd, timeout, gate_timeout)
            tl["prepared"] = time.time()
            if not ready:                      # no rank commits; the engine was never paused
                for r in rs:
                    _gate(r, txn, "abort")
                replies = _replies(futs)
                return {"ok": False, "dp": len(rs), "ranks": replies, "rolled_back": [], "outcome": "aborted",
                        "pause_s": 0.0, "pauses": [], "max_pause_s": 0.0,
                        "total_s": round(time.time() - tl["t0"], 4), "timeline": tl}
        tl["pause"] = time.time()
        try:
            _http(port, "/pause?mode=keep&clear_cache=false", timeout=pause_timeout)
        except Exception as e:  # noqa: BLE001 - an engine that cannot pause commits nothing
            # The ranks wait at their gates with nothing committed: abort them there. The
            # pause may still take effect later, so a resume is sent in any case.
            if op == "txn":
                for r in rs:
                    _gate(r, txn, "abort")
            try:
                _http(port, "/resume", timeout=pause_timeout)
            except Exception:  # noqa: BLE001
                pass
            replies = _replies(futs) if op == "txn" else []
            return {"ok": False, "dp": len(rs), "ranks": replies, "rolled_back": [], "outcome": "aborted",
                    "error": f"the engine did not pause in {pause_timeout} s ({type(e).__name__}: {e}); nothing was committed",
                    "pause_s": 0.0, "pauses": [], "max_pause_s": 0.0,
                    "total_s": round(time.time() - tl["t0"], 4), "timeline": tl}
        tl["paused"] = time.time()
        try:
            if op == "txn":
                for r in rs:
                    _gate(r, txn, "go")
                replies = _replies(futs)
            else:
                replies = send_all(root, {**cmd, "dp_fanout": True}, timeout)
            tl["applied"] = time.time()
            ok = all(_committed(r) for r in replies)
            if not ok and op == "txn":
                for r, reply in zip(rs, replies):
                    if _committed(reply):
                        u = client.send(r, {"op": "undo", "txn": reply.get("txn") or txn, "dp_fanout": True}, timeout)
                        rolled_back.append({"root": r, "ok": bool(u.get("ok"))})
                tl["rolled_back"] = time.time()
        finally:
            _http(port, "/resume", timeout=timeout)
            tl["resumed"] = time.time()
        pauses.append(round(tl["resumed"] - tl["pause"], 4))
        if ok and two_step:
            todo = _left_sizes(replies) if sizes is None else sorted({int(s) for s in sizes}, reverse=True)
            ok, rolled_back = _capture_in_slices(root, port, rs, txn, todo, replies, timeout, capture_timeout,
                                                 capture_slice_s, capture_gap_s, pauses)
            tl["captured"] = time.time()
    finally:
        pool.shutdown(wait=False)
    return {"ok": ok, "dp": len(rs), "ranks": replies, "rolled_back": rolled_back,
            "outcome": "committed" if ok else ("rolled_back" if op == "txn" else "failed"),
            "pause_s": pauses[0], "pauses": pauses, "max_pause_s": max(pauses),
            "total_s": round(time.time() - tl["t0"], 4), "timeline": tl}


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], int(sys.argv[2]), json.loads(sys.argv[3])), indent=1))
