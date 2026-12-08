"""Golden case for vllm_args.override_finding and values the parser makes anew on each parse.
CPU only, no vLLM.

Run: python3 -m pytest repos/vllm/services/test_override_per_parse.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def test_a_value_the_parser_generates_per_parse_is_not_an_override():
    """Input: the same argv parsed twice; the KV transfer config holds a random engine_id that
    differs between the two parses (as vLLM's KVTransferConfig does), and the patch changes one
    other flag. Expect: no `vllm_args_override` finding. A real change inside that option (the
    connector) is still a finding. Before: every restart-class reconfigure of an engine with
    --kv-transfer-config was refused."""
    import vllm_args
    kv = lambda eid, conn="NixlConnector": {"kv_connector": conn, "engine_id": eid, "extra": {"connectors": [{"engine_id": eid}]}}
    parsed = lambda eid, conn="NixlConnector", thr=8192: {
        "args": {"model": "m", "long_prefill_token_threshold": thr},
        "explicit": ["long_prefill_token_threshold"],
        "explicit_values": {"kv_transfer_config": kv(eid, conn), "long_prefill_token_threshold": thr},
        "arities": {"--long-prefill-token-threshold": {"dest": "long_prefill_token_threshold", "nargs": "None", "pairs": [[1, 1]]}}}
    patch = ["--long-prefill-token-threshold", "4096"]
    assert vllm_args.override_finding(patch, parsed("a"), parsed("b", thr=4096)) is None
    bad = vllm_args.override_finding(patch, parsed("a"), parsed("b", conn="Other", thr=4096))
    assert bad and bad["check"] == "vllm_args_override" and "kv_transfer_config" in bad["observed"]
