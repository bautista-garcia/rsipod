"""Golden cases for the per-step scheduler settings of live_reconfig.py (SCHED_FIELDS). CPU
only, no vLLM: the scheduler and the engine core are plain objects with vLLM's attribute names.

Run: python3 -m pytest repos/vllm/services/test_live_sched_fields.py -v
"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_reconfig  # noqa: E402


class _Frozen:
    """A config class that refuses plain attribute assignment (as a validating dataclass can)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __setattr__(self, name, value):
        raise TypeError("frozen")


def _agent(cfg=None, prefix_caching=True, policy="fcfs", drop=()):
    cfg = cfg or SimpleNamespace(long_prefill_token_threshold=8192, max_async_kv_loads_per_step=None,
                                 max_num_inflight_kv_loads=None, enable_chunked_prefill=True)
    sched = SimpleNamespace(
        scheduler_config=cfg, max_num_running_reqs=64, max_num_scheduled_tokens=16384, max_num_active_reqs=64,
        adaptive_long_prefill_threshold=False, scheduler_reserve_full_isl=True, cache_aware_window=0,
        cache_aware_threshold=0.5, policy=SimpleNamespace(value=policy), running=[], waiting=[],
        cache_config=SimpleNamespace(enable_prefix_caching=prefix_caching))
    core = SimpleNamespace(scheduler=sched, prefill_schedule_interval=2, vllm_config=SimpleNamespace(
        scheduler_config=cfg, model_config=SimpleNamespace(max_model_len=1048576)))
    for owner, attr in drop:
        delattr({"sched": sched, "core": core}[owner], attr)
    return live_reconfig.Agent(core, None), core


def test_sched_fields_are_written_where_the_step_reads_them():
    """Input: an engine with the prod prefill scheduler values. Action: one `set` with every
    per-step setting. Expect: ok, and each value is on the object vLLM reads on a step (the
    scheduler config, the scheduler, the engine core); the view and `before` show old and new.
    Does not prove: that this vLLM build reads those attributes on a step (GPU run)."""
    agent, core = _agent()
    values = {"long_prefill_token_threshold": 4096, "long_prefill_token_threshold_adaptive": True,
              "prefill_schedule_interval": 4, "max_num_active_seqs": 32, "max_async_kv_loads_per_step": 4,
              "max_num_inflight_kv_loads": 8, "scheduler_reserve_full_isl": False,
              "cache_aware_admission_window": 16, "cache_aware_admission_threshold": 0.25}
    r = agent.apply(values)
    s = core.scheduler
    assert r["ok"], r
    assert s.scheduler_config.long_prefill_token_threshold == 4096 and s.adaptive_long_prefill_threshold is True
    assert core.prefill_schedule_interval == 4 and s.max_num_active_reqs == 32
    assert s.scheduler_config.max_async_kv_loads_per_step == 4 and s.scheduler_config.max_num_inflight_kv_loads == 8
    assert s.scheduler_reserve_full_isl is False and s.cache_aware_window == 16 and s.cache_aware_threshold == 0.25
    assert r["before"]["sched"]["prefill_schedule_interval"] == 2 and r["after"]["sched"] == values
    assert agent.boot["sched"]["long_prefill_token_threshold"] == 8192
    assert agent.apply({"max_async_kv_loads_per_step": None})["ok"] and s.scheduler_config.max_async_kv_loads_per_step is None


def test_bad_values_and_missing_settings_are_refused_and_nothing_changes():
    """Input: values of the wrong type or range, a cap above the boot slots, cache-aware
    admission without its conditions, and a vLLM build without one attribute. Action: `set`.
    Expect: every one is refused with the reason, and no attribute changed (also not the valid
    field sent together with a bad one)."""
    agent, core = _agent()
    for bad in ({"prefill_schedule_interval": 0}, {"prefill_schedule_interval": True}, {"long_prefill_token_threshold": -1},
                {"scheduler_reserve_full_isl": 1}, {"cache_aware_admission_threshold": 1.5}, {"max_num_active_seqs": 65},
                {"max_num_inflight_kv_loads": 0}, {"prefill_schedule_interval": 4, "long_prefill_token_threshold": "x"}):
        r = agent.apply(bad)
        assert not r["ok"] and r["error"], bad
    assert core.prefill_schedule_interval == 2 and core.scheduler.scheduler_config.long_prefill_token_threshold == 8192
    assert "fcfs" in _agent(policy="priority")[0].apply({"cache_aware_admission_window": 8})["error"]
    assert "prefix caching" in _agent(prefix_caching=False)[0].apply({"cache_aware_admission_window": 8})["error"]
    assert "fcfs" in agent.apply({"cache_aware_admission_window": 8, "scheduling_policy": "priority"})["error"]
    old, core2 = _agent(drop=(("core", "prefill_schedule_interval"),))
    r = old.apply({"prefill_schedule_interval": 4})
    assert not r["ok"] and "no such scheduler setting" in r["error"] and "prefill_schedule_interval" not in old.boot["sched"]


def test_a_config_class_that_refuses_assignment_is_still_set():
    """Input: a scheduler config whose __setattr__ raises. Action: set the long-prefill cap.
    Expect: ok and the value is there (the agent writes past the class's __setattr__)."""
    cfg = _Frozen(long_prefill_token_threshold=8192, max_async_kv_loads_per_step=None, max_num_inflight_kv_loads=None,
                  enable_chunked_prefill=True)
    agent, core = _agent(cfg)
    assert agent.apply({"long_prefill_token_threshold": 2048})["ok"]
    assert core.scheduler.scheduler_config.long_prefill_token_threshold == 2048


def test_the_new_fields_are_in_the_in_process_tier():
    """Input: a flag delta of only a SCHED_FIELDS flag. Action: vllm_args' tier decision.
    Expect: in_process (live), not a restart. A delta with a non-live flag still restarts."""
    import vllm_args
    for name in live_reconfig.SCHED_FIELDS:
        assert name in vllm_args.IN_PROCESS_INSTANT_FIELDS and name in vllm_args.FIELDS
    assert live_reconfig.check_values({"long_prefill_token_threshold": 0, "scheduler_reserve_full_isl": True,
                                       "cache_aware_admission_threshold": 0.5, "prefill_schedule_interval": 1}, {}) == []


def test_a_lower_max_num_seqs_also_lowers_the_admission_cap():
    """Input: an engine with max_num_seqs 64 and vLLM's separate admission cap at 64. Action:
    set max_num_seqs to 20, then back to 64, then the cap alone to 32, then max_num_seqs 16.
    Expect: the cap is never above the max_num_seqs target (20, 64, 32, 16). Before: the cap
    stayed at 64, vLLM admitted 64 requests and its assert len(running) <= max_num_running_reqs
    stopped the engine under load (seen on a decode engine with 80 open streams)."""
    agent, core = _agent()
    s = core.scheduler
    assert agent.apply({"max_num_seqs": 20})["ok"] and (s.max_num_running_reqs, s.max_num_active_reqs) == (20, 20)
    assert agent.apply({"max_num_seqs": 64})["ok"] and (s.max_num_running_reqs, s.max_num_active_reqs) == (64, 64)
    assert agent.apply({"max_num_active_seqs": 32})["ok"] and s.max_num_active_reqs == 32
    assert agent.apply({"max_num_seqs": 16})["ok"] and s.max_num_active_reqs == 16
    assert agent.apply({"max_num_seqs": 64})["ok"] and s.max_num_active_reqs == 32
