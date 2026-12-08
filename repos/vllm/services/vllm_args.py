"""Read a `vllm serve` argv with vLLM's own parser, so vLLM stays the one source of truth for its
flags: the launcher passes the argv through verbatim and only reads back what it needs.

  parse(argv) -> {"ok": True, "args": {field: value}, "explicit": [fields set in argv],
                  "seconds": {"import", "build", "parse"}}
              or {"ok": False, "error": "<vLLM's argparse message>"}
  parse_live_patch(patch_argv) -> strict stdlib allowlist parser for `live_reconfig.LIVE_FIELDS`
      only (positive ASCII base-10 integers and `live_reconfig.SCHEDULING_POLICIES`); returns
      `(None, None)` on any other flag, suffix, or malformed value so callers fall back to `parse()`.
  synthesize_live_parsed(old_parsed, live_values, live_arities) -> overlays validated live fields
      onto `old_parsed` without importing vLLM's parser.
  override(base_argv, patch_argv) -> merged `vllm serve` argv with patch flags overriding base
  classify_reconfig(old_v, new_v) -> 4-tier classification (see kb/reconfiguration_matrix.md):
      - in_process_instant (scheduler/admission/KV-policy flags)
      - in_process_graph   (eager/CUDA graph flags)
      - warm_weights_ipc   (7-20 s worker restart with WeightHolder CUDA IPC, zero disk read)
      - live_reshard_or_cold (WeightCacheKey sharding or weight-format change)
    The tier says what the delta touches. `in_process` says whether it can be applied inside the
    running engine today: True only when every changed field has a live consumer
    (live_reconfig.LIVE_FIELDS: max_num_seqs, max_num_batched_tokens, scheduling_policy). Every other delta,
    including all of in_process_graph, is applied by a restart (engine.py says which path ran).

Contract:
- The parser is `make_arg_parser(FlexibleArgumentParser())`, the one `vllm serve` builds, so
  aliases (`-tp`), `--x=v`, underscores, `--config` YAML files and dotted JSON flags read the
  same as in the server.
- model follows `vllm serve`'s rule (vllm/entrypoints/cli/serve.py): a positional model lands in
  `model_tag` and replaces `model`; reading `.model` alone gives vLLM's default model.
- "explicit" means given in the argv (or in its --config file), even when the value equals
  vLLM's default: `--load-format auto` is explicit. It is measured by parsing a second time
  into a namespace that holds a sentinel for each field; argparse leaves a field it did not see
  at the sentinel. The model is explicit when model_tag or --model is given.
- Importing vLLM's parser pulls torch, transformers and triton but does not initialize CUDA
  (test_vllm_args.py checks this in a fresh process). Cost on our host: import 4.7-4.9 s, build
  0.16 s, parse 1 ms. The zygote has these imported already (zygote.py, request "parse").
"""
import argparse, contextlib, dataclasses, enum, io, os, re, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from live_reconfig import LIVE_FIELDS, SCHEDULING_POLICIES  # noqa: E402  (no vLLM import: cheap)

# Tier 2a: flags that change how weights are sharded across GPUs in WeightCacheKey.
RESHARD_FIELDS = (
    "tensor_parallel_size",
    "pipeline_parallel_size",
    "data_parallel_size",
    "enable_expert_parallel",
    "expert_placement_strategy",
)

# Tier 2b: flags that change weight checkpoint, dtype, quantization, KV scale tensors, or
# kernel-specific post-processed weight layout in WeightCacheKey.
WEIGHT_FORMAT_FIELDS = (
    "model",
    "revision",
    "dtype",
    "quantization",
    "hf_overrides",
    "kv_cache_dtype",
    "kv_cache_dtype_skip_layers",
    "moe_backend",
    "linear_backend",
    "linear_backend_per_quant",
)

# Tier 1A (in_process_instant): scheduler and admission flags. Only LIVE_FIELDS have a consumer
# inside the engine (live_reconfig.py); the others restart.
IN_PROCESS_INSTANT_FIELDS = (
    "max_num_seqs",
    "max_num_batched_tokens",
    "max_model_len",
    "enable_prefix_caching",
    "scheduling_policy",
    "enable_chunked_prefill",
    "async_scheduling",
    *(name for name in LIVE_FIELDS
      if name not in ("max_num_seqs", "max_num_batched_tokens", "scheduling_policy")),
)

# Tier 1B (in_process_graph): execution/compilation flags. No live consumer: they restart.
IN_PROCESS_GRAPH_FIELDS = (
    "enforce_eager",
    "cudagraph_capture_sizes",
    "max_cudagraph_capture_size",
    "compilation_config",
    "optimization_level",
    "speculative_config",
)

# Tier 2 (warm_weights_ipc, 7-20 s): KV pool sizing flags that require restarting the worker
# process while WeightHolder keeps post-processed weights resident in GPU memory over CUDA IPC.
WARM_WEIGHTS_IPC_FIELDS = (
    "gpu_memory_utilization",
    "block_size",
    "swap_space",
)

# All WeightCacheKey-preserving runtime flags (in_process_instant + in_process_graph + warm_weights_ipc).
WARM_IPC_FIELDS = (
    *IN_PROCESS_INSTANT_FIELDS,
    *IN_PROCESS_GRAPH_FIELDS,
    *WARM_WEIGHTS_IPC_FIELDS,
)

# Server/holder plumbing fields read by the launcher.
LAUNCHER_FIELDS = (
    "port",
    "host",
    "load_format",
    "worker_cls",
    "model_loader_extra_config",
)

# What the launcher reads back: dest names of vLLM's parser.
FIELDS = (
    "model", "port", "host", "tensor_parallel_size", "load_format", "enforce_eager",
    "worker_cls", "model_loader_extra_config",
    *(field_name for field_name in WARM_IPC_FIELDS + RESHARD_FIELDS + WEIGHT_FORMAT_FIELDS
      if field_name not in ("model", "tensor_parallel_size", "enforce_eager")),
)
_UNSET = object()
_KERNEL_CFG_FIELDS = ("moe_backend", "linear_backend", "linear_backend_per_quant")

# Short/long aliases and boolean flags for clean argv overriding without parser state mutation.
_FLAG_ALIASES = {
    "-tp": "--tensor-parallel-size",
    "-pp": "--pipeline-parallel-size",
    "-dp": "--data-parallel-size",
    "-ep": "--enable-expert-parallel",
    "-q": "--quantization",
    "-cc": "--compilation-config",
    "-sc": "--speculative-config",
    "-O": "--optimization-level",
}
_BOOL_DEFAULT_FALSE = {
    "--enforce-eager",
    "--enable-expert-parallel",
    "--async-scheduling",
    "--disable-log-stats",
}
_BOOL_FLAGS = _BOOL_DEFAULT_FALSE | {
    "-ep",
    "--no-enforce-eager",
    "--no-enable-expert-parallel",
    "--disable-expert-parallel",
    "--no-async-scheduling",
    "--enable-prefix-caching",
    "--no-enable-prefix-caching",
    "--disable-prefix-caching",
    "--enable-chunked-prefill",
    "--no-enable-chunked-prefill",
    "--disable-chunked-prefill",
}
_MULTI_VALUE_FLAGS = {
    "--cudagraph-capture-sizes",
    "--kv-cache-dtype-skip-layers",
}
_NEGATIVE_NUM_RE = re.compile(r"^-(?:\d+\.?|\.\d)\d*(?:[eE][+-]?\d+)?$")


def _is_option_token(token):
    return token.startswith("-") and token != "-" and not _NEGATIVE_NUM_RE.match(token)


def _normalize_value(value):
    """Normalize parsed values into JSON-safe primitives so direct and zygote parses match."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, enum.Enum):
        return _normalize_value(value.value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _normalize_value(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {str(key): _normalize_value(item_val) for key, item_val in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_normalize_value(item) for item in value]
    return str(value)


def _field_value(namespace, field_name):
    value = getattr(namespace, field_name, None)
    if value is None and field_name in _KERNEL_CFG_FIELDS:
        kernel_cfg = getattr(namespace, "kernel_config", None)
        if kernel_cfg is not None:
            value = (kernel_cfg.get(field_name)
                     if isinstance(kernel_cfg, dict)
                     else getattr(kernel_cfg, field_name, None))
    return _normalize_value(value)


def build():
    """vLLM's `vllm serve` parser and the seconds its import and build took. What the import
    and build print goes to stderr: vLLM's logger writes to stdout (with VLLM_LOGGING_LEVEL=DEBUG,
    vLLM 0.15.1 printed 16 lines at import), and the launcher's stdout is one JSON line."""
    t = time.time()
    with contextlib.redirect_stdout(sys.stderr):
        try:
            from vllm.entrypoints.common.cli_args import make_arg_parser
        except ImportError:                   # vLLM releases before the common/ split
            from vllm.entrypoints.openai.cli_args import make_arg_parser
        try:
            from vllm.utils.argparse_utils import FlexibleArgumentParser
        except ImportError:
            from vllm.utils import FlexibleArgumentParser
        t1 = time.time()
        parser = make_arg_parser(FlexibleArgumentParser(prog="vllm serve"))
    return parser, {"import": round(t1 - t, 3), "build": round(time.time() - t1, 3)}


def _lookup_action(parser, opt):
    actions = getattr(parser, "_option_string_actions", None) or {}
    if opt in actions:
        return actions[opt]
    if opt.startswith("--"):
        dash = "--" + opt[2:].replace("_", "-")
        if dash in actions:
            return actions[dash]
        under = "--" + opt[2:].replace("-", "_")
        if under in actions:
            return actions[under]
    return None


def _parser_consumed(argv, index, tok, act):
    if "=" in tok or act.nargs == 0:
        return 0
    if act.nargs in (None, 1):
        return 1 if index + 1 < len(argv) else 0
    if act.nargs == "?":
        if index + 1 < len(argv) and argv[index + 1] != "--" and not _is_option_token(argv[index + 1]):
            return 1
        return 0
    if isinstance(act.nargs, int):
        return min(act.nargs, max(0, len(argv) - index - 1))
    j = index + 1
    while j < len(argv) and argv[j] != "--" and not _is_option_token(argv[j]):
        j += 1
    return j - index - 1


def _inspect_argv_with_parser(argv, parser, ns, args, explicit):
    """Compare parser action arities against `_tokenize_argv` and capture explicit dest values."""
    argv = list(argv)
    _, _, spans = _tokenize_argv_spans(argv)
    arities = {}
    explicit_values = {f: args[f] for f in explicit if f in args}
    index = 0
    while index < len(argv):
        tok = argv[index]
        if tok == "--":
            break
        if not _is_option_token(tok):
            index += 1
            continue
        opt = tok.split("=", 1)[0]
        act = _lookup_action(parser, opt)
        if act is None:
            index += 1
            continue
        p_consumed = _parser_consumed(argv, index, tok, act)
        t_consumed = spans.get(index, 0)
        canon = _canonical_flag(tok)
        entry = arities.setdefault(
            canon, {"dest": act.dest, "nargs": str(act.nargs), "pairs": []}
        )
        entry["pairs"].append([p_consumed, t_consumed])
        if act.dest and act.dest not in ("help", argparse.SUPPRESS):
            explicit_values[act.dest] = _normalize_value(getattr(ns, act.dest, None))
        index += 1 + p_consumed
    if "model" in explicit:
        explicit_values["model"] = args["model"]
    return explicit_values, arities


def parse(argv, parser=None):
    seconds = {}
    if parser is None:
        parser, seconds = build()
    t = time.time()
    out = io.StringIO()
    try:
        with contextlib.redirect_stderr(out), contextlib.redirect_stdout(out):
            ns = parser.parse_args(list(argv))
            seen = parser.parse_args(list(argv), namespace=argparse.Namespace(
                kernel_config=_UNSET, **{field_name: _UNSET for field_name in FIELDS}))
    except SystemExit:                        # argparse error (or --help): its last line
        lines = out.getvalue().strip().splitlines()
        return {"ok": False, "error": lines[-1] if lines else "vllm serve: exited parsing"}
    except Exception as e:                    # FlexibleArgumentParser raises ValueError too
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    args = {field_name: _field_value(ns, field_name) for field_name in FIELDS}
    explicit = [field_name for field_name in FIELDS if getattr(seen, field_name, _UNSET) is not _UNSET]
    seen_kernel_cfg = getattr(seen, "kernel_config", _UNSET)
    if seen_kernel_cfg is not _UNSET and seen_kernel_cfg is not None:
        default_kernel_cfg = getattr(parser.parse_args([]), "kernel_config", None)
        for field_name in _KERNEL_CFG_FIELDS:
            if field_name not in explicit and _field_value(ns, field_name) != (
                _normalize_value(getattr(default_kernel_cfg, field_name, None))
                if default_kernel_cfg is not None else None
            ):
                explicit.append(field_name)
    if getattr(ns, "model_tag", None) is not None:         # serve.py: model_tag wins
        args["model"] = ns.model_tag
        explicit = sorted(set(explicit) | {"model"}, key=FIELDS.index)
    explicit_values, arities = _inspect_argv_with_parser(argv, parser, ns, args, explicit)
    seconds["parse"] = round(time.time() - t, 4)
    return {"ok": True, "args": args, "explicit": explicit,
            "explicit_values": explicit_values, "arities": arities, "seconds": seconds}


def _canonical_flag(token):
    """Canonical flag key for an option token (unifies underscores, aliases, --no-*, --flag=v)."""
    option = token.split("=", 1)[0]
    if option.startswith("--"):
        option = "--" + option[2:].replace("_", "-")
    option = _FLAG_ALIASES.get(option, option)
    if option.startswith("--no-"):
        return "--" + option[5:]
    if option.startswith("--disable-"):
        return "--enable-" + option[10:]
    return option


def _tokenize_argv_spans(argv):
    """Split a `vllm serve` argv into `(positional_model, items, {opt_index: consumed})`."""
    model = None
    items = []
    spans = {}
    index = 0
    argv = list(argv)
    while index < len(argv):
        token = argv[index]
        if not _is_option_token(token):
            if model is None:
                model = token
                index += 1
                continue
            items.append((None, [token]))
            index += 1
            continue
        opt_index = index
        option = token.split("=", 1)[0]
        normalized_opt = ("--" + option[2:].replace("_", "-")) if option.startswith("--") else option
        canonical_opt = _canonical_flag(token)
        if "=" in token or normalized_opt in _BOOL_FLAGS:
            chunk = [token]
            index += 1
        else:
            chunk = [token]
            index += 1
            while index < len(argv) and not _is_option_token(argv[index]):
                chunk.append(argv[index])
                index += 1
                if canonical_opt not in _MULTI_VALUE_FLAGS:
                    break
        spans[opt_index] = len(chunk) - 1
        if canonical_opt == "--model" and len(chunk) >= 2:
            model = chunk[1] if "=" not in chunk[0] else chunk[0].split("=", 1)[1]
        elif canonical_opt == "--model" and "=" in chunk[0]:
            model = chunk[0].split("=", 1)[1]
        items.append((canonical_opt, chunk))
    return model, items, spans


def _tokenize_argv(argv):
    """Split a `vllm serve` argv into (positional_model, [(canonical_opt, raw_tokens), ...])."""
    model, items, _ = _tokenize_argv_spans(argv)
    return model, items


def override(base_argv, patch_argv):
    """Apply `patch_argv` overrides onto `base_argv`, returning a clean `vllm serve` argv.
    - Preserves the model from `base_argv` unless `patch_argv` provides a positional model or
      `--model`.
    - Drops any option in `base_argv` whose canonical flag is overridden in `patch_argv`.
    - When `patch_argv` negates a default-false boolean flag (`--no-enforce-eager`,
      `--no-enable-expert-parallel`, `--no-async-scheduling`), drops the flag from `base_argv`
      and omits the `--no-*` token so both real vLLM and stub parsers resolve `False`."""
    base_model, base_items = _tokenize_argv(base_argv)
    patch_model, patch_items = _tokenize_argv(patch_argv)
    overridden = {canonical_opt for canonical_opt, _ in patch_items if canonical_opt is not None}
    if patch_model is not None:
        overridden.add("--model")
    merged_argv = []
    model = patch_model if patch_model is not None else base_model
    has_model_flag = any(canonical_opt == "--model" for canonical_opt, _ in patch_items) or (
        "--model" not in overridden
        and any(canonical_opt == "--model" for canonical_opt, _ in base_items)
    )
    if model is not None and not has_model_flag:
        merged_argv.append(model)
    for canonical_opt, chunk in base_items:
        if canonical_opt not in overridden:
            merged_argv.extend(chunk)
    for canonical_opt, chunk in patch_items:
        raw_opt = chunk[0].split("=", 1)[0]
        normalized_opt = (
            ("--" + raw_opt[2:].replace("_", "-")) if raw_opt.startswith("--") else raw_opt
        )
        if normalized_opt.startswith("--no-") and canonical_opt in _BOOL_DEFAULT_FALSE:
            continue
        merged_argv.extend(chunk)
    return merged_argv


def _flag_to_fields(canon):
    """Fallback field dest guesses for a canonical option when parser arities are absent."""
    if not canon or not canon.startswith("--"):
        return set()
    base = canon[2:].replace("-", "_")
    out = {base}
    if base.startswith("enable_"):
        out.add("disable_" + base[7:])
    elif base.startswith("disable_"):
        out.add("enable_" + base[8:])
    if base == "kernel_config":
        out.update(_KERNEL_CFG_FIELDS)
    return out


def _override_finding_payload(observed, expected):
    return {
        "check": "vllm_args_override",
        "observed": observed,
        "expected": expected,
        "why": "the merge took a value of a neighbouring flag for another field or model, or dropped it",
        "actions": ["put the model first or pass it as --model in the override",
                    "start the engine again with its full argv (engine.py start)"],
    }


# Keys vLLM's parser fills with a new random value on every parse (KVTransferConfig.engine_id:
# a uuid). Two parses of the same argv differ in them, so they say nothing about the merge.
_PER_PARSE_KEYS = frozenset(("engine_id",))


def _stable(value):
    """`value` without the keys the parser generates anew on each parse."""
    if isinstance(value, dict):
        return {k: _stable(v) for k, v in value.items() if k not in _PER_PARSE_KEYS}
    if isinstance(value, (list, tuple)):
        return [_stable(v) for v in value]
    return value


def override_finding(patch_argv, old_parsed, new_parsed):
    """A `vllm_args_override` finding when the merged argv (`override`) differs unexpectedly from
    `old_parsed` and `patch_argv`: checks model identity, non-model `FIELDS` and `explicit`
    flags, parser-level `explicit_values`, negated bool overrides, and tokenizer arity
    differences between `old_parsed` and `new_parsed`."""
    patch_model, patch_items = _tokenize_argv(patch_argv)
    old_args = old_parsed.get("args") or {}
    new_args = new_parsed.get("args") or {}
    want = patch_model if patch_model is not None else old_args.get("model")
    got = new_args.get("model")
    if got != want:
        return _override_finding_payload(
            f"the merged argv would serve {got!r}",
            f"{want!r} (the override's model, else the running engine's)",
        )

    old_arities = old_parsed.get("arities") or {}
    new_arities = new_parsed.get("arities") or {}
    patch_canons = {canon for canon, _ in patch_items if canon is not None}
    has_config = "--config" in patch_canons
    patch_dests = {"model"} if patch_model is not None else set()
    for canon, chunk in patch_items:
        if canon is None:
            continue
        info = new_arities.get(canon) or old_arities.get(canon)
        if info and info.get("dest"):
            patch_dests.add(info["dest"])
            if info["dest"] == "kernel_config":
                patch_dests.update(_KERNEL_CFG_FIELDS)
        raw_opt = chunk[0].split("=", 1)[0]
        raw_norm = ("--" + raw_opt[2:].replace("_", "-")) if raw_opt.startswith("--") else raw_opt
        raw_info = new_arities.get(raw_norm) or old_arities.get(raw_norm)
        if raw_info and raw_info.get("dest"):
            patch_dests.add(raw_info["dest"])
        patch_dests.update(_flag_to_fields(canon))

    old_explicit = set(old_parsed.get("explicit") or ())
    new_explicit = set(new_parsed.get("explicit") or ())
    old_ev = old_parsed.get("explicit_values") or {}
    new_ev = new_parsed.get("explicit_values") or {}

    if not has_config:
        for field_name in FIELDS:
            if field_name in patch_dests:
                continue
            if old_args.get(field_name) != new_args.get(field_name) or (
                (field_name in old_explicit) != (field_name in new_explicit)
            ):
                return _override_finding_payload(
                    f"the merged argv altered untouched field {field_name!r}: "
                    f"{old_args.get(field_name)!r} -> {new_args.get(field_name)!r}",
                    "all flags outside the override remain identical to the running engine",
                )
        for dest in sorted(set(old_ev) | set(new_ev)):
            if dest == "model_tag" or dest in patch_dests:
                continue
            if (dest in old_ev) != (dest in new_ev) or _stable(old_ev.get(dest)) != _stable(new_ev.get(dest)):
                return _override_finding_payload(
                    f"the merged argv altered untouched option {dest!r}: "
                    f"{old_ev.get(dest)!r} -> {new_ev.get(dest)!r}",
                    "all options outside the override remain identical to the running engine",
                )

    for canon, chunk in patch_items:
        if canon is None:
            continue
        raw_opt = chunk[0].split("=", 1)[0]
        norm_opt = ("--" + raw_opt[2:].replace("_", "-")) if raw_opt.startswith("--") else raw_opt
        if norm_opt.startswith("--no-"):
            info = new_arities.get(canon) or old_arities.get(canon)
            cand_dests = ([info["dest"]] if info and info.get("dest") else []) + sorted(_flag_to_fields(canon))
            for dest in cand_dests:
                if new_args.get(dest) is True or new_ev.get(dest) is True:
                    return _override_finding_payload(
                        f"negation {raw_opt} did not take effect ({dest} stayed True)",
                        f"{dest} set to False",
                    )

    for canon, old_info in old_arities.items():
        old_pairs = old_info.get("pairs") or []
        if not any(p != t for p, t in old_pairs):
            continue
        dest = old_info.get("dest")
        if canon in patch_canons or (dest and dest in patch_dests):
            return _override_finding_payload(
                f"tokenizer arity mismatch on overridden option {canon} (dest={dest!r}): {old_pairs}",
                "parser and tokenizer arities match for overridden options",
            )
        new_info = new_arities.get(canon)
        if not new_info or (new_info.get("pairs") or []) != old_pairs:
            return _override_finding_payload(
                f"tokenizer arity shifted for option {canon} between old ({old_pairs}) and new "
                f"({new_info.get('pairs') if new_info else None})",
                "unchanged option arity preserved across merge",
            )

    for canon in patch_canons:
        new_info = new_arities.get(canon)
        if new_info and new_info.get("nargs") == "0":
            pairs = new_info.get("pairs") or []
            if any(p != t for p, t in pairs):
                return _override_finding_payload(
                    f"boolean option {canon} in override swallowed a neighbouring token (pairs={pairs})",
                    "zero-arity option consumes zero arguments",
                )
    return None


def _build_control_actions(changed, new_args):
    """The live control actions for a delta whose every field has a consumer (LIVE_FIELDS):
    one `set_scheduler_limits` that live_reconfig.py applies on the engine loop thread."""
    fields = {f: new_args.get(f) for f in LIVE_FIELDS if f in changed}
    if not fields or any(f not in LIVE_FIELDS for f in changed):
        return []
    return [{"action": "set_scheduler_limits", "target": "EngineCore.scheduler (live_reconfig)",
             "fields": fields}]


_LIVE_FLAG_TO_FIELD = {
    f"--{field_name.replace('_', '-')}": field_name for field_name in LIVE_FIELDS
}
_LIVE_INT_FIELDS = frozenset(("max_num_seqs", "max_num_batched_tokens"))
_LIVE_POLICY_CHOICES = frozenset(SCHEDULING_POLICIES)


def parse_live_patch(patch_argv):
    """Fast stdlib parser for a `patch_argv` consisting strictly of `LIVE_FIELDS` flags.

    Accepts `--flag value` and `--flag=value` (hyphen or underscore spelling) for
    `--max-num-seqs`, `--max-num-batched-tokens`, and `--scheduling-policy`.
    Returns `(values, arities)` when every token is a syntactically valid live-field
    override with a valid primitive value, else `(None, None)` so the caller falls back
    to vLLM's full parser.
    """
    tokens = list(patch_argv)
    if not tokens:
        return None, None
    values = {}
    arities = {}
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if not token.startswith("--"):
            return None, None
        if "=" in token:
            raw_option, raw_value = token.split("=", 1)
            consumed = 0
            index += 1
        else:
            raw_option = token
            if index + 1 >= len(tokens):
                return None, None
            raw_value = tokens[index + 1]
            consumed = 1
            index += 2
        canonical_option = "--" + raw_option[2:].replace("_", "-")
        field_name = _LIVE_FLAG_TO_FIELD.get(canonical_option)
        if field_name is None:
            return None, None
        if field_name in _LIVE_INT_FIELDS:
            if not raw_value.isascii() or not raw_value.isdigit():
                return None, None
            try:
                parsed_value = int(raw_value)
            except ValueError:
                return None, None
            if parsed_value < 1:
                return None, None
        elif field_name == "scheduling_policy":
            if raw_value not in _LIVE_POLICY_CHOICES:
                return None, None
            parsed_value = raw_value
        else:
            return None, None
        values[field_name] = parsed_value
        entry = arities.setdefault(
            canonical_option, {"dest": field_name, "nargs": "None", "pairs": []}
        )
        entry["pairs"].append([consumed, consumed])
    return values, arities


def synthesize_live_parsed(old_parsed, live_values, live_arities, *, parse_seconds=0.0):
    """Build a `parse()`-compatible dict by overlaying validated `LIVE_FIELDS` values
    onto `old_parsed`, avoiding vLLM's parser import on the live reconfigure fast path."""
    started_at = time.monotonic()
    merged_args = {**(old_parsed.get("args") or {}), **live_values}
    explicit_set = set(old_parsed.get("explicit") or ()) | set(live_values)
    field_order = {
        field_name: field_index for field_index, field_name in enumerate(FIELDS)
    }
    merged_explicit = sorted(
        explicit_set,
        key=lambda field_name: (field_order.get(field_name, len(FIELDS)), field_name),
    )
    merged_explicit_values = {
        **(old_parsed.get("explicit_values") or {}),
        **live_values,
    }
    merged_arities = {
        **(old_parsed.get("arities") or {}),
        **live_arities,
    }
    elapsed_parse = max(0.0, float(parse_seconds)) + (time.monotonic() - started_at)
    return {
        "ok": True,
        "args": merged_args,
        "explicit": merged_explicit,
        "explicit_values": merged_explicit_values,
        "arities": merged_arities,
        "seconds": {"import": 0.0, "build": 0.0, "parse": round(elapsed_parse, 6)},
        "via": "live_fast_path",
    }


def classify_reconfig(old_parsed, new_parsed):
    """Classify the config delta between two parsed `vllm serve` argvs (`old_parsed`, `new_parsed`
    from `parse()`) into 4 operational tiers (documented in `repos/vllm/kb/reconfiguration_matrix.md`):
    - `in_process_instant`: scheduler/admission/KV-policy flags (`in_process=True` only when every
      changed field is in LIVE_FIELDS).
    - `in_process_graph`: eager/CUDA graph flags (`in_process=False`: no live consumer).
    - `warm_weights_ipc` (7-20 s): worker restart with resident `WeightHolder` CUDA IPC weights,
      zero disk reload (`in_process=False`, `weights_compatible=True`).
    - `live_reshard_or_cold`: `WeightCacheKey` sharding (`subtier='tier2a_reshard'`) or
      weight-format (`subtier='tier2b_weight_format'`) changed (`in_process=False`,
      `weights_compatible=False`).
    - `noop`: no engine or weight flag changed (`in_process=True`, `weights_compatible=True`)."""
    old_args = old_parsed.get("args") or {}
    new_args = new_parsed.get("args") or {}
    changed = {
        field_name: [old_args.get(field_name), new_args.get(field_name)]
        for field_name in FIELDS
        if field_name not in LAUNCHER_FIELDS
        and old_args.get(field_name) != new_args.get(field_name)
    }
    reshard_fields = [f for f in RESHARD_FIELDS if f in changed]
    weight_format_fields = [f for f in WEIGHT_FORMAT_FIELDS if f in changed]
    in_process_instant_fields = [f for f in IN_PROCESS_INSTANT_FIELDS if f in changed]
    in_process_graph_fields = [f for f in IN_PROCESS_GRAPH_FIELDS if f in changed]
    weight_key_changed = reshard_fields + weight_format_fields
    warm_ipc_fields = [f for f in changed if f not in weight_key_changed]
    warm_restart_fields = [
        f for f in warm_ipc_fields
        if f not in IN_PROCESS_INSTANT_FIELDS and f not in IN_PROCESS_GRAPH_FIELDS
    ]
    if not changed:
        tier, subtier, in_process = "noop", "noop", True
    elif weight_key_changed:
        tier, subtier, in_process = (
            "live_reshard_or_cold",
            "tier2a_reshard" if reshard_fields else "tier2b_weight_format",
            False,
        )
    elif warm_restart_fields:
        tier, subtier, in_process = "warm_weights_ipc", "tier1_warm_ipc", False
    elif in_process_graph_fields:
        tier, subtier, in_process = "in_process_graph", "tier1_in_process_graph", True
    else:
        tier, subtier, in_process = "in_process_instant", "tier1_in_process_instant", True
    live_fields = [f for f in changed if f in LIVE_FIELDS]
    if changed and in_process:
        # Only a delta made of LIVE_FIELDS has a consumer in the engine; the rest restarts.
        in_process = len(live_fields) == len(changed)
    control_actions = _build_control_actions(changed, new_args) if in_process else []
    return {
        "tier": tier,
        "subtier": subtier,
        "in_process": in_process,
        "live_fields": live_fields,
        "weights_compatible": not weight_key_changed,
        "changed": changed,
        "in_process_instant_fields": in_process_instant_fields,
        "in_process_graph_fields": in_process_graph_fields,
        "warm_restart_fields": warm_restart_fields,
        "warm_ipc_fields": warm_ipc_fields,
        "reshard_fields": reshard_fields,
        "weight_format_fields": weight_format_fields,
        "weight_key_changed": weight_key_changed,
        "control_actions": control_actions,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(parse(sys.argv[1:])))
