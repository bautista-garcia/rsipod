"""Patches of vLLM's weight cache (`vllm preload` daemon + `ipc_cache` loader) that a model with
host-memory tables or a draft model needs. Loaded by live_site/sitecustomize.py in every
process of the daemon and of the engine; each patch does nothing unless its case is met.

1. Host tables by reference. The weight cache exports CUDA tensors as IPC handles (zero copy)
   but ships every CPU tensor by value: pickled whole, over the socket, once per rank. A model
   that keeps large tables in host memory (DeepSeek V4.1 Engram with `cpu_offload`: two tables
   of about 94 GiB, shared by the DP ranks through one /dev/shm file) is then copied several
   times, and the engine keeps a private unpinned copy per rank. On a 600 GiB pod, daemon +
   engine went over the memory limit.

   With RSIPOD_HOST_TABLES_DIR set (a folder in /dev/shm; weights.py and engine.py set the
   same one):
   - daemon: the shared table file is created in that folder and stays linked while the daemon
     lives (vLLM unlinks it at once). A CPU tensor whose memory is a shared mapping of a file
     in that folder is exported as (file, offset, bytes, dtype, shape), not by value.
   - engine: such an entry is rebuilt by mapping the same file (MAP_SHARED) and registering it
     with CUDA once per process (`cudaHostRegister`: the lookup kernels read it through UVA).
     The pages are the daemon's: no copy, no extra host memory, any number of DP ranks.
   An engine without this patch fails on such an entry (it is not a CUDA handle): fail closed.

2. The daemon's warm-up. The daemon's FlashInfer warm-up runs outside
   `set_current_vllm_config`; a model load there (a draft model with
   `--enable-ep-weight-filter`) asserts "Current vLLM config is not set" and the daemon dies:
   `warmup` now runs inside the daemon's config context. With speculative decoding the warm-up
   is skipped: its runner has one workspace lane and the speculator's dummy run needs a second
   ("Workspace lane 1 is not configured"), which also kills the daemon. The warm-up only fills
   the FlashInfer autotune cache; the engine tunes at its own start.

3. The engine keeps the daemon's Engram layout. Before it builds the model, vLLM checks that
   /dev/shm can hold the tables; if not, it shards the tables across the DP ranks. With the
   daemon's tables in /dev/shm the check fails in the engine, the engine picks the sharded
   layout, and the daemon's tensors do not fit it (the build then also tries symmetric memory
   on the meta device). The engine maps the daemon's tables and needs no space of its own:
   in an engine, the check passes when the daemon's folder already holds the bytes.

4. The DeepGEMM MXFP8 BMM kernel takes pre-processed weights. vLLM's flag for it is off, but
   its weight step only rewrites `weight` and `weight_scale` (the flag's own definition), and
   returns at once on a processed weight. The flag is set, and the block size that step also
   sets is put on the layer.

5. Plain tensor attributes after the meta-device build. The loader builds the model on the
   meta device and makes parameters and registered buffers real. DeepSeek V4.1 also holds
   scratch tensors as plain attributes (Engram staging rows, the indexer's top-k buffers).
   `rebuild_engram` makes them real after the loader's own step. A tensor that several modules
   hold stays ONE tensor: the indexer writes the top-k buffer through the model and each
   attention layer reads it through its own attribute (two copies gave wrong text).

With 1 to 5 and kvplan's RSIPOD_KVPLAN_MARKS (for a KV connector plugin that wraps the profile
run), DeepSeek V4.1 Flash at DP=2 with DSpark starts from the daemon: weights mapped in about
35 s (disk load: 344 s), healthy in about 145 s (cold: 499 s), outputs as a cold start's.

Not here: a table in private (not file-backed) host memory is still shipped by value. vLLM's
weight cache refuses EPLB, so a decode worker with `--enable-eplb` cannot use the daemon.
"""
import mmap
import os
import sys

ENV = "RSIPOD_HOST_TABLES_DIR"
MARK = "rsipod_host_table"
MIN_BYTES = 64 << 20            # smaller CPU tensors go by value, as before
PROTOCOL = "vllm.model_executor.model_loader.weight_cache.protocol"
DAEMON = "vllm.model_executor.model_loader.weight_cache.daemon"
ENGRAM = "vllm.models.deepseek_v41.common.engram"
BMM_KERNEL = "vllm.model_executor.kernels.linear.mxfp8.deep_gemm"
MODELOPT = "vllm.model_executor.layers.quantization.modelopt"
IPC_LOADER = "vllm.model_executor.model_loader.weight_cache.ipc_loader"

_MAPPED = {}                    # path -> (mmap, numpy owner, torch uint8 tensor), this process


def tables_dir(socket_dir):
    """The folder of the daemon that serves `socket_dir`: one per daemon, in /dev/shm."""
    import hashlib
    tag = hashlib.sha1(os.path.abspath(socket_dir).encode()).hexdigest()[:12]
    return f"/dev/shm/rsipod_tables_{tag}"


def clear(folder):
    """Remove the table files of a daemon that is gone (their pages are freed once no process
    maps them). Returns the bytes removed."""
    freed = 0
    try:
        names = os.listdir(folder)
    except OSError:
        return 0
    for name in names:
        path = os.path.join(folder, name)
        try:
            freed += os.path.getsize(path)
            os.remove(path)
        except OSError:
            pass
    try:
        os.rmdir(folder)
    except OSError:
        pass
    return freed


def file_ref(address, nbytes, folder, maps=None):
    """(path, offset) when [address, address + nbytes) lies in one shared mapping of a linked
    file under `folder`, else None. `maps`: the text of /proc/self/maps (tests)."""
    if maps is None:
        try:
            with open("/proc/self/maps") as f:
                maps = f.read()
        except OSError:
            return None
    prefix = os.path.join(os.path.abspath(folder), "")
    for line in maps.splitlines():
        parts = line.split(None, 5)
        if len(parts) < 6 or not parts[5].startswith(prefix) or parts[5].endswith(" (deleted)"):
            continue
        start, end = (int(x, 16) for x in parts[0].split("-"))
        if "s" not in parts[1] or not (start <= address and address + nbytes <= end):
            continue
        return parts[5], address - start + int(parts[2], 16)
    return None


def map_table(path, offset, nbytes, dtype, shape):
    """The tensor of one exported host table: a view of `path` mapped shared and pinned."""
    import numpy as np
    import torch
    if path not in _MAPPED:
        with open(path, "r+b") as f:
            size = os.fstat(f.fileno()).st_size
            mapping = mmap.mmap(f.fileno(), size, flags=mmap.MAP_SHARED)
        owner = np.frombuffer(mapping, dtype=np.uint8)
        result = torch.cuda.cudart().cudaHostRegister(owner.ctypes.data, size, 0)
        if result.value != 0:
            raise RuntimeError(f"cudaHostRegister of host table {path} failed: {result}")
        tensor = torch.from_numpy(owner)
        if not tensor.is_pinned():
            raise RuntimeError(f"host table {path} is not pinned after cudaHostRegister")
        _MAPPED[path] = (mapping, owner, tensor)
    flat = _MAPPED[path][2][offset:offset + nbytes]
    return flat.view(getattr(torch, dtype.rsplit(".", 1)[-1])).view(tuple(shape))


def _patch_protocol(module):
    entry = module.TensorEntry
    if getattr(entry, "_rsipod_host_tables", False):
        return
    orig_from, orig_rebuild = entry.from_tensor.__func__, entry.rebuild

    def from_tensor(cls, tensor, kind):
        folder = os.environ.get(ENV)
        if not folder:
            return orig_from(cls, tensor, kind)
        data = tensor.detach()
        if not data.is_cuda and data.nbytes >= MIN_BYTES and data.is_contiguous():
            ref = file_ref(data.data_ptr(), data.nbytes, folder)
            if ref is not None:
                return cls(kind=kind, ipc_args=(MARK, ref[0], ref[1], data.nbytes,
                                                str(data.dtype), tuple(data.shape)))
        return orig_from(cls, tensor, kind)

    def rebuild(self, device_index):
        args = self.ipc_args
        if args is not None and args[0] == MARK:
            return map_table(*args[1:])
        return orig_rebuild(self, device_index)

    entry.from_tensor, entry.rebuild = classmethod(from_tensor), rebuild
    entry._rsipod_host_tables = True


class _KeptFiles:
    """Stands in for the Engram module's `tempfile`: the shared table file is created in the
    daemon's folder and is not deleted on close. Everything else is `tempfile`'s."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def NamedTemporaryFile(self, *args, **kwargs):  # noqa: N802 - tempfile's name
        folder = os.environ.get(ENV)
        if not folder:
            return self._real.NamedTemporaryFile(*args, **kwargs)
        os.makedirs(folder, exist_ok=True)
        return self._real.NamedTemporaryFile(*args, **{**kwargs, "dir": folder, "delete": False})


def _is_daemon():
    return DAEMON in sys.modules or "preload" in sys.argv[1:3]


def _folder_bytes(folder):
    try:
        return sum(os.path.getsize(os.path.join(folder, n)) for n in os.listdir(folder))
    except OSError:
        return 0


def _patch_engram(module):
    if not isinstance(module.tempfile, _KeptFiles):
        module.tempfile = _KeptFiles(module.tempfile)
    orig = module._shm_shortfall
    if getattr(orig, "_rsipod_host_tables", False):
        return

    def shortfall(num_bytes):
        # The engine maps the daemon's tables: it needs no /dev/shm space of its own. Without
        # this, a /dev/shm that the daemon's tables fill makes the engine choose another
        # Engram layout (tables sharded across the DP ranks) than the daemon exported.
        folder = os.environ.get(ENV)
        if folder and not _is_daemon() and _folder_bytes(folder) >= num_bytes:
            return None
        return orig(num_bytes)

    shortfall._rsipod_host_tables = True
    module._shm_shortfall = shortfall


def _patch_bmm_kernel(module):
    # Its process_weights_after_loading only rewrites `weight` and `weight_scale` (and returns
    # at once on a weight that is already 3-D): the definition of this flag in vLLM.
    module.DeepGemmMxfp8BmmLinearKernel.supports_pre_processed_weights = True


def _patch_modelopt(module):
    method = module.ModelOptLinearMethod
    if getattr(method, "_rsipod_bmm", False):
        return
    orig = method.process_weights_after_loading

    def process_weights_after_loading(self, layer):
        orig(self, layer)
        kernel = getattr(self, "kernel", None)
        if (type(kernel).__name__ == "DeepGemmMxfp8BmmLinearKernel"
                and getattr(getattr(layer, "weight", None), "ndim", 0) == 3):
            layer.weight_block_size = [1, 32]   # the kernel's own step sets it; skipped on pre-processed weights

    method.process_weights_after_loading, method._rsipod_bmm = process_weights_after_loading, True


def rebuild_engram(model, device):
    """After an ipc_cache build: the Engram layers' staging rows were made on the meta device
    (plain attributes, so the loader does not materialize them). Make them again on `device`.
    Returns what it rebuilt and every other plain tensor attribute still on the meta device
    (made real as zeros and named, so a buffer this function does not know is seen)."""
    import torch
    engram = sys.modules.get(ENGRAM)
    report = {"layers": 0, "other_meta": []}
    if engram is None:
        return report
    max_tokens = None
    with torch.device(device):
        for module in model.modules():
            if isinstance(module, engram.Engram) and module.staged_rows.device.type == "meta":
                if max_tokens is None:
                    from vllm.config import get_current_vllm_config
                    max_tokens = get_current_vllm_config().scheduler_config.max_num_batched_tokens
                module._prefetch_stream = None
                module._init_staging(max_tokens, module.embed_tokens.dim)
                report["layers"] += 1
        made = {}                   # id(meta tensor) -> its real tensor: one buffer that several
                                    # modules hold (the model and its layers) stays one buffer

        def real(value):
            if isinstance(value, torch.Tensor):
                if value.device.type != "meta":
                    return value, False
                if id(value) not in made:
                    made[id(value)] = torch.zeros_like(value, device=device)
                return made[id(value)], True
            if isinstance(value, (list, tuple)) and any(isinstance(x, torch.Tensor) for x in value):
                pairs = [real(x) for x in value]
                if not any(hit for _, hit in pairs):
                    return value, False
                if isinstance(value, list):
                    value[:] = [x for x, _ in pairs]
                    return value, True
                return tuple(x for x, _ in pairs), True
            if isinstance(value, dict) and any(isinstance(x, torch.Tensor) for x in value.values()):
                hit = False
                for key, x in list(value.items()):
                    value[key], one = real(x)
                    hit = hit or one
                return value, hit
            return value, False

        for name, module in model.named_modules():
            for attr, value in list(vars(module).items()):
                if attr in ("_parameters", "_buffers", "_modules"):
                    continue
                new, hit = real(value)
                if hit:
                    if new is not value:
                        setattr(module, attr, new)
                    report["other_meta"].append(f"{name}.{attr}")
        report["distinct"] = len(made)
    return report


def _patch_ipc_loader(module):
    if getattr(module, "_rsipod_engram_rebuild", False):
        return
    orig = module._materialize_remaining_meta_tensors

    def materialize(model, device):
        orig(model, device)
        report = rebuild_engram(model, device)
        if report["layers"] or report["other_meta"]:
            print(f"RSIPOD weights_patch: rebuilt after the meta build: {report}",
                  file=sys.stderr, flush=True)

    module._materialize_remaining_meta_tensors, module._rsipod_engram_rebuild = materialize, True


def _patch_daemon(module):
    daemon = module.WeightCacheDaemon
    if getattr(daemon, "_rsipod_warmup_config", False):
        return
    orig = daemon.warmup

    def warmup(self):
        from vllm.config import set_current_vllm_config
        if self.vllm_config.speculative_config is not None:
            # vLLM's warm-up runner cannot run a speculator: its dummy run asks for the
            # draft's workspace lane, which that runner does not have. The warm-up only
            # fills the FlashInfer autotune cache, and the engine tunes on its own start.
            print("RSIPOD weights_patch: FlashInfer warm-up skipped (speculative decoding)",
                  file=sys.stderr, flush=True)
            return None
        with set_current_vllm_config(self.vllm_config):
            return orig(self)

    daemon.warmup, daemon._rsipod_warmup_config = warmup, True


_PATCHES = ((PROTOCOL, _patch_protocol), (ENGRAM, _patch_engram), (DAEMON, _patch_daemon),
            (BMM_KERNEL, _patch_bmm_kernel), (MODELOPT, _patch_modelopt), (IPC_LOADER, _patch_ipc_loader))


def install():
    """Patch each module now if it is imported (a forked zygote child), else when it is."""
    import corelab  # noqa: F401  (core on sys.path)
    from rsipod import hooks
    for name, patch in _PATCHES:
        hooks.install_import_hook(name, patch, once=True)
