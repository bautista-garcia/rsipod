"""CPU tests of weights_patch.py: no engine, no GPU. vLLM's TensorEntry is a stand-in with the
same two methods; the mapping test maps a real file (CUDA registration is not run on CPU)."""
import mmap
import os
import sys
import tempfile
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weights_patch as W  # noqa: E402

MAPS = (
    "7f0000000000-7f0000100000 rw-s 00000000 00:1a 11 /dev/shm/t/vllm_engram_ab\n"
    "7f0000200000-7f0000300000 rw-p 00000000 00:1a 12 /dev/shm/t/private_copy\n"
    "7f0000400000-7f0000500000 rw-s 00001000 00:1a 13 /dev/shm/t/gone (deleted)\n"
    "7f0000600000-7f0000700000 rw-s 00000000 00:1a 14 /dev/shm/other/file\n")


class FileRefTest(unittest.TestCase):
    def test_a_tensor_inside_a_shared_file_of_the_folder_is_a_reference(self):
        """Input: 4096 bytes at 0x100 inside the shared mapping of /dev/shm/t/vllm_engram_ab.
        Expected: (that file, offset 0x100)."""
        self.assertEqual(W.file_ref(0x7f0000000100, 4096, "/dev/shm/t", MAPS),
                         ("/dev/shm/t/vllm_engram_ab", 0x100))

    def test_memory_an_engine_could_not_map_is_not_a_reference(self):
        """Inputs: a private mapping, an unlinked file, a file of another folder, a range that
        runs past its mapping. Expected: None each (shipped by value, as vLLM does). Pain
        point: a reference to an unlinked or private file gives the engine other bytes."""
        for address, nbytes in ((0x7f0000200000, 16), (0x7f0000400000, 16), (0x7f0000600000, 16),
                                (0x7f00000ffff0, 4096)):
            self.assertIsNone(W.file_ref(address, nbytes, "/dev/shm/t", MAPS))


class ProtocolPatchTest(unittest.TestCase):
    def setUp(self):
        class TensorEntry:
            def __init__(self, kind, ipc_args=None, cpu_tensor=None):
                self.kind, self.ipc_args, self.cpu_tensor = kind, ipc_args, cpu_tensor

            @classmethod
            def from_tensor(cls, tensor, kind):
                return cls(kind, cpu_tensor="by value")

            def rebuild(self, device_index):
                return ("vllm rebuild", device_index)
        self.entry = TensorEntry
        W._patch_protocol(types.SimpleNamespace(TensorEntry=TensorEntry))

    def test_without_the_folder_every_tensor_goes_vllms_way(self):
        """Input: RSIPOD_HOST_TABLES_DIR unset. Expected: vLLM's own entry and rebuild."""
        os.environ.pop(W.ENV, None)
        tensor = types.SimpleNamespace(detach=lambda: self.fail("not looked at"))
        self.assertEqual(self.entry.from_tensor(tensor, "param").cpu_tensor, "by value")
        self.assertEqual(self.entry("param", ipc_args=("cuda", 1)).rebuild(3), ("vllm rebuild", 3))

    def test_a_marked_entry_is_rebuilt_from_its_file(self):
        """Input: an entry (MARK, path, 8, 16, uint8, (4, 4)). Expected: rebuild asks
        map_table for exactly that view; vLLM's CUDA rebuild is not called."""
        seen = []
        orig, W.map_table = W.map_table, lambda *a: seen.append(a) or "mapped"
        try:
            got = self.entry("param", ipc_args=(W.MARK, "/dev/shm/t/f", 8, 16, "torch.uint8", (4, 4))).rebuild(0)
        finally:
            W.map_table = orig
        self.assertEqual((got, seen), ("mapped", [("/dev/shm/t/f", 8, 16, "torch.uint8", (4, 4))]))


class KeptFilesTest(unittest.TestCase):
    def test_the_table_file_stays_linked_in_the_daemons_folder(self):
        """Input: the Engram module's `tempfile.NamedTemporaryFile(prefix=, dir=/dev/shm)` with
        the folder set. Expected: the file is created in the folder and still exists after
        the `with` block (vLLM's own is unlinked there, so no engine could map it)."""
        with tempfile.TemporaryDirectory() as root:
            folder = os.path.join(root, "tables")
            os.environ[W.ENV] = folder
            try:
                with W._KeptFiles(tempfile).NamedTemporaryFile(prefix="vllm_engram_", dir=root) as f:
                    f.truncate(mmap.PAGESIZE)
                    path = f.name
            finally:
                os.environ.pop(W.ENV)
            self.assertEqual((os.path.dirname(path), os.path.getsize(path)), (folder, mmap.PAGESIZE))
            self.assertEqual(W.clear(folder), mmap.PAGESIZE)
            self.assertFalse(os.path.exists(folder))


if __name__ == "__main__":
    unittest.main()


def test_engine_skips_the_shm_space_check_when_the_daemon_tables_are_there(tmp_path, monkeypatch):
    """Input: an Engram module whose /dev/shm check says "full" (the daemon's tables fill it),
    and the daemon's folder with a table file. Action: the patched check, in an engine and in
    the daemon. Expect: the engine gets None for a size the folder already holds (it maps the
    daemon's tables and must keep the daemon's Engram layout); the daemon and a larger size
    get the real answer; with no folder in the environment nothing changes."""
    import tempfile
    from types import SimpleNamespace
    module = SimpleNamespace(tempfile=tempfile, _shm_shortfall=lambda n: "full")
    W._patch_engram(module)
    W._patch_engram(module)                     # twice: still one wrapper
    folder = tmp_path / "tables"; folder.mkdir()
    (folder / "t0").write_bytes(b"x" * 4096)
    monkeypatch.setattr(W, "_is_daemon", lambda: False)
    assert module._shm_shortfall(4096) == "full"            # no folder in the environment
    monkeypatch.setenv(W.ENV, str(folder))
    assert module._shm_shortfall(4096) is None
    assert module._shm_shortfall(8192) == "full"
    monkeypatch.setattr(W, "_is_daemon", lambda: True)
    assert module._shm_shortfall(4096) == "full"


def test_bmm_kernel_takes_pre_processed_weights_and_keeps_its_block_size():
    """Input: the DeepGEMM MXFP8 BMM kernel class (flag off, as in vLLM) and the ModelOpt
    linear method. Action: the two patches, then the method's weight step on a layer with a
    3-D (already processed) weight and on a 2-D one. Expect: the flag is on; the 3-D layer
    gets the block size the kernel's own step sets; a 2-D layer and another kernel do not."""
    from types import SimpleNamespace

    class DeepGemmMxfp8BmmLinearKernel:
        supports_pre_processed_weights = False

    class ModelOptLinearMethod:
        def __init__(self, kernel):
            self.kernel, self.calls = kernel, 0

        def process_weights_after_loading(self, layer):
            self.calls += 1

    W._patch_bmm_kernel(SimpleNamespace(DeepGemmMxfp8BmmLinearKernel=DeepGemmMxfp8BmmLinearKernel))
    module = SimpleNamespace(ModelOptLinearMethod=ModelOptLinearMethod)
    W._patch_modelopt(module); W._patch_modelopt(module)
    assert DeepGemmMxfp8BmmLinearKernel.supports_pre_processed_weights is True
    done, raw, other = (SimpleNamespace(weight=SimpleNamespace(ndim=n)) for n in (3, 2, 3))
    method = ModelOptLinearMethod(DeepGemmMxfp8BmmLinearKernel())
    method.process_weights_after_loading(done); method.process_weights_after_loading(raw)
    ModelOptLinearMethod(object()).process_weights_after_loading(other)
    assert method.calls == 2 and done.weight_block_size == [1, 32]
    assert not hasattr(raw, "weight_block_size") and not hasattr(other, "weight_block_size")


def test_buffers_made_real_after_a_meta_build_keep_their_sharing():
    """Input: a model built on the meta device where the model and a layer hold the SAME scratch
    buffer (plain attributes), plus a list and a dict with meta tensors, and one real tensor.
    Action: rebuild_engram on the CPU. Expect: nothing is left on the meta device, the shared
    buffer is still one object in both holders (vLLM's indexer writes it in one place and the
    attention reads it in the other), and the real tensor is not replaced."""
    try:
        import torch
    except ImportError:
        import pytest
        pytest.skip("torch is not installed")
    from types import SimpleNamespace
    old = sys.modules.get(W.ENGRAM)
    sys.modules[W.ENGRAM] = SimpleNamespace(Engram=type("Engram", (), {}))
    try:
        model, layer = torch.nn.Module(), torch.nn.Module()
        model.layer = layer
        model.topk = torch.empty(4, 2, device="meta"); layer.topk = model.topk
        layer.parts = [model.topk, torch.empty(3, device="meta")]
        layer.named = {"x": torch.empty(5, device="meta")}
        layer.kept = torch.ones(2)
        kept = layer.kept
        report = W.rebuild_engram(model, torch.device("cpu"))
    finally:
        if old is None:
            del sys.modules[W.ENGRAM]
        else:
            sys.modules[W.ENGRAM] = old
    assert model.topk.device.type == "cpu" and layer.topk is model.topk and layer.parts[0] is model.topk
    assert layer.parts[1].device.type == "cpu" and layer.named["x"].device.type == "cpu" and layer.kept is kept
    assert report["distinct"] == 3 and sorted(report["other_meta"]) == [".topk", "layer.named", "layer.parts", "layer.topk"]
