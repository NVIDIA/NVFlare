# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import errno
import gc
import io
import os
import tracemalloc
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import safetensors.torch
import torch
from safetensors.torch import load, save_file

from nvflare.apis.dxo import DXO, DataKind, from_shareable
from nvflare.apis.shareable import Shareable
from nvflare.app_common.decomposers.numpy_decomposers import NumpyArrayDecomposer
from nvflare.app_opt.pt import lazy_tensor_dict
from nvflare.app_opt.pt.decomposers import TensorDecomposer
from nvflare.app_opt.pt.lazy_tensor_dict import LazyTensorDict, _LazyRef, safetensors_refs
from nvflare.app_opt.pt.tensor_downloader import TensorDownloadable
from nvflare.app_opt.pt.tensor_file_ref import _TensorFileRef
from nvflare.fuel.utils import fobs
from nvflare.private.fed.task_worker import artifacts
from nvflare.private.fed.task_worker.artifacts import FileTaskArtifactStore
from nvflare.private.fed.task_worker.protocol import TaskAttemptIdentity
from tests.pt_tensor_test_utils import TENSOR_LAYOUTS, make_tensor_for_layout


@pytest.fixture
def payload_store(tmp_path):
    fobs.register(TensorDecomposer)
    fobs.register(NumpyArrayDecomposer)
    store = FileTaskArtifactStore(str(tmp_path / "attempts"))
    identity = TaskAttemptIdentity("job", "site", "task", "train", "attempt")
    store.create_attempt(identity)
    return store, identity, Path(store.attempt_dir(identity))


@pytest.mark.parametrize("layout", TENSOR_LAYOUTS)
@pytest.mark.parametrize("kind", ["input", "result"])
def test_artifact_round_trip_preserves_tensor_values_and_input_layout(payload_store, layout, kind):
    store, identity, _ = payload_store
    tensor = make_tensor_for_layout(layout)
    assert tensor.is_contiguous() == (layout == "contiguous")
    expected, strides = tensor.clone(), tensor.stride()
    payload = Shareable({"weight": tensor})

    if kind == "input":
        store.write_input(identity, payload)
        restored = store.read_input(identity)
    else:
        store.commit_result(identity, payload)
        restored, _ = store.read_result(identity)

    torch.testing.assert_close(restored["weight"], expected, rtol=0, atol=0)
    torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
    assert tensor.stride() == strides


def test_tensor_bytes_stay_out_of_fobs_and_nested_payload_round_trips(payload_store):
    store, identity, directory = payload_store
    tensors = [torch.full((256 * 1024,), float(i)) for i in range(4)]
    data = Shareable({"params": {"weights": tensors}, "array": np.arange(3), "epoch": 2})
    data.set_header("round", 7)
    data.add_cookie("workflow", "wf")
    reference = store.write_input(identity, data)

    assert reference.size < 2048
    assert b"sha256" in (directory / "input.fobs").read_bytes()
    assert len(list(directory.glob("input.T*.safetensors"))) == len(tensors)
    restored = store.read_input(identity)
    assert restored.get_header("round") == 7 and restored.get_cookie("workflow") == "wf"
    assert restored["epoch"] == 2
    assert np.array_equal(restored["array"], data["array"])
    assert all(torch.equal(a, b) for a, b in zip(tensors, restored["params"]["weights"]))


def test_lazy_input_tensors_can_be_reread_and_returned_by_reference(payload_store, monkeypatch):
    store, identity, directory = payload_store
    expected = torch.arange(5)
    inputs = DXO(DataKind.WEIGHTS, {"w": expected}, meta={"scale": torch.ones(1), "note": "test"})
    store.write_input(identity, inputs.to_shareable())

    lazy_store = FileTaskArtifactStore(store.root_dir, lazy_input_tensors=True)
    restored = from_shareable(lazy_store.read_input(identity))
    weight, scale = restored.data["w"], restored.meta["scale"]
    assert isinstance(weight, _LazyRef)
    assert isinstance(scale, _LazyRef)
    assert restored.meta["note"] == "test"
    assert weight.get_metadata().shape == tuple(expected.shape)
    assert weight.nbytes == expected.numel() * expected.element_size()
    assert torch.equal(scale.materialize(), inputs.meta["scale"])
    first_read = weight.materialize()
    assert torch.equal(first_read, expected)
    del first_read
    assert torch.equal(weight.materialize(), expected)

    monkeypatch.setattr(weight, "materialize", lambda: pytest.fail("returning an unchanged tensor must hard-link it"))
    lazy_store.commit_result(identity, Shareable({"w": weight}))
    assert os.path.samefile(weight.file_path, directory / "result.T0.safetensors")
    result, _ = lazy_store.read_result(identity)
    assert isinstance(result["w"], torch.Tensor)
    assert torch.equal(result["w"], expected)


def test_verified_tensor_opener_rejects_a_different_file(tmp_path):
    verified = tmp_path / "verified"
    unrelated = tmp_path / "unrelated"
    verified.touch()
    unrelated.touch()

    with pytest.raises(ValueError, match="verified task tensor file was replaced or modified"):
        with artifacts._open_verified_tensor(unrelated, verified_stat=verified.stat()):
            pytest.fail("the opener must reject an unrelated file")


@pytest.mark.parametrize("replace_file", [True, False], ids=["replaced", "rewritten-in-place"])
def test_download_rejects_changes_to_a_verified_task_input(payload_store, replace_file):
    store, identity, _ = payload_store
    expected = torch.ones(3)
    store.write_input(identity, Shareable({"w": expected}))
    lazy_store = FileTaskArtifactStore(store.root_dir, lazy_input_tensors=True)
    ref = lazy_store.read_input(identity)["w"]
    path = Path(ref.file_path)
    verified = path.stat()
    replacement = safetensors.torch.save({ref.key: torch.zeros_like(expected)})
    downloadable = TensorDownloadable({"w": ref}, max_chunk_size=1024)
    try:
        if replace_file:
            new_path = path.with_name("replacement.safetensors")
            new_path.write_bytes(replacement)
            new_path.replace(path)
            assert not os.path.samestat(path.stat(), verified)
        else:
            _, items, _ = downloadable.produce({}, "first-receiver")
            torch.testing.assert_close(load(items[0])["w"], expected)
            path.write_bytes(replacement)
            os.utime(path, ns=(verified.st_atime_ns, verified.st_mtime_ns + 1_000_000_000))
            rewritten = path.stat()
            assert os.path.samestat(rewritten, verified)
            assert rewritten.st_size == verified.st_size
            assert rewritten.st_mtime_ns != verified.st_mtime_ns
        with pytest.raises(ValueError, match="verified task tensor file was replaced or modified"):
            downloadable.produce({}, "receiver")
    finally:
        downloadable.release()


def test_lazy_input_reports_an_unavailable_descriptor_path(payload_store, monkeypatch):
    store, identity, _ = payload_store
    expected = torch.ones(3)
    store.write_input(identity, Shareable({"w": expected}))
    lazy_store = FileTaskArtifactStore(store.root_dir, lazy_input_tensors=True)
    exists = os.path.exists

    def exists_without_descriptor_paths(path):
        return not os.fspath(path).startswith(("/proc/self/fd/", "/dev/fd/")) and exists(path)

    monkeypatch.setattr(artifacts.os.path, "exists", exists_without_descriptor_paths)
    with pytest.raises(
        artifacts.TaskInputDescriptorUnavailableError,
        match=r"task input disk offload requires access to /(?:proc/self|dev)/fd",
    ):
        lazy_store.read_input(identity)
    assert torch.equal(store.read_input(identity)["w"], expected)


@pytest.mark.parametrize("changed_field", ["st_dev", "st_ino", "st_size", "st_mtime_ns"])
def test_lazy_input_checks_the_verified_file_for_reads_and_staging(payload_store, monkeypatch, changed_field):
    store, identity, directory = payload_store
    store.write_input(identity, Shareable({"w": torch.ones(3)}))
    lazy_store = FileTaskArtifactStore(store.root_dir, lazy_input_tensors=True)
    ref = lazy_store.read_input(identity)["w"]
    assert ref.get_metadata().shape == (3,)
    verified = os.stat(ref.file_path)
    fstat = os.fstat

    def changed_file_stat(fd):
        info = fstat(fd)
        if not os.path.samestat(info, verified):
            return info
        # Change exactly one field at the I/O boundary so another check cannot
        # hide a missing comparison.
        observed = SimpleNamespace(
            st_mode=info.st_mode,
            st_dev=info.st_dev,
            st_ino=info.st_ino,
            st_size=info.st_size,
            st_mtime_ns=info.st_mtime_ns,
        )
        setattr(observed, changed_field, getattr(observed, changed_field) + 1)
        return observed

    monkeypatch.setattr(artifacts.os, "fstat", changed_file_stat)
    for read in (ref.materialize, ref.get_metadata):
        with pytest.raises(ValueError, match="verified task tensor file was replaced or modified"):
            read()
    with pytest.raises(RuntimeError, match="verified task tensor file was replaced or modified"):
        lazy_store.commit_result(identity, Shareable({"w": ref}))
    assert not (directory / "result.T0.safetensors").exists()
    assert not (directory / "completion.json").exists()


def test_staging_rejects_an_input_ref_with_a_mismatched_checksum(payload_store, monkeypatch):
    store, identity, directory = payload_store
    store.write_input(identity, Shareable({"w": torch.ones(3)}))
    lazy_store = FileTaskArtifactStore(store.root_dir, lazy_input_tensors=True)
    ref = lazy_store.read_input(identity)["w"]

    monkeypatch.setattr(artifacts, "_fingerprint", lambda stream, _: (os.fstat(stream.fileno()).st_size, "0" * 64))
    with pytest.raises(RuntimeError, match="verified task tensor size or checksum changed before staging"):
        lazy_store.commit_result(identity, Shareable({"w": ref}))
    assert not (directory / "result.T0.safetensors").exists()
    assert not (directory / "completion.json").exists()


def test_verified_input_ref_rejects_an_unexpected_header(payload_store, monkeypatch):
    store, identity, directory = payload_store
    store.write_input(identity, Shareable({"w": torch.ones(3)}))
    lazy_store = FileTaskArtifactStore(store.root_dir, lazy_input_tensors=True)
    ref = lazy_store.read_input(identity)["w"]
    header = SimpleNamespace(keys=lambda: [ref.key, "extra"], metadata=lambda: None)
    monkeypatch.setattr(lazy_tensor_dict, "safe_open", lambda *args, **kwargs: nullcontext(header))

    with pytest.raises(ValueError, match="verified task tensor has unexpected keys"):
        ref.materialize()
    with pytest.raises(RuntimeError, match="verified task tensor has unexpected keys"):
        lazy_store.commit_result(identity, Shareable({"w": ref}))
    assert not (directory / "result.T0.safetensors").exists()
    assert not (directory / "completion.json").exists()


@pytest.mark.parametrize("intact_copy", [True, False], ids=["verified-copy", "copy-checksum-mismatch"])
def test_verified_input_copy_fallback_validates_bytes_before_publication(payload_store, monkeypatch, intact_copy):
    store, identity, directory = payload_store
    expected = torch.arange(5)
    store.write_input(identity, Shareable({"w": expected}))
    lazy_store = FileTaskArtifactStore(store.root_dir, lazy_input_tensors=True)
    ref = lazy_store.read_input(identity)["w"]
    source = Path(ref.file_path)
    destination = directory / "result.T0.safetensors"

    def no_links(*args):
        raise OSError(errno.EXDEV, "test filesystem cannot link")

    monkeypatch.setattr(artifacts, "_link_regular", no_links)
    monkeypatch.setattr(ref, "materialize", lambda: pytest.fail("copying a verified input must preserve its bytes"))
    if intact_copy:
        lazy_store.commit_result(identity, Shareable({"w": ref}))
        assert not destination.samefile(source)
        assert destination.read_bytes() == source.read_bytes()
        assert torch.equal(store.read_result(identity)[0]["w"], expected)
    else:
        monkeypatch.setattr(
            artifacts.shutil, "copyfileobj", lambda src, dst, length: dst.write(bytes(source.stat().st_size))
        )
        with pytest.raises(RuntimeError, match="tensor artifact changed while copying"):
            lazy_store.commit_result(identity, Shareable({"w": ref}))
        assert not destination.exists()
        assert not (directory / "completion.json").exists()


def test_lazy_input_rejects_tensor_artifact_with_extra_keys(payload_store, monkeypatch):
    store, identity, _ = payload_store
    save = safetensors.torch.save
    monkeypatch.setattr(safetensors.torch, "save", lambda tensors: save({**tensors, "extra": torch.zeros(1)}))
    store.write_input(identity, Shareable({"w": torch.ones(1)}))

    lazy_store = FileTaskArtifactStore(store.root_dir, lazy_input_tensors=True)
    with pytest.raises(ValueError, match="task tensor artifact has unexpected keys"):
        lazy_store.read_input(identity)


@pytest.mark.parametrize("value", [None, 0, 1, "true"])
def test_artifact_store_rejects_non_boolean_lazy_input_flag(payload_store, value):
    store, _, _ = payload_store
    with pytest.raises(TypeError, match="lazy_input_tensors must be bool"):
        FileTaskArtifactStore(store.root_dir, lazy_input_tensors=value)


def test_received_file_is_linked_and_survives_scratch_release(payload_store, tmp_path, monkeypatch):
    store, identity, directory = payload_store
    scratch = tmp_path / "offload"
    scratch.mkdir()
    file = scratch / "chunk_0.safetensors"
    save_file({"sender-id": torch.arange(10)}, str(file))
    owner = LazyTensorDict({"wire-id": (str(file), "sender-id")}, str(scratch))
    ref = owner.make_lazy_ref("wire-id")
    assert ref.nbytes == 80
    monkeypatch.setattr(ref, "materialize", lambda: pytest.fail("linking must not materialize the tensor"))
    store.write_input(identity, Shareable({"w": ref}))
    linked = directory / "input.T0.safetensors"
    assert os.stat(file).st_ino == os.stat(linked).st_ino
    owner.cleanup()
    assert not scratch.exists()
    assert torch.equal(store.read_input(identity)["w"], torch.arange(10))


@pytest.mark.parametrize("link_error", [None, errno.EXDEV, errno.EPERM, errno.EMLINK, errno.EOPNOTSUPP, errno.EIO])
def test_ref_link_fallback_keeps_its_key(payload_store, tmp_path, monkeypatch, link_error):
    store, identity, directory = payload_store
    source = tmp_path / "source.safetensors"
    tensors = {"a": torch.ones(3)}
    if link_error is None:
        tensors["b"] = torch.zeros(3)  # Only whole single-tensor files can be linked.
    else:

        def fail_link(*args):
            raise OSError(link_error, "test link failure")

        monkeypatch.setattr(artifacts, "_link_regular", fail_link)
    save_file(tensors, str(source))
    store.write_input(identity, Shareable({"w": safetensors_refs(str(source))["a"]}))
    assert os.stat(source).st_ino != os.stat(directory / "input.T0.safetensors").st_ino
    assert torch.equal(store.read_input(identity)["w"], tensors["a"])


@pytest.mark.parametrize("replace_during_open", [False, True])
def test_linking_rejects_replacement_of_a_fixed_checkpoint(payload_store, tmp_path, monkeypatch, replace_during_open):
    store, identity, directory = payload_store
    source = tmp_path / "checkpoint.safetensors"
    save_file({"w": torch.ones(3)}, str(source), metadata={"nvflare_model_id": "original"})
    ref = safetensors_refs(str(source))["w"]
    replacement = tmp_path / "replacement.safetensors"
    save_file({"w": torch.zeros(3)}, str(replacement), metadata={"nvflare_model_id": "replacement"})
    if replace_during_open:
        open_file = artifacts._open_protocol_file

        def replace_before_open(path):
            if os.fspath(path) == str(source):
                os.replace(replacement, source)
            return open_file(path)

        monkeypatch.setattr(artifacts, "_open_protocol_file", replace_before_open)
    else:
        os.replace(replacement, source)
    with pytest.raises(RuntimeError, match="model was replaced"):
        store.write_input(identity, Shareable({"w": ref}))
    assert not (directory / "input.json").exists()
    assert not (directory / "input.T0.safetensors").exists()


def test_linked_checkpoint_keeps_original_model_when_source_slot_advances(payload_store, tmp_path, monkeypatch):
    store, identity, directory = payload_store
    source = tmp_path / "checkpoint.safetensors"
    save_file({"w": torch.ones(3)}, str(source), metadata={"nvflare_model_id": "original"})
    ref = safetensors_refs(str(source))["w"]
    replacement = tmp_path / "replacement.safetensors"
    save_file({"w": torch.zeros(3)}, str(replacement), metadata={"nvflare_model_id": "replacement"})
    link_file = artifacts._link_regular

    def replace_after_link(*args):
        link_file(*args)
        os.replace(replacement, source)

    monkeypatch.setattr(artifacts, "_link_regular", replace_after_link)
    store.write_input(identity, Shareable({"w": ref}))
    assert os.stat(source).st_ino != os.stat(directory / "input.T0.safetensors").st_ino
    assert torch.equal(store.read_input(identity)["w"], torch.ones(3))


def test_mapped_result_edits_upload_after_artifact_names_are_removed(payload_store):
    store, identity, directory = payload_store
    store.commit_result(identity, Shareable({"w": torch.arange(6.0)}))
    result, completion = store.read_result(identity)
    result["w"].add_(4)  # A result callback's private mapped changes must be transmitted.
    assert torch.equal(store.read_result(identity)[0]["w"], torch.arange(6.0))
    sender = TensorDownloadable({"w": result["w"]}, 1024 * 1024)
    try:
        (directory / ".result.T9.safetensors.interrupted").write_bytes(b"partial")
        store.release_payloads(identity)
        store.release_payloads(identity)
        assert not list(directory.glob("result.T*.safetensors"))
        assert torch.equal(load(sender.produce_item(0))["w"], torch.arange(6.0) + 4)
    finally:
        sender.release()


@pytest.mark.parametrize("dtype,shape", [(torch.bfloat16, (3, 7)), (torch.int64, ()), (torch.float32, (0, 4))])
def test_owned_result_files_upload_without_tensor_reconstruction(payload_store, monkeypatch, dtype, shape):
    from nvflare.app_common.widgets.job_stats_reporter import _estimate_size_bytes

    store, identity, directory = payload_store
    expected = torch.ones(shape, dtype=dtype)
    store.commit_result(identity, Shareable({"nested": [{"w": expected}], "epoch": 2}))
    lazy_store = FileTaskArtifactStore(store.root_dir, lazy_result_tensors=True)
    result, _ = lazy_store.read_result(identity)
    ref = result["nested"][0]["w"]
    assert isinstance(ref, _TensorFileRef)
    assert ref.nbytes == expected.numel() * expected.element_size()
    assert _estimate_size_bytes(ref) == _estimate_size_bytes(expected)
    assert result["epoch"] == 2
    pinned = Path(ref._path)
    assert os.stat(pinned).st_ino == os.stat(directory / "result.T0.safetensors").st_ino
    copied = copy.deepcopy(result)

    def no_tensor(*args, **kwargs):
        pytest.fail("upload must read artifact bytes, without tensor reconstruction or serialization")

    monkeypatch.setattr(_TensorFileRef, "materialize", no_tensor)
    monkeypatch.setattr("nvflare.app_opt.pt.tensor_downloader.save_tensors", no_tensor)
    # The FOBS item ID can differ from the key originally stored in the file.
    sender = TensorDownloadable({"new-wire-id-λ": ref}, 1024)
    assert sender.cache is None
    sender.prefetch_item(0)
    assert not sender._prefetch_futures
    store.release_payloads(identity)
    store.remove_attempt(identity)
    assert not list(directory.glob("result.T*.safetensors"))
    del result, ref
    for _ in range(2):  # A retry still reads the same inode after its name is gone.
        assert torch.equal(load(sender.produce_item(0))["new-wire-id-λ"], expected)
    sender.release()
    assert pinned.exists()  # A payload copy retains its independent ownership.
    del copied
    gc.collect()
    assert not pinned.exists()
    assert not pinned.parent.exists()


def test_lazy_result_copy_fallback_preserves_owned_bytes(payload_store, monkeypatch, caplog):
    store, identity, directory = payload_store
    expected = torch.arange(10)
    store.commit_result(identity, Shareable({"w": expected}))

    def no_links(*args, **kwargs):
        raise OSError(errno.EOPNOTSUPP, "test filesystem cannot link")

    monkeypatch.setattr(artifacts, "_link_regular", no_links)
    result, _ = FileTaskArtifactStore(store.root_dir, lazy_result_tensors=True).read_result(identity)
    ref = result["w"]
    assert "Cannot hard-link task upload tensor result.T0.safetensors" in caplog.text
    assert "extra temporary disk space" in caplog.text
    assert "test filesystem cannot link" in caplog.text
    assert os.stat(ref._path).st_ino != os.stat(directory / "result.T0.safetensors").st_ino
    store.remove_attempt(identity)
    assert torch.equal(load(ref.serialize("wire"))["wire"], expected)


def test_previous_cj_upload_cleanup_preserves_current_readers_and_unrelated_files(payload_store):
    store, identity, _ = payload_store
    store.commit_result(identity, Shareable({"w": torch.arange(4)}))
    lazy_store = FileTaskArtifactStore(store.root_dir, lazy_result_tensors=True)
    result, _ = lazy_store.read_result(identity)
    pinned = Path(result["w"]._path)
    old = Path(store.root_dir) / (".tensor-upload-" + "0" * 32 + "-deadbeef")
    legacy = Path(store.root_dir) / ".tensor-upload-abcdefgh"
    unrelated = Path(store.root_dir) / ".tensor-upload-not-a-framework-pin"
    for directory in (old, legacy, unrelated):
        directory.mkdir()
        (directory / "keep").write_bytes(b"owned bytes")
    other = TaskAttemptIdentity("job", "site", "other", "train", ".tensor-upload-" + "1" * 32 + "-ijklmnop")
    other_dir = Path(store.create_attempt(other))
    lazy_store.cleanup_orphaned_uploads()
    lazy_store.cleanup_orphaned_uploads()
    assert not old.exists() and legacy.exists()
    assert (unrelated / "keep").read_bytes() == b"owned bytes"
    assert (other_dir / "identity.json").exists()
    assert pinned.exists()
    assert torch.equal(load(result["w"].serialize("wire"))["wire"], torch.arange(4))


def test_clock_correction_preserves_current_upload_owner_and_reader(payload_store, monkeypatch):
    import psutil

    store, identity, _ = payload_store
    expected = torch.arange(4)
    store.commit_result(identity, Shareable({"w": expected}))
    lazy_store = FileTaskArtifactStore(store.root_dir, lazy_result_tensors=True)
    result, _ = lazy_store.read_result(identity)
    pinned = Path(result["w"]._path)
    prefix = artifacts._upload_owner_prefix()
    creation_time = psutil.Process.create_time
    monkeypatch.setattr(psutil.Process, "create_time", lambda process: creation_time(process) + 1.0)
    assert artifacts._upload_owner_prefix() == prefix
    lazy_store.cleanup_orphaned_uploads()
    assert pinned.exists()
    assert torch.equal(load(result["w"].serialize("wire"))["wire"], expected)


@pytest.mark.parametrize("entry_type", ["symlink", "file"])
@pytest.mark.parametrize("current_generation", [False, True])
def test_upload_cleanup_refuses_invalid_entries(payload_store, tmp_path, entry_type, current_generation):
    store, _, _ = payload_store
    target = tmp_path / "unrelated"
    target.mkdir()
    (target / "keep").write_bytes(b"keep")
    prefix = artifacts._upload_owner_prefix() if current_generation else ".tensor-upload-" + "0" * 32 + "-"
    entry = Path(store.root_dir) / (prefix + "abcdefgh")
    if entry_type == "symlink":
        entry.symlink_to(target, target_is_directory=True)
    else:
        entry.write_bytes(b"not a directory")
    with pytest.raises(ValueError, match="invalid task upload directory"):
        store.cleanup_orphaned_uploads()
    assert (target / "keep").read_bytes() == b"keep"


def test_lazy_results_preserve_eager_worker_input_and_native_serialization(payload_store):
    store, identity, _ = payload_store
    expected = torch.arange(7)
    store.write_input(identity, Shareable({"w": expected}))
    store.commit_result(identity, Shareable({"w": expected}))
    lazy_store = FileTaskArtifactStore(store.root_dir, lazy_result_tensors=True)
    assert torch.equal(lazy_store.read_input(identity)["w"], expected)
    result, _ = lazy_store.read_result(identity)
    assert torch.equal(fobs.loads(fobs.dumps(result, fobs_ctx={"native": True}))["w"], expected)


@pytest.mark.parametrize("error_number", [errno.EACCES, errno.EIO, errno.ESTALE])
def test_orphan_removal_failure_warns_and_preserves_result_reads(payload_store, monkeypatch, caplog, error_number):
    store, identity, _ = payload_store
    expected = torch.arange(4)
    store.commit_result(identity, Shareable({"w": expected}))
    orphan = Path(store.root_dir) / (".tensor-upload-" + "0" * 32 + "-abcdefgh")
    removable = Path(store.root_dir) / (".tensor-upload-" + "0" * 32 + "-ijklmnop")
    for directory in (orphan, removable):
        directory.mkdir()
        (directory / "data").write_bytes(b"orphan")
    rmtree = artifacts.shutil.rmtree

    def fail_one(path, *args, **kwargs):
        if Path(path) == orphan:
            raise OSError(error_number, "orphan storage failure")
        return rmtree(path, *args, **kwargs)

    monkeypatch.setattr(artifacts.shutil, "rmtree", fail_one)
    store.cleanup_orphaned_uploads()
    assert orphan.exists() and not removable.exists()
    assert str(orphan) in caplog.text and "orphan storage failure" in caplog.text
    assert torch.equal(store.read_result(identity)[0]["w"], expected)


@pytest.mark.parametrize("operation", ["open", "list", "sync"])
def test_orphan_scan_storage_failure_is_nonfatal(payload_store, monkeypatch, caplog, operation):
    store, _, _ = payload_store

    def fail(*args, **kwargs):
        raise OSError(errno.EIO, "cleanup storage failure")

    if operation == "open":
        monkeypatch.setattr(artifacts, "_open_directory", fail)
    else:
        monkeypatch.setattr(artifacts.os, "listdir" if operation == "list" else "fsync", fail)
    store.cleanup_orphaned_uploads()
    assert "Could not reconcile task upload directories" in caplog.text
    assert "cleanup storage failure" in caplog.text


def test_upload_pin_does_not_require_directory_sync(payload_store, monkeypatch):
    store, identity, _ = payload_store
    expected = torch.arange(4)
    store.commit_result(identity, Shareable({"w": expected}))

    def no_sync(*args):
        raise OSError(errno.EIO, "directory sync unavailable")

    monkeypatch.setattr(artifacts.os, "fsync", no_sync)
    result, _ = FileTaskArtifactStore(store.root_dir, lazy_result_tensors=True).read_result(identity)
    assert torch.equal(result["w"].materialize(), expected)


def test_upload_serialization_uses_one_tensor_sized_buffer(payload_store):
    store, identity, _ = payload_store
    expected = torch.arange(2 * 1024 * 1024, dtype=torch.float32)
    store.commit_result(identity, Shareable({"w": expected}))
    result, _ = FileTaskArtifactStore(store.root_dir, lazy_result_tensors=True).read_result(identity)
    tracemalloc.start()
    try:
        data = result["w"].serialize("wire")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert isinstance(data, bytes)
    assert peak < expected.nbytes * 1.25 + 64 * 1024
    assert torch.equal(load(data)["wire"], expected)


def test_upload_serialization_handles_partial_reads(payload_store, monkeypatch):
    from nvflare.app_opt.pt import tensor_file_ref

    store, identity, _ = payload_store
    expected = torch.arange(128)
    store.commit_result(identity, Shareable({"w": expected}))
    result, _ = FileTaskArtifactStore(store.root_dir, lazy_result_tensors=True).read_result(identity)
    reads = []

    class PartialReader(io.BufferedReader):
        def readinto(self, buffer):
            with memoryview(buffer)[:13] as part:
                count = super().readinto(part)
            reads.append(count)
            return count

    monkeypatch.setattr(tensor_file_ref, "open", lambda path, mode: PartialReader(io.FileIO(path, mode)), raising=False)
    assert torch.equal(load(result["w"].serialize("wire"))["wire"], expected)
    assert len(reads) > 1 and sum(reads) == expected.nbytes


def test_lazy_result_rejects_corruption_and_pins_original_inode(payload_store):
    store, identity, directory = payload_store
    expected = torch.arange(5)
    store.commit_result(identity, Shareable({"w": expected}))
    lazy_store = FileTaskArtifactStore(store.root_dir, lazy_result_tensors=True)
    result, _ = lazy_store.read_result(identity)
    path = directory / "result.T0.safetensors"
    replacement = directory / "replacement.safetensors"
    save_file({"T0": expected + 10}, str(replacement))
    os.replace(replacement, path)
    assert torch.equal(load(result["w"].serialize("wire"))["wire"], expected)
    with pytest.raises(ValueError, match="checksum"):
        lazy_store.read_result(identity)


def test_failed_lazy_decode_discards_partial_upload_links(payload_store):
    store, identity, directory = payload_store
    store.commit_result(identity, Shareable({"w": [torch.ones(4), torch.ones(4)]}))
    path = directory / "result.T1.safetensors"
    value = bytearray(path.read_bytes())
    value[-1] ^= 1
    path.write_bytes(value)
    with pytest.raises(ValueError, match="checksum"):
        FileTaskArtifactStore(store.root_dir, lazy_result_tensors=True).read_result(identity)
    assert not list(Path(store.root_dir).glob(".tensor-upload-*"))


def test_lazy_result_rejects_truncation_during_upload(payload_store):
    store, identity, directory = payload_store
    store.commit_result(identity, Shareable({"w": torch.arange(5)}))
    lazy_store = FileTaskArtifactStore(store.root_dir, lazy_result_tensors=True)
    result, _ = lazy_store.read_result(identity)
    with (directory / "result.T0.safetensors").open("r+b") as stream:
        stream.truncate(8)
    with pytest.raises(ValueError, match="truncated"):
        result["w"].serialize("wire")


@pytest.mark.parametrize("corruption", ["tensor", "record"])
def test_corrupt_payload_is_rejected_before_reaching_the_caller(payload_store, corruption):
    store, identity, directory = payload_store
    reference = store.stage_result(identity, Shareable({"w": torch.ones(4)}))
    path = directory / ("result.T0.safetensors" if corruption == "tensor" else "result.fobs")
    value = bytearray(path.read_bytes())
    value[-1] ^= 1
    path.write_bytes(value)
    if corruption == "record":
        with pytest.raises(ValueError, match="checksum"):
            store.commit_staged_result(identity, reference)
        assert not (directory / "completion.json").exists()
    else:
        # The worker checks its small record; tensor bytes are checked by the reader.
        store.commit_staged_result(identity, reference)
        with pytest.raises(ValueError, match="checksum"):
            store.read_result(identity)


@pytest.mark.parametrize("tensor_count", [1, 3])
def test_limit_counts_fobs_record_and_tensor_files(payload_store, tensor_count):
    store, identity, directory = payload_store
    payload = Shareable({"w": [torch.full((4096,), float(i)) for i in range(tensor_count)]})
    reference = store.write_input(identity, payload)
    tensor_sizes = [path.stat().st_size for path in directory.glob("input.T*.safetensors")]
    limited = FileTaskArtifactStore(store.root_dir, max_payload_bytes=min(tensor_sizes) - 1)
    with pytest.raises(ValueError, match="too large"):
        limited.read_input(identity)
    total_size = reference.size + sum(tensor_sizes)
    limited = FileTaskArtifactStore(store.root_dir, max_payload_bytes=total_size)
    restored = limited.read_input(identity)
    assert all(torch.equal(actual, expected) for actual, expected in zip(restored["w"], payload["w"]))
    limited = FileTaskArtifactStore(store.root_dir, max_payload_bytes=total_size - 1)
    with pytest.raises(ValueError, match="too large"):
        limited.read_input(identity)
    other = TaskAttemptIdentity("job", "site", "other-task", "train", "other-attempt")
    limited.create_attempt(other)
    with pytest.raises(ValueError, match="too large"):
        limited.write_input(other, payload)
    assert not Path(limited.attempt_dir(other), "input.json").exists()


@pytest.mark.parametrize("file", ["../outside.safetensors", "input.T0.safetensors"])
def test_tensor_descriptor_cannot_escape_its_payload(payload_store, file):
    store, identity, directory = payload_store
    reference = store.stage_result(identity, Shareable({"w": torch.ones(4)}))
    source = artifacts._TensorFileSource(str(directory), reference, None)
    with pytest.raises(ValueError, match="invalid tensor artifact descriptor"):
        source.get({"file": file, "key": "T0", "size": 0, "sha256": "0" * 64})


@pytest.mark.parametrize("name", ["result.T0.safetensors", ".result.T0.safetensors.interrupted"])
def test_worker_claim_fences_orphaned_tensor_artifacts(payload_store, name):
    store, identity, directory = payload_store
    (directory / name).write_bytes(b"orphan")
    with pytest.raises(FileExistsError, match="worker artifacts"):
        store.claim_worker(identity)


def test_tensor_cleanup_refuses_symlinks(payload_store, tmp_path):
    store, identity, directory = payload_store
    target = tmp_path / "unrelated"
    target.write_bytes(b"keep")
    (directory / ".result.T0.safetensors.interrupted").write_bytes(b"partial")
    (directory / "result.T1.safetensors").symlink_to(target)
    with pytest.raises(ValueError, match="invalid attempt artifact"):
        store.release_payloads(identity)
    assert target.read_bytes() == b"keep"
