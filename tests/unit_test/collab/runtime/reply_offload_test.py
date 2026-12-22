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
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import load

from nvflare.apis.signal import Signal
from nvflare.app_opt.pt import tensor_downloader
from nvflare.app_opt.pt.decomposers import TensorDecomposer
from nvflare.app_opt.pt.tensor_downloader import TensorDownloadable
from nvflare.collab.api.app import ClientApp
from nvflare.collab.api.call_opt import CallOption
from nvflare.collab.api.constants import FL_CONTEXT_PROP
from nvflare.collab.api.exceptions import CollabCallError
from nvflare.collab.api.group_call_context import ResultQueue
from nvflare.collab.api.proxy import Proxy
from nvflare.collab.api.proxy_list import ProxyList
from nvflare.collab.runtime.cell_dispatcher import CellDispatcher
from nvflare.collab.runtime.defs import MSG_CHANNEL, MSG_TOPIC, CallReplyKey, ObjectCallKey
from nvflare.collab.runtime.reply_offload import receive_offloaded_reply, validate_offloaded_reply
from nvflare.fuel.f3.cellnet import cell as cell_module
from nvflare.fuel.f3.cellnet.cell import Cell
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, ReturnCode
from nvflare.fuel.f3.cellnet.utils import decode_payload, encode_payload, new_cell_message
from nvflare.fuel.f3.streaming.stream_const import StreamHeaderKey
from nvflare.fuel.utils import fobs
from nvflare.fuel.utils.memory_utils import cleanup_memory
from nvflare.fuel.utils.waiter_utils import WaiterRC
from tests.timing_utils import WAIT_TIMEOUT


def training_reply(weight):
    return {
        "weights": OrderedDict(weight=weight),
        "control_delta": {"weight": [weight + 1, (True, None)]},
        "num_steps": 3,
    }


class _BlobBoundary:
    """Match real Cell pending replies and run FOBS with an in-process chunk source."""

    send_request = Cell._send_request
    _send_one_request = Cell._send_one_request
    _encode_message = Cell._encode_message
    _get_result = Cell._get_result
    _process_reply = Cell._process_reply

    def __init__(self):
        self.logger = Mock()
        self.requests_dict = {}
        self.decode_pass_through_channels = set()
        self.decode_pass_through_topics = set()
        self.downloads = {}
        self.sent = []
        self.reply = self._train
        self.deliver = True
        self.reply_native = False
        self.last_reply = None
        self.after_chunk = None

    def _train(self, request):
        kwargs = request.payload[ObjectCallKey.KWARGS]
        assert isinstance(kwargs["weights"], torch.Tensor)
        assert kwargs["enable_tensor_disk_offload"] == "method argument"
        return new_cell_message({}, {CallReplyKey.RESULT: training_reply(kwargs["weights"])})

    def get_fqcn(self):
        return "site-1.job"

    def get_fobs_context(self, props=None):
        # Encode request tensors in-band in the fake transport. Reply encoding
        # and secondary tensor downloads below still use real FOBS references.
        return {"native": True, fobs.FOBSContextKey.CELL: self, **(props or {})}

    @staticmethod
    def _future_wait(future, timeout, abort_signal):
        return True

    def send_blob(self, *, message, target, **kwargs):
        self.sent.append(target)
        decode_payload(message, StreamHeaderKey.PAYLOAD_ENCODING)
        reply = self.reply(message)
        reply.set_header(StreamHeaderKey.STREAM_REQ_ID, message.get_header(StreamHeaderKey.STREAM_REQ_ID))
        origin = SimpleNamespace(get_fqcn=lambda: target)
        encode_payload(
            reply,
            StreamHeaderKey.PAYLOAD_ENCODING,
            {fobs.FOBSContextKey.CELL: origin, "native": self.reply_native},
        )
        self.last_reply = SimpleNamespace(headers=reply.headers, result=lambda: reply.payload, error=None)
        if self.deliver:
            self._process_reply(self.last_reply)
        return SimpleNamespace(error=None)

    def download(self, *, consumer, ref_id, abort_signal, **kwargs):
        source = self.downloads.pop(ref_id)
        try:
            for index in range(source.get_item_count()):
                chunk = source.produce_item(index)
                consumer.result = consumer.consume_items([chunk], consumer.result)
                if self.after_chunk:
                    self.after_chunk(consumer)
                if abort_signal and abort_signal.triggered:
                    consumer.download_failed(ref_id, "cancelled during tensor download")
                    break
        finally:
            source.release()


@pytest.fixture
def runtime(isolated_fobs, monkeypatch, tmp_path):
    cell = _BlobBoundary()

    def add_object(obj, ref_id):
        cell.downloads[ref_id] = obj

    fobs.register(TensorDecomposer)
    monkeypatch.setattr(
        TensorDecomposer, "_create_downloader", lambda *args, **kwargs: SimpleNamespace(add_object=add_object)
    )
    monkeypatch.setattr(tensor_downloader, "download_object", cell.download)
    # Observe private roots without touching the host's shared scratch.
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))

    app = ClientApp(object())
    app.name = "site-1"
    app._abort_signal = Signal()
    app.set_prop(FL_CONTEXT_PROP, SimpleNamespace(get_job_id=lambda: "job"))

    with ThreadPoolExecutor(max_workers=4) as outbound:
        cell.outbound = outbound

        def proxy(site):
            dispatcher = CellDispatcher(None, None, app.name, cell, f"{site}.job", app._abort_signal, outbound)
            return Proxy(app, site, site, dispatcher, {"train": ["weights", "enable_tensor_disk_offload"]})

        try:
            yield app, cell, proxy
        finally:
            app._abort_signal.trigger("fixture teardown")
            app._close_delivery()
    for download in cell.downloads.values():
        download.release()


def train(proxy):
    return proxy.train(torch.tensor([3.0, 4.0]), enable_tensor_disk_offload="method argument")


def test_named_direct_and_group_replies_can_be_replayed(runtime, tmp_path):
    app, cell, proxy = runtime
    site = proxy("site-2")
    trainer = Proxy(app, "site-2.trainer", "site-2.trainer", site.backend, site.target_interface)
    site.add_child("trainer", trainer)
    with app.new_context("site-1", "site-2"):
        reply = train(site(target="trainer", enable_tensor_disk_offload=True))
        assert reply["weights"]["weight"].materialize().tolist() == [3.0, 4.0]
        assert isinstance(reply["weights"], OrderedDict)
        assert reply["control_delta"]["weight"][1] == (True, None)
        assert reply["num_steps"] == 3
        del reply

        results = train(ProxyList([site, proxy("site-3")])(enable_tensor_disk_offload=True))
        assert not results.failures
        for _ in range(2):
            assert {name: row["weights"]["weight"].materialize().tolist() for name, row in results} == {
                "site-2": [3.0, 4.0],
                "site-3": [3.0, 4.0],
            }
        roots = {Path(row["weights"]["weight"].file_path).parents[1] for _, row in results}
        assert len(roots) == 2
    cell.outbound.shutdown(wait=True)
    del results
    assert not list(tmp_path.iterdir())
    assert not cell.requests_dict


def test_disabled_and_nested_calls_remain_eager_during_offload(runtime, monkeypatch, tmp_path):
    app, cell, proxy = runtime
    site = proxy("site-2")
    group = ProxyList([site])
    written = Event()
    release = Event()
    settled = Event()
    seen = []

    original_append = ResultQueue.append
    original_append_failure = ResultQueue.append_failure

    def append(queue, item, is_whole=True):
        result = original_append(queue, item, is_whole)
        if queue._items is None:
            settled.set()
        return result

    def append_failure(queue, site, error):
        result = original_append_failure(queue, site, error)
        if queue._items is None:
            settled.set()
        return result

    monkeypatch.setattr(ResultQueue, "append", append)
    monkeypatch.setattr(ResultQueue, "append_failure", append_failure)

    def stall_disk(consumer):
        if isinstance(consumer, tensor_downloader.DiskTensorConsumer):
            written.set()
            release.wait()

    def callback(gcc, reply, label):
        ref = reply["control_delta"]["weight"][0]
        seen.append((label, Path(ref.file_path).is_file(), ref.materialize().tolist()))
        eager = train(site(enable_tensor_disk_offload=False))
        assert isinstance(eager["weights"]["weight"], torch.Tensor)
        return reply

    cell.after_chunk = stall_disk
    with app.new_context("site-1", "site-2"):
        output = train(group(blocking=False, enable_tensor_disk_offload=True, process_resp_cb=callback, label="kept"))
        try:
            assert written.wait(WAIT_TIMEOUT)
            files = list(tmp_path.rglob("*.safetensors"))
            cleanup_memory()
            assert files and all(path.is_file() for path in files)
            eager = train(site)
            assert isinstance(eager["weights"]["weight"], torch.Tensor)
            assert not cell.get_fobs_context().get(fobs.FOBSContextKey.TENSOR_DISK_OFFLOAD)
            assert not seen
        finally:
            release.set()

        assert settled.wait(WAIT_TIMEOUT)
        cell.outbound.shutdown(wait=True)
        assert not output.failures
        name, reply = next(output)
        assert name == "site-2"
        assert seen == [("kept", True, [4.0, 5.0])]
        assert reply["num_steps"] == 3
        del reply
        assert list(output) == []
        assert not output.failures
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("retain, close_delivery", [(False, False), (True, False), (False, True)])
def test_callback_error_or_cancel_preserves_only_live_readers(runtime, tmp_path, retain, close_delivery):
    app, cell, proxy = runtime
    retained = []
    paths = []

    def callback(gcc, reply):
        ref = reply["control_delta"]["weight"][0]
        paths.extend((Path(ref.file_path), Path(reply["weights"]["weight"].file_path)))
        assert all(path.is_file() for path in paths)
        if retain:
            retained.append(ref)
        raise RuntimeError("callback failed")

    with ThreadPoolExecutor(max_workers=1) as delivery:
        app._delivery_executor = delivery
        if close_delivery:
            app._close_delivery()
        with app.new_context("site-1", "site-2"):
            results = train(ProxyList([proxy("site-2")])(enable_tensor_disk_offload=True, process_resp_cb=callback))
    cell.outbound.shutdown(wait=True)
    assert list(results) == []
    assert results.failures["site-2"].cause_type == ("CancelledError" if close_delivery else "RuntimeError")
    if close_delivery:
        assert not paths
    if retain:
        assert all(path.is_file() for path in paths)
        assert retained[0].materialize().tolist() == [4.0, 5.0]
        retained.clear()
    assert not list(tmp_path.iterdir())


def test_incompatible_group_is_rejected_before_first_dispatch(runtime):
    app, cell, proxy = runtime
    remote = proxy("site-2")
    with app.new_context("site-1", "site-2"):
        group = ProxyList([remote, proxy("site-1")])
        with pytest.raises(ValueError, match="another site"):
            train(group(enable_tensor_disk_offload=True))
        for target in (remote, group):
            with pytest.raises(TypeError, match="must be a bool"):
                target(enable_tensor_disk_offload=1)
            with pytest.raises(ValueError, match="expect_result"):
                target(expect_result=False, enable_tensor_disk_offload=True)
        cell.decode_pass_through_topics.add((MSG_CHANNEL, MSG_TOPIC))
        with pytest.raises(ValueError, match="final reply receiver"):
            train(ProxyList([remote])(enable_tensor_disk_offload=True))
    assert not cell.sent


def test_timeout_and_late_reply_do_not_touch_next_receipt(runtime, monkeypatch, tmp_path):
    app, cell, proxy = runtime
    site = proxy("site-2")
    original_wait = cell_module.conditional_wait

    def wait(event, *args, **kwargs):
        return original_wait(event, *args, **kwargs) if event.is_set() else WaiterRC.TIMEOUT

    monkeypatch.setattr(cell_module, "conditional_wait", wait)
    cell.deliver = False
    with app.new_context("site-1", "site-2"):
        with pytest.raises(CollabCallError) as error:
            train(site(enable_tensor_disk_offload=True))
        assert error.value.cause_type == "TimeoutError"
        assert not cell.requests_dict
        assert not list(tmp_path.iterdir())
        late = cell.last_reply
        cell.deliver = True
        cell._process_reply(late)
        result = train(site(enable_tensor_disk_offload=True))
        assert result["weights"]["weight"].materialize().tolist() == [3.0, 4.0]
        del result
    assert not cell.requests_dict
    assert not list(tmp_path.iterdir())


def test_remote_failure_is_reported_without_reply_validation(runtime, tmp_path):
    app, cell, proxy = runtime
    cell.reply = lambda request: new_cell_message(
        {MessageHeaderKey.RETURN_CODE: ReturnCode.PROCESS_EXCEPTION},
        {
            CallReplyKey.ERROR: "training failed",
            CallReplyKey.ERROR_TYPE: "ValueError",
            CallReplyKey.ERROR_TRACEBACK: "remote traceback",
        },
    )
    with app.new_context("site-1", "site-2"):
        calls = train(ProxyList([proxy("site-2")])(enable_tensor_disk_offload=True))
    error = calls.failures["site-2"]
    assert (error.cause, error.cause_type, error.remote_traceback) == (
        "training failed",
        "ValueError",
        "remote traceback",
    )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure", ["write", "abort"])
def test_incomplete_download_reclaims_files(runtime, monkeypatch, tmp_path, failure):
    app, cell, proxy = runtime
    paths = []

    def fail_after_partial_write(consumer):
        chunks = list(Path(consumer._temp_dir).iterdir())
        assert chunks and chunks[0].stat().st_size > 0
        paths.extend(chunks)
        if failure == "abort":
            app._abort_signal.trigger("abort after first chunk")
        else:
            monkeypatch.setattr(tensor_downloader, "open", Mock(side_effect=OSError("disk full")), raising=False)

    cell.after_chunk = fail_after_partial_write
    # Drive the backend directly so an early abort from the public waiter
    # cannot hide whether the partial disk files are removed.
    backend = proxy("site-2").backend
    expected = (OSError, "disk full") if failure == "write" else (RuntimeError, "failed to download")
    with app.new_context("site-1", "site-2") as ctx, pytest.raises(expected[0], match=expected[1]):
        backend._call_target(
            ctx,
            "site-2",
            CallOption(enable_tensor_disk_offload=True),
            "train",
            (),
            {"weights": torch.tensor([3.0, 4.0]), "enable_tensor_disk_offload": "method argument"},
        )
    assert paths and all(not path.exists() for path in paths)
    assert not list(tmp_path.iterdir())


def test_unsupported_layout_is_rejected_and_outgoing_batch_keeps_its_files(runtime, tmp_path):
    app, cell, proxy = runtime
    site = proxy("site-2")
    with app.new_context("site-1", "site-2"):
        reply = train(site(enable_tensor_disk_offload=True))
    tensor_ref = reply["weights"]["weight"]
    path = Path(tensor_ref.file_path)
    outgoing = TensorDownloadable({"copied": tensor_ref}, max_chunk_size=1024)
    tensor_ref.release()
    del reply, tensor_ref
    cleanup_memory()
    assert path.is_file()
    try:
        with pytest.raises(ValueError, match="unsupported"):
            with receive_offloaded_reply(None, "test", server=False) as other:
                validate_offloaded_reply({"foreign": outgoing.base_obj["copied"]}, other)
        assert load(outgoing.produce_item(0))["copied"].tolist() == [3.0, 4.0]
    finally:
        outgoing.release()
    assert not path.exists()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", ["native", "metadata", "nonstring"])
def test_unsupported_reply_encoding_or_layout_is_a_site_failure(runtime, tmp_path, mode):
    app, cell, proxy = runtime
    if mode == "native":
        cell.reply_native = True
        expected = "requires streamed PyTorch tensors"
    elif mode == "metadata":
        cell.reply = lambda request: new_cell_message({}, {CallReplyKey.RESULT: {"num_steps": 3}})
        expected = "requires at least one streamed PyTorch tensor"
    else:
        cell.reply = lambda request: new_cell_message({}, {CallReplyKey.RESULT: {1: torch.tensor([1])}})
        expected = "requires string dictionary keys"
    callback = Mock()
    with app.new_context("site-1", "site-2"):
        replies = train(ProxyList([proxy("site-2")])(enable_tensor_disk_offload=True, process_resp_cb=callback))
    assert len(replies) == 0
    assert expected in str(replies.failures["site-2"])
    callback.assert_not_called()
    assert not list(tmp_path.iterdir())
