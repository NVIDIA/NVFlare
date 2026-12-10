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

"""Tests for receiver-confirmed completion + retry-aware accounting.

Producer side: a confirm-capable receiver's served EOF/ERROR is PROVISIONAL; the receiver's
confirmation finalizes it (receiver truth wins, first confirm is final, retries overwrite
provisional state). Legacy receivers keep today's producer-served semantics -- both version
skews degrade to the current behavior, and a runtime kill-switch disables the wire behavior
entirely without a code revert.

Receiver side: capability is advertised per request, confirmations are sent fire-and-forget
only toward producers that advertised they consume them, and the receiver truth is decided by
Consumer.download_completed() (finalization), not by the served EOF.
"""

import threading
import time
from unittest.mock import Mock, patch

import pytest

from nvflare.apis.signal import Signal
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, ReturnCode
from nvflare.fuel.f3.cellnet.utils import make_reply
from nvflare.fuel.f3.streaming import download_service as ds_module
from nvflare.fuel.f3.streaming.download_service import (
    Consumer,
    DownloadStatus,
    ProduceRC,
    TransactionDoneStatus,
    _PropKey,
    download_object,
    download_ref_label,
    make_download_grant,
)
from tests.unit_test.fuel.f3.streaming.download_test_utils import MockDownloadable
from tests.unit_test.fuel.f3.streaming.download_test_utils import cancel_request as _cancel_request
from tests.unit_test.fuel.f3.streaming.download_test_utils import confirm_request as _confirm_request
from tests.unit_test.fuel.f3.streaming.download_test_utils import make_service_no_monitor as _make_service
from tests.unit_test.fuel.f3.streaming.download_test_utils import pull_request as _pull_request
from tests.unit_test.fuel.f3.streaming.download_test_utils import pull_to_terminal as _pull_to_terminal
from tests.unit_test.fuel.f3.streaming.download_test_utils import run_monitor_once, serve_nonce


def _new_tx(service, num_receivers=1, timeout=10.0, chunks=1):
    tx_id = service.new_transaction(cell=Mock(), timeout=timeout, num_receivers=num_receivers)
    obj = MockDownloadable([b"chunk"] * chunks)
    rid = service.add_object(tx_id, obj)
    return tx_id, rid, obj


def _ref(service, rid):
    return service._ref_table[rid]


def _await_outcome(waiter, timeout=5.0):
    outcome = waiter.wait(timeout=timeout)
    assert outcome is not None
    return outcome


class TestProducerSide:
    def test_legacy_receiver_finalizes_at_serve(self):
        service = _make_service()
        tx_id, rid, obj = _new_tx(service)
        ref = _ref(service, rid)
        waiter = service.get_transfer_waiter(tx_id)

        reply = _pull_to_terminal(service, rid, "r1", confirm_capable=False)

        assert _PropKey.CONFIRM_EXPECTED not in reply.payload
        assert ref.snapshot_receiver_statuses() == {"r1": DownloadStatus.SUCCESS}
        assert ref.snapshot_pending_confirms() == {}
        # Legacy completion cannot publish its producer outcome from the terminal
        # request callback: doing so could let a one-shot producer stop its Cell before
        # this EOF reply leaves the request path. The monitor is its post-reply backstop.
        assert not waiter.done()
        assert tx_id in service._tx_table
        assert rid in service._ref_table
        assert not obj.released

        run_monitor_once(service, now=time.time())
        outcome = _await_outcome(waiter)
        assert waiter.done()
        assert outcome.completed
        assert tx_id not in service._tx_table
        assert rid not in service._ref_table
        assert obj.released

    def test_confirm_capable_receiver_is_provisional_at_serve(self):
        service = _make_service()
        tx_id, rid, _ = _new_tx(service)

        reply = _pull_to_terminal(service, rid, "r1", confirm_capable=True)

        assert reply.payload.get(_PropKey.CONFIRM_EXPECTED) is True
        ref = _ref(service, rid)
        # served EOF is NOT the receiver's truth yet
        assert ref.snapshot_receiver_statuses() == {}
        assert ref.snapshot_pending_confirms() == {"r1": DownloadStatus.SUCCESS}
        assert not service._tx_table[tx_id].is_finished()

    def test_confirmation_finalizes_and_finishes(self):
        service = _make_service()
        tx_id, rid, obj = _new_tx(service)
        ref = _ref(service, rid)
        waiter = service.get_transfer_waiter(tx_id)
        terminal = _pull_to_terminal(service, rid, "r1", confirm_capable=True)

        reply = service._handle_download(_confirm_request(rid, "r1", DownloadStatus.SUCCESS, serve_nonce(terminal)))

        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
        assert ref.snapshot_receiver_statuses() == {"r1": DownloadStatus.SUCCESS}
        assert ref.snapshot_pending_confirms() == {}
        # Settlement is eager but asynchronous: no 5-second monitor pass is required,
        # and waiting on the receipt also deterministically waits for callbacks/release.
        outcome = _await_outcome(waiter)
        assert waiter.done()
        assert outcome.completed
        assert service.get_transaction_outcome(tx_id).completed
        assert tx_id not in service._tx_table
        assert rid not in service._ref_table
        assert rid in service._finished_refs
        assert obj.released

    @pytest.mark.parametrize("mode", ["normal", "stopped", "inline_wins", "worker_wins"])
    def test_settlement_once_after_submit_failure(self, monkeypatch, mode):
        from nvflare.fuel.f3.streaming.stream_utils import CheckedExecutor

        service = _make_service()
        calls = []
        callback_locks = []
        callback_waits = []
        callback_entered = threading.Event()
        release_callback = threading.Event()
        release_worker = threading.Event()
        worker_entered = threading.Event()

        def record(name):
            calls.append((name, waiter.done()))

        def done(*args):
            record("done")
            # User callbacks may reenter the service: the table lock must be free.
            acquired = service._tx_lock.acquire(timeout=1)
            callback_locks.append(acquired)
            if acquired:
                service._tx_lock.release()
            if mode == "worker_wins" and not callback_entered.is_set():
                callback_entered.set()
                callback_waits.append(release_callback.wait(5))

        tx_id = service.new_transaction(
            cell=Mock(),
            timeout=30.0,
            num_receivers=1,
            transaction_done_cb=done,
            outcome_cb=lambda outcome: record("outcome"),
        )
        obj = MockDownloadable([b"chunk"])
        obj.transaction_done = Mock(side_effect=lambda *args: record("object"))
        obj.release = Mock(side_effect=lambda: record("release"))
        rid = service.add_object(tx_id, obj)
        waiter = service.get_transfer_waiter(tx_id)
        terminal = _pull_to_terminal(service, rid, "r1", confirm_capable=True)
        pool = CheckedExecutor(max_workers=2, thread_name_prefix="settlement_once")
        monkeypatch.setattr(ds_module, "callback_thread_pool", pool)
        real_start = threading.Thread.start
        failures = []

        def fail_start(thread):
            if thread.name.startswith("settlement_once"):
                # The real executor has already published the work item.
                failures.append(pool._work_queue.qsize())
                if mode == "worker_wins":
                    release_worker.set()
                    assert callback_entered.wait(5)
                raise RuntimeError("can't start new thread")
            return real_start(thread)

        def occupy_worker():
            worker_entered.set()
            assert release_worker.wait(5)

        try:
            if mode == "worker_wins":
                pool.submit(occupy_worker)
                assert worker_entered.wait(5)
            elif mode == "stopped":
                pool.shutdown()
            with monkeypatch.context() as fault:
                if mode in ("inline_wins", "worker_wins"):
                    fault.setattr(threading.Thread, "start", fail_start)
                reply = service._handle_download(
                    _confirm_request(rid, "r1", DownloadStatus.SUCCESS, serve_nonce(terminal))
                )
            assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
            if mode == "worker_wins":
                # Fallback must return without waiting for or repeating the callback.
                assert not waiter.done()
                assert tx_id in service._terminating_txs
                assert calls == [("object", False), ("done", False)]
                release_callback.set()
            if mode == "inline_wins":
                assert waiter.done()
                assert pool._work_queue.qsize() == 1
            if mode != "stopped":
                pool.submit(lambda: None).result(timeout=5)
            pool.shutdown()
            outcome = _await_outcome(waiter)
            assert outcome.completed
            assert service.get_transaction_outcome(tx_id) is outcome
            assert calls == [(name, False) for name in ("object", "done", "outcome", "release")]
            assert callback_locks == [True]
            assert callback_waits == ([True] if mode == "worker_wins" else [])
            assert failures == ([1] if mode in ("inline_wins", "worker_wins") else [])
            assert tx_id not in service._terminating_txs
        finally:
            release_worker.set()
            release_callback.set()
            pool.shutdown()
            service.shutdown()

    def test_acquired_receiver_cancellation_fails_and_finishes_source(self):
        service = _make_service()
        tx_id, rid, obj = _new_tx(service, chunks=2)
        waiter = service.get_transfer_waiter(tx_id)

        first_reply = service._handle_download(_pull_request(rid, "r1"))
        cancel_reply = service._handle_download(_cancel_request(rid, "r1"))
        duplicate_reply = service._handle_download(_cancel_request(rid, "r1"))

        assert first_reply.payload.get(_PropKey.CANCEL_CAPABLE) is True
        assert cancel_reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
        assert duplicate_reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
        outcome = _await_outcome(waiter)
        assert not outcome.completed
        assert obj.downloaded_to_one_calls == [("r1", DownloadStatus.FAILED)]
        assert obj.released
        assert tx_id not in service._tx_table
        assert rid not in service._ref_table

    def test_receiver_cancellation_finalizes_untouched_sibling_refs(self):
        service = _make_service()
        tx_id = service.new_transaction(cell=Mock(), timeout=10.0, num_receivers=1)
        first = MockDownloadable([b"first"] * 2)
        second = MockDownloadable([b"second"] * 2)
        first_rid = service.add_object(tx_id, first)
        second_rid = service.add_object(tx_id, second)
        waiter = service.get_transfer_waiter(tx_id)

        service._handle_download(_pull_request(first_rid, "r1"))
        service._handle_download(_cancel_request(first_rid, "r1"))

        outcome = _await_outcome(waiter)
        assert not outcome.completed
        assert first.downloaded_to_one_calls == [("r1", DownloadStatus.FAILED)]
        assert second.downloaded_to_one_calls == [("r1", DownloadStatus.FAILED)]
        assert first.released and second.released
        assert first_rid not in service._ref_table
        assert second_rid not in service._ref_table

    def test_unacquired_receiver_cancellation_cannot_finish_count_only_source(self):
        service = _make_service()
        tx_id, rid, obj = _new_tx(service)

        reply = service._handle_download(_cancel_request(rid, "stranger"))

        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
        assert _ref(service, rid).snapshot_receiver_statuses() == {}
        assert tx_id in service._tx_table
        assert obj.downloaded_to_one_calls == []
        service.delete_transaction(tx_id)

    def test_one_receiver_cancellation_does_not_finish_multi_receiver_source(self):
        service = _make_service()
        tx_id, rid, obj = _new_tx(service, num_receivers=2, chunks=2)
        waiter = service.get_transfer_waiter(tx_id)

        service._handle_download(_pull_request(rid, "r1"))
        service._handle_download(_cancel_request(rid, "r1"))

        assert not waiter.done()
        assert tx_id in service._tx_table
        assert not obj.released

        _pull_to_terminal(service, rid, "r2", confirm_capable=False)
        run_monitor_once(service, now=time.time())

        outcome = _await_outcome(waiter)
        assert not outcome.completed
        assert obj.downloaded_to_one_calls == [
            ("r1", DownloadStatus.FAILED),
            ("r2", DownloadStatus.SUCCESS),
        ]
        assert obj.released

    def test_cancellation_racing_an_inflight_serve_drains_before_source_release(self):
        service = _make_service()
        produce_started = threading.Event()
        release_produce = threading.Event()

        class BlockingDownloadable(MockDownloadable):
            def produce(self, state, requester):
                produce_started.set()
                assert release_produce.wait(2.0)
                return super().produce(state, requester)

        tx_id = service.new_transaction(cell=Mock(), timeout=10.0, num_receivers=1)
        obj = BlockingDownloadable([b"chunk"] * 2)
        rid = service.add_object(tx_id, obj)
        waiter = service.get_transfer_waiter(tx_id)
        pull_replies = []

        pull_thread = threading.Thread(
            target=lambda: pull_replies.append(service._handle_download(_pull_request(rid, "r1")))
        )
        pull_thread.start()
        assert produce_started.wait(2.0)

        service._handle_download(_cancel_request(rid, "r1"))

        assert not obj.released
        release_produce.set()
        pull_thread.join(timeout=2.0)
        assert not pull_thread.is_alive()
        assert pull_replies[0].payload.get(_PropKey.STATUS) == ProduceRC.OK
        outcome = _await_outcome(waiter)
        assert not outcome.completed
        assert obj.downloaded_to_one_calls == [("r1", DownloadStatus.FAILED)]
        assert obj.released

    def test_confirmation_retires_inline_but_settles_off_request_thread(self):
        service = _make_service()
        callback_started = threading.Event()
        release_callback = threading.Event()

        def transaction_done(_tx_id, _status, _objects):
            callback_started.set()
            assert release_callback.wait(5.0)

        tx_id = service.new_transaction(
            cell=Mock(),
            timeout=10.0,
            num_receivers=1,
            transaction_done_cb=transaction_done,
        )
        obj = MockDownloadable([b"chunk"])
        rid = service.add_object(tx_id, obj)
        terminal = _pull_to_terminal(service, rid, "r1", confirm_capable=True)
        waiter = service.get_transfer_waiter(tx_id)
        replies = []

        handler = threading.Thread(
            target=lambda: replies.append(
                service._handle_download(_confirm_request(rid, "r1", DownloadStatus.SUCCESS, serve_nonce(terminal)))
            )
        )
        handler.start()
        try:
            assert callback_started.wait(1.0)
            handler.join(timeout=1.0)

            # Retirement/tombstoning is synchronous, but user callbacks and release are
            # isolated from the Cell handler on the bounded streaming callback pool.
            assert not handler.is_alive()
            assert replies[0].get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
            assert tx_id not in service._tx_table
            assert rid not in service._ref_table
            assert rid in service._finished_refs
            assert not waiter.done()
            assert not obj.released
        finally:
            release_callback.set()
            handler.join(timeout=1.0)

        assert _await_outcome(waiter).completed
        assert obj.released

    def test_receiver_truth_wins_failed_confirm_after_served_eof(self):
        # the motivating case: producer served EOF, but the receiver's finalization failed
        service = _make_service()
        tx_id, rid, _ = _new_tx(service)
        ref = _ref(service, rid)
        waiter = service.get_transfer_waiter(tx_id)
        terminal = _pull_to_terminal(service, rid, "r1", confirm_capable=True)

        service._handle_download(_confirm_request(rid, "r1", DownloadStatus.FAILED, serve_nonce(terminal)))

        assert ref.snapshot_receiver_statuses() == {"r1": DownloadStatus.FAILED}
        # the transaction reaches its receiver count, but the aggregate outcome must fail
        outcome = _await_outcome(waiter)
        assert not outcome.completed
        assert tx_id not in service._tx_table

    def test_retry_overwrites_provisional_and_confirm_wins(self):
        # retry-aware accounting: a served ERROR is provisional; a healed retry (EOF) plus a
        # SUCCESS confirmation must finalize SUCCESS, not stick at first failure
        service = _make_service()
        tx_id, rid, obj = _new_tx(service)
        ref = _ref(service, rid)
        waiter = service.get_transfer_waiter(tx_id)

        # simulate a produce-time failure serve, provisionally recorded
        ref.obj_served("r1", DownloadStatus.FAILED, expect_confirm=True)
        assert ref.snapshot_pending_confirms() == {"r1": DownloadStatus.FAILED}

        # the receiver retries; this time the pull succeeds end-to-end
        terminal = _pull_to_terminal(service, rid, "r1", confirm_capable=True)
        assert ref.snapshot_pending_confirms() == {"r1": DownloadStatus.SUCCESS}

        service._handle_download(_confirm_request(rid, "r1", DownloadStatus.SUCCESS, serve_nonce(terminal)))
        assert ref.snapshot_receiver_statuses() == {"r1": DownloadStatus.SUCCESS}
        assert _await_outcome(waiter).completed

    def test_first_confirm_is_final(self):
        service = _make_service()
        tx_id, rid, _ = _new_tx(service)
        ref = _ref(service, rid)
        waiter = service.get_transfer_waiter(tx_id)
        terminal = _pull_to_terminal(service, rid, "r1", confirm_capable=True)

        service._handle_download(_confirm_request(rid, "r1", DownloadStatus.SUCCESS, serve_nonce(terminal)))
        service._handle_download(_confirm_request(rid, "r1", DownloadStatus.FAILED, serve_nonce(terminal)))

        assert ref.snapshot_receiver_statuses() == {"r1": DownloadStatus.SUCCESS}
        assert _await_outcome(waiter).completed

    def test_late_duplicate_serve_cannot_resurrect_provisional(self):
        service = _make_service()
        tx_id, rid, _ = _new_tx(service)
        ref = _ref(service, rid)
        waiter = service.get_transfer_waiter(tx_id)
        terminal = _pull_to_terminal(service, rid, "r1", confirm_capable=True)
        service._handle_download(_confirm_request(rid, "r1", DownloadStatus.SUCCESS, serve_nonce(terminal)))

        ref.obj_served("r1", DownloadStatus.FAILED, expect_confirm=True)

        assert ref.snapshot_pending_confirms() == {}
        assert ref.snapshot_receiver_statuses() == {"r1": DownloadStatus.SUCCESS}
        assert _await_outcome(waiter).completed

    def test_invalid_confirm_status_is_ignored(self):
        service = _make_service()
        tx_id, rid, _ = _new_tx(service)
        _pull_to_terminal(service, rid, "r1", confirm_capable=True)

        service._handle_download(_confirm_request(rid, "r1", "bogus"))

        ref = _ref(service, rid)
        assert ref.snapshot_receiver_statuses() == {}
        assert ref.snapshot_pending_confirms() == {"r1": DownloadStatus.SUCCESS}

    def test_unsolicited_confirm_cannot_certify(self, caplog):
        # fail-open hole guard: a CONFIRM for a receiver that was never served a terminal
        # reply in this life of the ref must be dropped -- otherwise a stale confirm
        # delayed across a ref_id reuse could certify (or pre-poison) a transfer that never
        # delivered a byte
        service = _make_service()
        tx_id, rid, _ = _new_tx(service)

        service._handle_download(_confirm_request(rid, "r1", DownloadStatus.SUCCESS))

        assert f"dropping unsolicited/stale confirmation from r1 for ref {download_ref_label(rid)}" in caplog.messages
        assert rid not in caplog.text
        ref = _ref(service, rid)
        assert ref.snapshot_receiver_statuses() == {}
        assert not service._tx_table[tx_id].is_finished()
        run_monitor_once(service, now=time.time())
        assert service.get_transaction_outcome(tx_id) is None  # still live, nothing certified

        # the FAILED mirror cannot pre-poison either
        service._handle_download(_confirm_request(rid, "r1", DownloadStatus.FAILED))
        assert ref.snapshot_receiver_statuses() == {}

    def test_tombstoned_ref_replay_does_not_solicit_confirm(self):
        # after cleanup, a confirm-capable receiver retrying a finished ref gets the EOF
        # replay WITHOUT CONFIRM_EXPECTED (no live ref to confirm against), and a stray
        # confirm for the tombstoned rid is dropped OK without disturbing the outcome
        service = _make_service()
        tx_id, rid, _ = _new_tx(service)
        terminal = _pull_to_terminal(service, rid, "r1", confirm_capable=True)
        waiter = service.get_transfer_waiter(tx_id)
        service._handle_download(_confirm_request(rid, "r1", DownloadStatus.SUCCESS, serve_nonce(terminal)))
        assert rid not in service._ref_table

        replay = service._handle_download(_pull_request(rid, "r1", confirm_capable=True, state={"chunk_idx": 1}))
        assert replay.payload.get(_PropKey.STATUS) == ProduceRC.EOF
        assert _PropKey.CONFIRM_EXPECTED not in replay.payload

        reply = service._handle_download(_confirm_request(rid, "r1", DownloadStatus.FAILED))
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
        assert _await_outcome(waiter).completed  # unchanged

    def test_kill_switch_reads_application_conf(self):
        # the switch resolves through the standard application-config source (env var
        # NVFLARE_STREAMING_RECEIVER_CONFIRM_ENABLED / job config), like neighboring vars
        with patch.object(ds_module, "_receiver_confirm_cached", None):
            with patch.object(ds_module.ConfigService, "get_bool_var", return_value=False) as gv:
                assert ds_module._receiver_confirm_enabled() is False
                assert gv.call_args.kwargs.get("conf") == ds_module.SystemConfigs.APPLICATION_CONF

    def test_unexpected_receiver_cannot_complete_declared_identities(self):
        service = _make_service()
        tx_id = service.new_transaction(cell=Mock(), timeout=10.0, num_receivers=0, receiver_ids=("a", "b"))
        obj = MockDownloadable([b"chunk"])
        rid = service.add_object(tx_id, obj)

        _pull_to_terminal(service, rid, "a")
        for request in (
            _pull_request(rid, "x"),
            _confirm_request(rid, "x", DownloadStatus.SUCCESS, "unissued-nonce"),
            _cancel_request(rid, "x"),
        ):
            reply = service._handle_download(request)
            assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.INVALID_REQUEST

        tx = service._tx_table[tx_id]
        waiter = service.get_transfer_waiter(tx_id)
        assert not tx.is_finished(), "count-based completion would wrongly finish here"
        assert not obj.released, "downloaded_to_all/release must not fire without 'b'"

        _pull_to_terminal(service, rid, "b")  # the missing expected receiver arrives
        assert tx.is_finished()
        assert not waiter.done()
        run_monitor_once(service, now=time.time())
        outcome = _await_outcome(waiter)
        assert outcome.completed
        assert outcome.receiver_ids == ("a", "b")

    def test_missing_declared_receiver_fails_outcome_after_timeout(self):
        service = _make_service()
        tx_id = service.new_transaction(
            cell=Mock(), timeout=10.0, num_receivers=0, receiver_ids=("a", "b"), receiver_idle_timeout=5.0
        )
        rid = service.add_object(tx_id, MockDownloadable([b"chunk"]))
        _pull_to_terminal(service, rid, "a")

        run_monitor_once(service, now=time.time() + 30.0)
        outcome = service.get_transaction_outcome(tx_id)
        assert outcome is not None
        assert not outcome.completed, "missing declared receiver 'b' must prevent completion"
        assert not outcome.quorum_met or outcome.min_receivers is None

    def test_stale_confirm_from_previous_ref_life_is_dropped_even_with_new_pending(self):
        # P1 pin (reproduced by review): old life's confirmation must not finalize the NEW
        # life of a reused ref_id even when the new life has its own pending serve for the
        # same receiver -- the per-serve nonce is what tells the lives apart
        service = _make_service()
        download_grant = make_download_grant("R-LIFE")
        tx1 = service.new_transaction(cell=Mock(), timeout=10.0, num_receivers=1, tx_id="TX-LIFE")
        rid = service.add_object(tx1, MockDownloadable([b"chunk"]), ref_id=download_grant)
        old_terminal = _pull_to_terminal(service, rid, "r1", confirm_capable=True)
        old_nonce = serve_nonce(old_terminal)

        # the transfer is retried as a NEW attempt (tx_ids are attempt-scoped, never
        # reused) that re-serves the SAME ref_id -- the real pattern is PASS_THROUGH
        # re-emission, where the ref_id was minted before registration and re-added.
        # First retire the old attempt so the rid can be re-registered.
        service.delete_transaction(tx1)
        tx2 = service.new_transaction(cell=Mock(), timeout=10.0, num_receivers=1, tx_id="TX-LIFE-2")
        rid2 = service.add_object(tx2, MockDownloadable([b"chunk"]), ref_id=download_grant)
        waiter = service.get_transfer_waiter(tx2)
        assert rid2 == rid
        new_terminal = _pull_to_terminal(service, rid, "r1", confirm_capable=True)  # new pending serve exists

        # the OLD life's delayed confirmation arrives: wrong nonce -> dropped
        service._handle_download(_confirm_request(rid, "r1", DownloadStatus.SUCCESS, old_nonce))
        ref = _ref(service, rid)
        assert ref.snapshot_receiver_statuses() == {}
        assert ref.snapshot_pending_confirms() == {"r1": DownloadStatus.SUCCESS}

        # the NEW life's confirmation (correct nonce) finalizes
        service._handle_download(_confirm_request(rid, "r1", DownloadStatus.SUCCESS, serve_nonce(new_terminal)))
        assert ref.snapshot_receiver_statuses() == {"r1": DownloadStatus.SUCCESS}
        assert _await_outcome(waiter).completed

    def test_confirm_message_dispatches_to_confirm_handling_not_pull(self):
        # review-requested pin: a message carrying the CONFIRM key must route to
        # _handle_confirm and never fall through to pull handling -- a fall-through
        # would treat the confirm as an initial pull request (state=None) and
        # re-serve the object from the beginning
        service = _make_service()
        tx1 = service.new_transaction(cell=Mock(), timeout=10.0, num_receivers=1)
        obj = MockDownloadable([b"chunk"])
        rid = service.add_object(tx1, obj, ref_id="R-DISPATCH")

        reply = service._handle_download(_confirm_request(rid, "r1", DownloadStatus.SUCCESS, "bogus-nonce"))

        # confirm-path reply: bare OK, no chunk payload -- and produce() never ran
        assert reply.payload is None or _PropKey.DATA not in (reply.payload or {})
        assert obj.current_chunk == 0
        ref = _ref(service, rid)
        # the unsolicited confirm was dropped by confirm handling (no pending serve)
        assert ref.snapshot_receiver_statuses() == {}
        assert ref.snapshot_pending_confirms() == {}

    def test_late_confirm_for_unknown_ref_is_dropped_ok(self):
        service = _make_service()
        reply = service._handle_download(_confirm_request("R-GONE", "r1", DownloadStatus.SUCCESS))
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK

    def test_unconfirmed_receiver_fails_closed_at_timeout(self):
        # a lost fire-and-forget confirmation must not certify success: at the transaction
        # timeout the unconfirmed receiver has no final status and the outcome fails
        service = _make_service()
        tx_id, rid, _ = _new_tx(service, timeout=10.0)
        _pull_to_terminal(service, rid, "r1", confirm_capable=True)

        tx = service._tx_table[tx_id]
        tx.last_active_time = time.time() - 11.0
        run_monitor_once(service, now=time.time())

        outcome = service.get_transaction_outcome(tx_id)
        assert outcome is not None
        assert not outcome.completed

    def test_kill_switch_off_restores_legacy_semantics(self):
        service = _make_service()
        with patch.object(ds_module, "_receiver_confirm_cached", False):
            tx_id, rid, obj = _new_tx(service)
            ref = _ref(service, rid)
            waiter = service.get_transfer_waiter(tx_id)
            reply = _pull_to_terminal(service, rid, "r1", confirm_capable=True)

            # producer ignores the advertised capability entirely
            assert _PropKey.CONFIRM_EXPECTED not in reply.payload
            assert ref.snapshot_receiver_statuses() == {"r1": DownloadStatus.SUCCESS}
            assert ref.snapshot_pending_confirms() == {}
            assert not waiter.done()
            assert tx_id in service._tx_table
            assert rid in service._ref_table
            assert not obj.released

            run_monitor_once(service, now=time.time())
            outcome = _await_outcome(waiter)
            assert waiter.done()
            assert outcome.completed
            assert tx_id not in service._tx_table
            assert rid not in service._ref_table
            assert obj.released

    def test_mixed_fleet_finishes_on_mixed_semantics(self):
        # one legacy receiver (final at serve) + one confirm-capable receiver (final at confirm)
        service = _make_service()
        tx_id, rid, _ = _new_tx(service, num_receivers=2)
        tx = service._tx_table[tx_id]
        waiter = service.get_transfer_waiter(tx_id)

        _pull_to_terminal(service, rid, "legacy", confirm_capable=False)
        terminal = _pull_to_terminal(service, rid, "modern", confirm_capable=True)
        assert not tx.is_finished()  # modern receiver not confirmed yet

        service._handle_download(_confirm_request(rid, "modern", DownloadStatus.SUCCESS, serve_nonce(terminal)))
        assert tx.is_finished()
        assert _await_outcome(waiter).completed

    def test_last_receiver_confirmation_settles_failed_multi_receiver_outcome(self):
        service = _make_service()
        tx_id, rid, _ = _new_tx(service, num_receivers=2)
        ref = _ref(service, rid)
        waiter = service.get_transfer_waiter(tx_id)
        terminal1 = _pull_to_terminal(service, rid, "r1", confirm_capable=True)
        terminal2 = _pull_to_terminal(service, rid, "r2", confirm_capable=True)

        service._handle_download(_confirm_request(rid, "r1", DownloadStatus.FAILED, serve_nonce(terminal1)))

        assert not waiter.done()
        assert tx_id in service._tx_table
        assert ref.snapshot_receiver_statuses() == {"r1": DownloadStatus.FAILED}

        service._handle_download(_confirm_request(rid, "r2", DownloadStatus.SUCCESS, serve_nonce(terminal2)))

        outcome = _await_outcome(waiter)
        assert waiter.done()
        assert outcome is not None
        assert not outcome.completed
        assert tx_id not in service._tx_table

    def test_racing_final_confirmations_settle_once(self):
        service = _make_service()
        tx_id, rid, obj = _new_tx(service, num_receivers=2)
        terminal1 = _pull_to_terminal(service, rid, "r1", confirm_capable=True)
        terminal2 = _pull_to_terminal(service, rid, "r2", confirm_capable=True)
        waiter = service.get_transfer_waiter(tx_id)
        barrier = threading.Barrier(3, timeout=10)
        replies = []
        errors = []

        def confirm(receiver, terminal):
            try:
                barrier.wait()
                replies.append(
                    service._handle_download(
                        _confirm_request(rid, receiver, DownloadStatus.SUCCESS, serve_nonce(terminal))
                    )
                )
            except BaseException as e:
                errors.append(e)

        threads = [
            threading.Thread(target=confirm, args=("r1", terminal1)),
            threading.Thread(target=confirm, args=("r2", terminal2)),
        ]
        for thread in threads:
            thread.start()
        barrier.wait()
        for thread in threads:
            thread.join(timeout=5.0)

        assert not errors
        assert all(not thread.is_alive() for thread in threads)
        assert len(replies) == 2
        assert all(reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK for reply in replies)
        assert _await_outcome(waiter).completed
        assert tx_id not in service._tx_table
        assert rid not in service._ref_table
        assert obj.released

    def test_delete_wins_before_confirmation_and_late_confirm_does_not_replace_outcome(self):
        service = _make_service()
        tx_id, rid, obj = _new_tx(service)
        terminal = _pull_to_terminal(service, rid, "r1", confirm_capable=True)
        waiter = service.get_transfer_waiter(tx_id)

        service.delete_transaction(tx_id)
        deleted_outcome = waiter.wait(timeout=0)
        reply = service._handle_download(_confirm_request(rid, "r1", DownloadStatus.SUCCESS, serve_nonce(terminal)))

        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
        assert deleted_outcome is not None
        assert deleted_outcome.done_status == TransactionDoneStatus.DELETED
        assert not deleted_outcome.completed
        assert service.get_transaction_outcome(tx_id) == deleted_outcome
        assert obj.released

    def test_last_ref_confirmation_settles_multi_ref_transaction_immediately(self):
        service = _make_service()
        tx_id = service.new_transaction(cell=Mock(), timeout=10.0, num_receivers=1)
        obj1 = MockDownloadable([b"one"])
        obj2 = MockDownloadable([b"two"])
        rid1 = service.add_object(tx_id, obj1)
        rid2 = service.add_object(tx_id, obj2)
        terminal1 = _pull_to_terminal(service, rid1, "r1", confirm_capable=True)
        terminal2 = _pull_to_terminal(service, rid2, "r1", confirm_capable=True)
        waiter = service.get_transfer_waiter(tx_id)

        service._handle_download(_confirm_request(rid1, "r1", DownloadStatus.SUCCESS, serve_nonce(terminal1)))

        assert not waiter.done()
        assert tx_id in service._tx_table
        assert not obj1.released
        assert not obj2.released

        service._handle_download(_confirm_request(rid2, "r1", DownloadStatus.SUCCESS, serve_nonce(terminal2)))

        outcome = _await_outcome(waiter)
        assert waiter.done()
        assert outcome.completed
        assert tx_id not in service._tx_table
        assert obj1.released
        assert obj2.released


class _ScriptedCell:
    """A cell whose send_request returns scripted replies and which records fire_and_forget."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.requests = []
        self.confirms = []
        self.confirm_kwargs = []
        self.callbacks = {}

    def register_request_cb(self, channel, topic, cb):
        self.callbacks[(channel, topic)] = cb

    def send_request(self, channel, target, topic, request, timeout, secure, optional, abort_signal):
        self.requests.append(request.payload)
        if not self._replies:
            raise AssertionError("scripted cell ran out of replies")
        return self._replies.pop(0)

    def fire_and_forget(self, channel, topic, targets, message, secure=False, optional=False):
        self.confirms.append(message.payload)
        self.confirm_kwargs.append({"secure": secure, "optional": optional})


class _RecordingConsumer(Consumer):
    def __init__(self, fail_on_complete=False):
        super().__init__()
        self.consumed = []
        self.completed = False
        self.failed_reason = None
        self._fail_on_complete = fail_on_complete

    def consume(self, ref_id, state, data):
        self.consumed.append(data)
        return state or {}

    def download_completed(self, ref_id):
        if self._fail_on_complete:
            raise RuntimeError("finalization failed")
        self.completed = True

    def download_failed(self, ref_id, reason):
        self.failed_reason = reason


def _ok_reply(body):
    return make_reply(ReturnCode.OK, body=body)


def _chunk_reply(confirm_expected=True, cancel_capable=False):
    body = {_PropKey.STATUS: ProduceRC.OK, _PropKey.STATE: {"seq": 1}, _PropKey.DATA: b"chunk"}
    if confirm_expected:
        body[_PropKey.CONFIRM_EXPECTED] = True
    if cancel_capable:
        body[_PropKey.CANCEL_CAPABLE] = True
    return _ok_reply(body)


def _terminal_reply(status, confirm_expected=True, nonce="n-test"):
    body = {_PropKey.STATUS: status}
    if confirm_expected:
        body[_PropKey.CONFIRM_EXPECTED] = True
        body[_PropKey.CONFIRM_NONCE] = nonce
    return _ok_reply(body)


class TestReceiverSide:
    def test_advertises_capability_and_confirms_success_after_finalization(self):
        cell = _ScriptedCell([_chunk_reply(), _terminal_reply(ProduceRC.EOF)])
        consumer = _RecordingConsumer()

        download_object(from_fqcn="site-1", ref_id="R1", per_request_timeout=5.0, cell=cell, consumer=consumer)

        assert all(req.get(_PropKey.CONFIRM_CAPABLE) is True for req in cell.requests)
        assert consumer.completed
        assert cell.confirms == [
            {_PropKey.REF_ID: "R1", _PropKey.CONFIRM: DownloadStatus.SUCCESS, _PropKey.CONFIRM_NONCE: "n-test"}
        ]

    def test_confirms_failed_when_finalization_raises(self):
        # served EOF but download_completed raises: the producer must learn receiver truth
        cell = _ScriptedCell([_terminal_reply(ProduceRC.EOF)])
        consumer = _RecordingConsumer(fail_on_complete=True)

        with pytest.raises(RuntimeError, match="finalization failed"):
            download_object(from_fqcn="site-1", ref_id="R1", per_request_timeout=5.0, cell=cell, consumer=consumer)

        assert cell.confirms == [
            {_PropKey.REF_ID: "R1", _PropKey.CONFIRM: DownloadStatus.FAILED, _PropKey.CONFIRM_NONCE: "n-test"}
        ]

    def test_confirms_failed_on_producer_error(self):
        cell = _ScriptedCell([_chunk_reply(), _terminal_reply(ProduceRC.ERROR)])
        consumer = _RecordingConsumer()

        download_object(from_fqcn="site-1", ref_id="R1", per_request_timeout=5.0, cell=cell, consumer=consumer)

        assert consumer.failed_reason is not None
        assert cell.confirms == [
            {_PropKey.REF_ID: "R1", _PropKey.CONFIRM: DownloadStatus.FAILED, _PropKey.CONFIRM_NONCE: "n-test"}
        ]

    def test_no_confirm_toward_legacy_producer(self):
        # the producer never advertised CONFIRM_EXPECTED: a new receiver must send nothing extra
        cell = _ScriptedCell(
            [_chunk_reply(confirm_expected=False), _terminal_reply(ProduceRC.EOF, confirm_expected=False)]
        )
        consumer = _RecordingConsumer()

        download_object(from_fqcn="site-1", ref_id="R1", per_request_timeout=5.0, cell=cell, consumer=consumer)

        assert consumer.completed
        assert cell.confirms == []

    def test_abort_notifies_cancel_capable_producer(self):
        abort_signal = Signal()
        cell = _ScriptedCell([_chunk_reply(cancel_capable=True)])

        class AbortAfterChunk(_RecordingConsumer):
            def consume(self, ref_id, state, data):
                new_state = super().consume(ref_id, state, data)
                abort_signal.trigger("job aborted")
                return new_state

        consumer = AbortAfterChunk()

        download_object(
            from_fqcn="site-1",
            ref_id="R1",
            per_request_timeout=5.0,
            cell=cell,
            consumer=consumer,
            abort_signal=abort_signal,
            secure=True,
        )

        assert consumer.failed_reason == "download aborted"
        assert cell.confirms == [{_PropKey.REF_ID: "R1", _PropKey.CANCEL: True}]
        assert cell.confirm_kwargs == [{"secure": True, "optional": False}]

    def test_abort_observed_as_first_reply_returns_still_notifies_producer(self):
        abort_signal = Signal()

        class AbortWithReplyCell(_ScriptedCell):
            def send_request(self, *args, **kwargs):
                reply = super().send_request(*args, **kwargs)
                abort_signal.trigger("job aborted")
                return reply

        cell = AbortWithReplyCell([_chunk_reply(cancel_capable=True)])
        consumer = _RecordingConsumer()

        download_object(
            from_fqcn="site-1",
            ref_id="R1",
            per_request_timeout=5.0,
            cell=cell,
            consumer=consumer,
            abort_signal=abort_signal,
        )

        assert consumer.consumed == []
        assert consumer.failed_reason.startswith("download aborted after")
        assert cell.confirms == [{_PropKey.REF_ID: "R1", _PropKey.CANCEL: True}]

    def test_abort_does_not_send_cancel_to_legacy_producer(self):
        abort_signal = Signal()
        cell = _ScriptedCell([_chunk_reply(cancel_capable=False)])

        class AbortAfterChunk(_RecordingConsumer):
            def consume(self, ref_id, state, data):
                new_state = super().consume(ref_id, state, data)
                abort_signal.trigger("job aborted")
                return new_state

        consumer = AbortAfterChunk()

        download_object(
            from_fqcn="site-1",
            ref_id="R1",
            per_request_timeout=5.0,
            cell=cell,
            consumer=consumer,
            abort_signal=abort_signal,
        )

        assert consumer.failed_reason == "download aborted"
        assert cell.confirms == []

    def test_pipelined_abort_cancels_pending_request_and_notifies_producer(self):
        abort_signal = Signal()
        cell = _ScriptedCell([_chunk_reply(cancel_capable=True)])

        class PendingRequest:
            def __init__(self):
                self.cancelled = False

            def cancel(self):
                self.cancelled = True

        class RecordingExecutor:
            def __init__(self):
                self.pending = PendingRequest()
                self.submissions = []

            def submit(self, fn, *args):
                self.submissions.append((fn, args))
                return self.pending

        class PipelinedAbortAfterChunk(_RecordingConsumer):
            supports_pipelining = True

            def consume(self, ref_id, state, data):
                new_state = super().consume(ref_id, state, data)
                abort_signal.trigger("job aborted")
                return new_state

        executor = RecordingExecutor()
        consumer = PipelinedAbortAfterChunk()

        with patch.object(ds_module, "download_request_thread_pool", executor):
            download_object(
                from_fqcn="site-1",
                ref_id="R1",
                per_request_timeout=5.0,
                cell=cell,
                consumer=consumer,
                abort_signal=abort_signal,
            )

        assert len(executor.submissions) == 1
        assert executor.pending.cancelled
        assert consumer.failed_reason == "download aborted"
        assert cell.confirms == [{_PropKey.REF_ID: "R1", _PropKey.CANCEL: True}]

    def test_source_connection_failure_after_data_notifies_producer_and_fails_consumer(self):
        cell = _ScriptedCell([_chunk_reply(cancel_capable=True), make_reply(ReturnCode.COMM_ERROR)])
        consumer = _RecordingConsumer()

        download_object(from_fqcn="site-1", ref_id="R1", per_request_timeout=5.0, cell=cell, consumer=consumer)

        assert consumer.consumed == [b"chunk"]
        assert "error requesting data" in consumer.failed_reason
        assert cell.confirms == [{_PropKey.REF_ID: "R1", _PropKey.CANCEL: True}]

    def test_consumer_io_failure_notifies_producer(self):
        cell = _ScriptedCell([_chunk_reply(cancel_capable=True)])

        class FailingConsumer(_RecordingConsumer):
            def consume(self, ref_id, state, data):
                raise OSError("ENOSPC")

        consumer = FailingConsumer()

        download_object(from_fqcn="site-1", ref_id="R1", per_request_timeout=5.0, cell=cell, consumer=consumer)

        assert "ENOSPC" in consumer.failed_reason
        assert cell.confirms == [{_PropKey.REF_ID: "R1", _PropKey.CANCEL: True}]

    def test_cancel_delivery_failure_does_not_mask_receiver_cleanup(self):
        abort_signal = Signal()

        class FailingCancelCell(_ScriptedCell):
            def fire_and_forget(self, *args, **kwargs):
                raise RuntimeError("source disappeared")

        class AbortAfterChunk(_RecordingConsumer):
            def consume(self, ref_id, state, data):
                new_state = super().consume(ref_id, state, data)
                abort_signal.trigger("job aborted")
                return new_state

        cell = FailingCancelCell([_chunk_reply(cancel_capable=True)])
        consumer = AbortAfterChunk()

        download_object(
            from_fqcn="site-1",
            ref_id="R1",
            per_request_timeout=5.0,
            cell=cell,
            consumer=consumer,
            abort_signal=abort_signal,
        )

        assert consumer.failed_reason == "download aborted"

    def test_normal_completion_never_sends_cancellation(self):
        cell = _ScriptedCell(
            [
                _chunk_reply(confirm_expected=False, cancel_capable=True),
                _terminal_reply(ProduceRC.EOF, confirm_expected=False),
            ]
        )
        consumer = _RecordingConsumer()

        download_object(from_fqcn="site-1", ref_id="R1", per_request_timeout=5.0, cell=cell, consumer=consumer)

        assert consumer.completed
        assert cell.confirms == []

    def test_confirm_honors_secure_flag(self):
        # P2 pin: the confirmation must ride with the same security posture as the
        # download requests it concludes
        cell = _ScriptedCell([_terminal_reply(ProduceRC.EOF)])
        consumer = _RecordingConsumer()

        download_object(
            from_fqcn="site-1", ref_id="R1", per_request_timeout=5.0, cell=cell, consumer=consumer, secure=True
        )

        assert cell.confirm_kwargs == [{"secure": True, "optional": False}]

    def test_kill_switch_off_receiver_is_fully_legacy(self):
        with patch.object(ds_module, "_receiver_confirm_cached", False):
            cell = _ScriptedCell([_terminal_reply(ProduceRC.EOF, confirm_expected=True)])
            consumer = _RecordingConsumer()

            download_object(from_fqcn="site-1", ref_id="R1", per_request_timeout=5.0, cell=cell, consumer=consumer)

            assert all(_PropKey.CONFIRM_CAPABLE not in req for req in cell.requests)
            assert cell.confirms == []
            assert consumer.completed
