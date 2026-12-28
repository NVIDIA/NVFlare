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

from unittest.mock import MagicMock, patch

import pytest

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import EventScope, FedEventHeader, FLContextKey, ProcessType, ReservedKey, ReturnCode
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey
from nvflare.private.aux_runner import AuxMsgTarget, AuxRunner
from nvflare.private.defs import InternalFLContextKey
from nvflare.widgets.fed_event import ClientFedEventRunner, FedEventRunner, ServerFedEventRunner
from tests.timing_utils import ManualClock


def _make_incoming_event(timestamp, event_id=None, peer_name="site-1"):
    event = Shareable()
    event.set_peer_props({ReservedKey.IDENTITY_NAME: peer_name})
    event.set_header(FedEventHeader.TIMESTAMP, timestamp)
    event.set_header(FedEventHeader.EVENT_TYPE, "fed.test")
    if event_id is not None:
        event.set_header(FedEventHeader.EVENT_ID, event_id)
    return event


def _make_outgoing_context(event):
    fl_ctx = FLContext()
    fl_ctx.set_prop(ReservedKey.IDENTITY_NAME, "site-1", private=True, sticky=False)
    fl_ctx.set_prop(FLContextKey.EVENT_SCOPE, EventScope.FEDERATION, private=True, sticky=False)
    fl_ctx.set_prop(FLContextKey.EVENT_DATA, event, private=True, sticky=False)
    return fl_ctx


def _make_receiver():
    receiver = FedEventRunner()
    receiver.poster = MagicMock()  # prevent _receive from starting the posting thread
    return receiver


@pytest.mark.parametrize(
    "sender, peer, expected, reason",
    [
        (None, "site-1", ReturnCode.BAD_PEER_CONTEXT, "unverified sender"),
        ("", "site-1", ReturnCode.BAD_PEER_CONTEXT, "unverified sender"),
        ("site-2", "site-1", ReturnCode.BAD_PEER_CONTEXT, "peer name mismatch"),
        ("site-2", "forged\nlog entry", ReturnCode.BAD_PEER_CONTEXT, "peer name mismatch"),
        ("SITE-1", "site-1", ReturnCode.BAD_PEER_CONTEXT, "peer name mismatch"),
        ("site-1", None, ReturnCode.MISSING_PEER_CONTEXT, "missing or invalid peer name"),
        ("site-1", ["site-1"], ReturnCode.MISSING_PEER_CONTEXT, "missing or invalid peer name"),
    ],
)
def test_server_rejects_unbound_sender_before_queueing_or_deduplication(sender, peer, expected, reason, caplog):
    receiver = ServerFedEventRunner()
    ctx = FLContext()
    ctx.put(ReservedKey.RUN_NUM, "job-a", private=True, sticky=False)
    ctx.put(InternalFLContextKey.VERIFIED_AUX_CLIENT_NAME, sender, private=True, sticky=False)
    event = _make_incoming_event(1.0, "event-1", peer)
    event.set_header(FedEventHeader.ORIGIN, "forged-origin")

    with patch("nvflare.widgets.fed_event.threading.Thread") as poster:
        reply = receiver._receive("fed.event", event, ctx)

    assert reply.get_return_code() == expected
    poster.assert_not_called()
    assert receiver.in_events == []
    assert receiver.received_event_ids == {}

    (warning,) = [r.getMessage() for r in caplog.records if r.name == receiver.logger.name and r.levelname == "WARNING"]
    assert reason in warning
    assert "job-a" in warning
    assert "forged" not in warning
    if sender:
        assert sender in warning
    if isinstance(peer, str):
        assert peer not in warning


@pytest.mark.parametrize("end_event", [EventType.END_RUN, EventType.SYSTEM_END])
def test_server_counts_rejected_events_per_reason_and_verified_client(end_event, monkeypatch, caplog):
    clock = ManualClock(now=0)
    monkeypatch.setattr("nvflare.widgets.fed_event.time", clock)
    receiver = ServerFedEventRunner()
    receiver.poster = MagicMock()

    def reject(sender, peer):
        ctx = FLContext()
        ctx.put(InternalFLContextKey.VERIFIED_AUX_CLIENT_NAME, sender, private=True, sticky=False)
        event = _make_incoming_event(1.0, peer_name=peer)
        expected = ReturnCode.BAD_PEER_CONTEXT if peer else ReturnCode.MISSING_PEER_CONTEXT
        assert receiver._receive(receiver.topic, event, ctx).get_return_code() == expected

    reject("site-1", "forged")
    reject("site-2", "forged")
    reject("site-1", None)
    reject(None, "forged")
    assert len(caplog.messages) == 4

    clock.advance(59)
    reject("site-1", "another-forged-name")
    reject("site-1", None)
    reject(None, "another-forged-name")
    assert len(caplog.messages) == 4
    clock.advance(1)
    reject("site-1", "forged")
    assert len(caplog.messages) == 5
    assert "suppressed=1" in caplog.messages[-1] and "peer name mismatch" in caplog.messages[-1]

    # Flush only the two counts that have not already been reported.
    receiver.handle_event(end_event, FLContext())
    receiver.handle_event(end_event, FLContext())
    assert len(caplog.messages) == 7
    assert all("suppressed=1" in msg for msg in caplog.messages[-2:])
    assert "forged" not in caplog.text
    assert receiver.in_events == []
    assert receiver.received_event_ids == {}


@pytest.mark.parametrize("event_id", [None, "event-1"])
def test_server_queues_matching_peer_with_transport_origin(event_id):
    receiver = ServerFedEventRunner()
    receiver.poster = MagicMock()
    ctx = FLContext()
    ctx.put(InternalFLContextKey.VERIFIED_AUX_CLIENT_NAME, "site-1", private=True, sticky=False)
    event = _make_incoming_event(1.0, event_id, "site-1")
    event.set_header(FedEventHeader.ORIGIN, "site-2")

    reply = receiver._receive("fed.event", event, ctx)

    assert reply.get_return_code() == ReturnCode.OK
    assert len(receiver.in_events) == 1
    queued = receiver.in_events[0]
    assert queued.get_peer_prop(ReservedKey.IDENTITY_NAME, None) == "site-1"
    assert queued.get_header(FedEventHeader.ORIGIN) == "site-1"


@pytest.mark.parametrize("event", [True, False])
def test_only_client_events_require_server_transit_on_custom_topic(event):
    engine = MagicMock()
    ctx = FLContext()
    ctx.put(ReservedKey.PROCESS_TYPE, ProcessType.CLIENT_JOB, private=True, sticky=False)
    ctx.put(ReservedKey.RUN_NUM, "job-a", private=False, sticky=False)
    payload = _make_incoming_event(1.0) if event else Shareable()

    AuxRunner(engine).send_aux_request([AuxMsgTarget.server_target()], "custom", payload, 0, ctx)

    sent = engine.get_cell.return_value.fire_and_forget.call_args.kwargs
    assert sent["targets"] == ["server.job-a"]
    assert bool(sent["message"].get_header(MessageHeaderKey.SERVER_TRANSIT_REQUIRED)) is event


def test_client_accepts_server_event_without_client_transport_header():
    receiver = ClientFedEventRunner()
    receiver.poster = MagicMock()
    event = _make_incoming_event(1.0, peer_name="project")

    reply = receiver._receive("fed.event", event, FLContext())

    assert reply.get_return_code() == ReturnCode.OK
    assert receiver.in_events == [event]


class TestFedEventRunner:
    def test_outgoing_events_have_unique_event_ids(self):
        runner = FedEventRunner()
        first_event = Shareable()
        second_event = Shareable()

        with patch.object(runner, "fire_and_forget_request"):
            runner.handle_event("fed.test", _make_outgoing_context(first_event))
            runner.handle_event("fed.test", _make_outgoing_context(second_event))

        first_event_id = first_event.get_header(FedEventHeader.EVENT_ID)
        second_event_id = second_event.get_header(FedEventHeader.EVENT_ID)
        assert first_event_id
        assert second_event_id
        assert first_event_id != second_event_id

    def test_distinct_events_with_equal_timestamps_are_queued(self):
        receiver = _make_receiver()

        first_reply = receiver._receive("fed.event", _make_incoming_event(1.0, "event-1"), FLContext())
        second_reply = receiver._receive("fed.event", _make_incoming_event(1.0, "event-2"), FLContext())

        assert first_reply.get_return_code() == ReturnCode.OK
        assert second_reply.get_return_code() == ReturnCode.OK
        assert len(receiver.in_events) == 2

    def test_rapid_metrics_from_five_sites_are_all_queued(self):
        receiver = _make_receiver()

        for site_num in range(5):
            for metric_num in range(8):
                event_id = f"site-{site_num}-metric-{metric_num}"
                event = _make_incoming_event(1.0, event_id, f"site-{site_num}")
                receiver._receive("fed.event", event, FLContext())

        assert len(receiver.in_events) == 40

    def test_distinct_out_of_order_events_are_queued(self):
        receiver = _make_receiver()

        receiver._receive("fed.event", _make_incoming_event(2.0, "event-2"), FLContext())
        receiver._receive("fed.event", _make_incoming_event(1.0, "event-1"), FLContext())

        assert len(receiver.in_events) == 2

    def test_duplicate_event_id_from_same_peer_is_not_queued_twice(self):
        receiver = _make_receiver()

        receiver._receive("fed.event", _make_incoming_event(1.0, "event-1"), FLContext())
        duplicate_reply = receiver._receive("fed.event", _make_incoming_event(2.0, "event-1"), FLContext())

        assert duplicate_reply.get_return_code() == ReturnCode.OK
        assert len(receiver.in_events) == 1

    def test_same_event_id_from_different_peers_is_queued(self):
        receiver = _make_receiver()

        receiver._receive("fed.event", _make_incoming_event(1.0, "event-1", "site-1"), FLContext())
        receiver._receive("fed.event", _make_incoming_event(1.0, "event-1", "site-2"), FLContext())

        assert len(receiver.in_events) == 2

    def test_invalid_event_ids_are_rejected(self):
        receiver = _make_receiver()

        with patch.object(receiver, "log_error") as log_error:
            for invalid_event_id in ("", 123):
                reply = receiver._receive("fed.event", _make_incoming_event(1.0, invalid_event_id), FLContext())

        assert log_error.call_count == 2
        assert reply.get_return_code() == ReturnCode.BAD_REQUEST_DATA
        assert receiver.in_events == []

    def test_event_id_cache_evicts_oldest_entry(self):
        receiver = _make_receiver()

        with patch("nvflare.widgets.fed_event.MAX_EVENT_ID_CACHE_SIZE", 2):
            for event_id in ("event-1", "event-2", "event-3"):
                receiver._receive("fed.event", _make_incoming_event(1.0, event_id), FLContext())

        assert list(receiver.received_event_ids["site-1"]) == ["event-2", "event-3"]

    def test_legacy_events_without_event_ids_are_not_timestamp_filtered(self):
        receiver = _make_receiver()

        receiver._receive("fed.event", _make_incoming_event(1.0), FLContext())
        receiver._receive("fed.event", _make_incoming_event(1.0), FLContext())

        assert len(receiver.in_events) == 2
