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

import threading
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nvflare.fuel.f3.comm_config import CommConfigurator
from nvflare.fuel.f3.drivers.connector_info import Mode
from nvflare.fuel.f3.drivers.driver_params import DriverCap
from nvflare.fuel.f3.endpoint import Endpoint
from nvflare.fuel.f3.sfm.conn_manager import ConnManager
from nvflare.fuel.f3.sfm.constants import HandshakeKeys, Types
from nvflare.fuel.f3.sfm.heartbeat_monitor import DEFAULT_HANDSHAKE_TIMEOUT, HeartbeatMonitor
from nvflare.fuel.f3.sfm.prefix import Prefix
from nvflare.fuel.f3.sfm.sfm_conn import SfmConnection
from nvflare.fuel.utils.config_service import ConfigService
from tests.timing_utils import WAIT_TIMEOUT, ManualClock, ObservedLock, ThreadGroup


class FakeDriver:
    def __init__(self, send_heartbeat_supported=True, reports_receive_progress=True):
        self.send_heartbeat_supported = send_heartbeat_supported
        self.reports_receive_progress = reports_receive_progress

    def capabilities(self):
        if self.send_heartbeat_supported is None:
            return None
        return {
            DriverCap.SEND_HEARTBEAT.value: self.send_heartbeat_supported,
            DriverCap.REPORT_RECEIVE_PROGRESS.value: self.reports_receive_progress,
        }


class FakeConnObj:
    def __init__(self, send_heartbeat_supported=True, reports_receive_progress=True):
        self.connector = SimpleNamespace(driver=FakeDriver(send_heartbeat_supported, reports_receive_progress))
        self.close = MagicMock()
        self.force_close_called = threading.Event()

        def force_close():
            self.close()
            self.force_close_called.set()

        self.force_close = MagicMock(side_effect=force_close)

    def __str__(self):
        return "FakeConn"


class FakeSfmConn:
    def __init__(self, stall_sec, last_activity, send_heartbeat_supported=True, reports_receive_progress=True):
        self._stall_sec = stall_sec
        self.last_activity = last_activity
        self.sfm_endpoint = object()
        self.receive_idle_timeout_triggered = False
        self.peer_heartbeat_interval = 1.0
        self.conn = FakeConnObj(
            send_heartbeat_supported=send_heartbeat_supported,
            reports_receive_progress=reports_receive_progress,
        )
        self.send_heartbeat_async = MagicMock()

    def get_send_stall_seconds(self):
        return self._stall_sec

    def get_last_activity(self):
        return self.last_activity


class MutableFakeSfmConn(FakeSfmConn):
    def set_stall(self, stall_sec):
        self._stall_sec = stall_sec


def test_heartbeat_can_remove_connection_while_iterating():
    conn = FakeSfmConn(stall_sec=0, last_activity=0)
    connections = {"test": conn}
    monitor = HeartbeatMonitor(connections)
    monitor.curr_time = monitor.interval + 1
    conn.send_heartbeat_async.side_effect = lambda *_: connections.clear()
    monitor._check_heartbeat()
    assert not connections


class DummySendConn:
    def __init__(self, should_raise=False):
        self.name = "dummy"
        self.should_raise = should_raise
        self.send_calls = 0

    def send_frame(self, _frame):
        self.send_calls += 1
        if self.should_raise:
            raise RuntimeError("send failed")


class BlockingSendConn:
    """Connection whose first send blocks until released/closed."""

    def __init__(self):
        self.name = "blocking"
        self.connector = SimpleNamespace(driver=FakeDriver(True))
        self.send_calls = 0
        self.first_send_entered = threading.Event()
        self.release_send = threading.Event()
        self.close = MagicMock(side_effect=self._on_close)

    def _on_close(self):
        # Simulate close unblocking a blocked send call.
        self.release_send.set()

    def send_frame(self, _frame):
        self.send_calls += 1
        if self.send_calls == 1:
            self.first_send_entered.set()
            assert self.release_send.wait(WAIT_TIMEOUT)


class TestSfmStallMonitor:
    def _make_monitor(
        self,
        monkeypatch,
        *,
        hb_interval,
        stall_timeout,
        close_enabled,
        conns,
        consecutive_checks=1,
        receive_idle_timeout=None,
    ):
        monkeypatch.setattr(CommConfigurator, "get_heartbeat_interval", lambda self, default: hb_interval)
        monkeypatch.setattr(
            CommConfigurator,
            "get_sfm_receive_idle_timeout",
            lambda self, default: default if receive_idle_timeout is None else receive_idle_timeout,
            raising=False,
        )
        monkeypatch.setattr(CommConfigurator, "get_sfm_send_stall_timeout", lambda self, default: stall_timeout)
        monkeypatch.setattr(
            CommConfigurator, "get_sfm_close_stalled_connection", lambda self, default=False: close_enabled
        )
        monkeypatch.setattr(
            CommConfigurator, "get_sfm_send_stall_consecutive_checks", lambda self, default=3: consecutive_checks
        )
        return HeartbeatMonitor(conns)

    def test_receive_idle_timeout_defaults_to_three_heartbeat_intervals(self, monkeypatch):
        monitor = self._make_monitor(
            monkeypatch,
            hb_interval=10,
            stall_timeout=30.0,
            close_enabled=False,
            conns={},
        )

        assert monitor.receive_idle_timeout == 30

    def test_one_way_transfer_keeps_both_normal_receive_deadlines(self, monkeypatch):
        from nvflare.fuel.f3.sfm import sfm_conn as sfm_module

        clock = ManualClock()
        monkeypatch.setattr(sfm_module, "time", clock)
        sender_transport = FakeConnObj()
        sender_transport.name = "sender"
        receiver_transport = FakeConnObj()
        receiver_transport.name = "receiver"
        sender = SfmConnection(sender_transport, Endpoint("sender"))
        receiver = SfmConnection(receiver_transport, Endpoint("receiver"))
        for conn in (sender, receiver):
            conn.sfm_endpoint = object()
            conn.peer_heartbeat_interval = 60
            conn.record_receive_activity()
        # Outbound control frames cannot overtake the sender's DATA frame.
        sender.send_heartbeat_async = MagicMock()
        # The reverse direction is free: its PING is inbound activity for the
        # sender, even though the sender's PONG also waits behind DATA.
        receiver.send_heartbeat_async = MagicMock(side_effect=lambda *_: sender.record_receive_activity())
        monitors = [
            self._make_monitor(
                monkeypatch,
                hb_interval=60,
                stall_timeout=45.0,
                close_enabled=False,
                conns={conn.get_name(): conn},
            )
            for conn in (receiver, sender)
        ]
        assert all(monitor.receive_idle_timeout == 180 for monitor in monitors)
        for monitor in monitors:
            monitor.curr_time = clock.monotonic()
            monitor._check_heartbeat()

        # Forty chunks span 400 seconds, well beyond both unchanged 180-second
        # deadlines. No live transport or worker is involved in this policy test.
        for _ in range(40):
            clock.advance(10)
            receiver.record_receive_activity()
            for monitor in monitors:
                monitor.curr_time = clock.monotonic()
                monitor._check_heartbeat()
            assert not receiver.receive_idle_timeout_triggered
            assert not sender.receive_idle_timeout_triggered, "healthy sender expired during one-way progress"
        assert receiver.send_heartbeat_async.call_count >= 5
        sender_transport.force_close.assert_not_called()
        receiver_transport.force_close.assert_not_called()

        # Keeping reverse heartbeats alive must not disable genuine silence
        # detection. Neither side receives any bytes after this point.
        receiver.send_heartbeat_async.side_effect = None
        clock.advance(181)
        for monitor in monitors:
            monitor.curr_time = clock.monotonic()
            monitor._check_heartbeat()
        assert sender_transport.force_close_called.wait(WAIT_TIMEOUT)
        assert receiver_transport.force_close_called.wait(WAIT_TIMEOUT)
        sender_transport.force_close.assert_called_once()
        receiver_transport.force_close.assert_called_once()

    def test_receive_activity_does_not_postpone_or_flood_heartbeats(self, monkeypatch):
        conn = FakeSfmConn(stall_sec=0, last_activity=100)
        conns = {"receiver": conn}
        monitor = self._make_monitor(monkeypatch, hb_interval=60, stall_timeout=45, close_enabled=False, conns=conns)
        for now, expected_sends in ((100, 0), (155, 0), (161, 1), (162, 1), (222, 2)):
            conn.last_activity = now
            monitor.curr_time = now
            monitor._check_heartbeat()
            assert conn.send_heartbeat_async.call_count == expected_sends
        conn.conn.force_close.assert_not_called()
        conns.clear()
        monitor._check_heartbeat()
        assert not monitor.last_heartbeat
        assert not monitor.stall_counts

    def test_failed_ping_dispatch_keeps_scanning_and_retries_without_advancing_timestamp(self, monkeypatch):
        http = FakeSfmConn(stall_sec=0, last_activity=100, reports_receive_progress=False)
        http.get_name = lambda: "http"
        expired = FakeSfmConn(stall_sec=0, last_activity=100)
        monitor = self._make_monitor(
            monkeypatch,
            hb_interval=10,
            stall_timeout=30,
            close_enabled=False,
            conns={"http": http, "expired": expired},
            receive_idle_timeout=20,
        )
        http.send_heartbeat_async.side_effect = [RuntimeError("worker start failed")] * 3 + [None]
        for attempt in range(1, 4):
            monitor.curr_time = 120 + attempt
            monitor._check_heartbeat()
            assert expired.conn.force_close_called.wait(WAIT_TIMEOUT), "failed PING dispatch skipped receive expiry"
            assert http.send_heartbeat_async.call_count == attempt
            assert monitor.last_heartbeat["http"] == 100, "failed PING advanced the send timestamp"
        expired.conn.force_close.assert_called_once()

        monitor.curr_time = 124
        monitor._check_heartbeat()
        assert http.send_heartbeat_async.call_count == 4
        assert monitor.last_heartbeat["http"] == 124
        monitor.curr_time = 125
        monitor._check_heartbeat()
        assert http.send_heartbeat_async.call_count == 4, "successful PING was retried before its interval"

    def test_monitor_closes_ready_connection_after_receive_idle_timeout(self, monkeypatch):
        sfm_conn = FakeSfmConn(stall_sec=0.0, last_activity=100.0)
        monitor = self._make_monitor(
            monkeypatch,
            hb_interval=10,
            stall_timeout=30.0,
            close_enabled=False,
            conns={"c1": sfm_conn},
            receive_idle_timeout=20.0,
        )

        monitor.curr_time = 121.0
        monitor._check_heartbeat()
        monitor._check_heartbeat()

        assert sfm_conn.conn.force_close_called.wait(WAIT_TIMEOUT)
        sfm_conn.conn.close.assert_called_once()
        sfm_conn.send_heartbeat_async.assert_not_called()

    @pytest.mark.parametrize("failure", ["start", "close"])
    def test_failed_receive_timeout_close_is_retried(self, monkeypatch, failure):
        from nvflare.fuel.f3.sfm import heartbeat_monitor as monitor_module

        conn = FakeSfmConn(stall_sec=0, last_activity=100)
        healthy = FakeSfmConn(stall_sec=0, last_activity=120)
        healthy.get_send_stall_seconds = MagicMock(return_value=0)
        monitor = self._make_monitor(
            monkeypatch,
            hb_interval=10,
            stall_timeout=30,
            close_enabled=False,
            conns={"expired": conn, "healthy": healthy},
            receive_idle_timeout=20,
        )
        worker = MagicMock()
        factory = MagicMock(return_value=worker)
        monkeypatch.setattr(monitor_module, "Thread", factory)
        starts = 0
        close = conn.conn.force_close.side_effect

        def start():
            nonlocal starts
            starts += 1
            if failure == "start" and starts == 1:
                raise RuntimeError("worker start failed")
            target = factory.call_args.kwargs
            target["target"](*target["args"])

        def force_close():
            if conn.conn.force_close.call_count == 1:
                raise RuntimeError("close failed")
            close()

        worker.start.side_effect = start
        if failure == "close":
            conn.conn.force_close.side_effect = force_close
        monitor.curr_time = 121
        monitor._check_heartbeat()
        assert not conn.receive_idle_timeout_triggered
        conn.conn.close.assert_not_called()
        healthy.get_send_stall_seconds.assert_called_once()

        monitor._check_heartbeat()
        assert conn.receive_idle_timeout_triggered
        conn.conn.close.assert_called_once()
        monitor._check_heartbeat()
        assert starts == 2, "a successful close was scheduled again"

    def test_monitor_exempts_tls_from_receive_expiry(self, monkeypatch):
        conn = FakeSfmConn(stall_sec=0, last_activity=100)
        conn.conn.secure = True
        monitor = self._make_monitor(
            monkeypatch, hb_interval=10, stall_timeout=30, close_enabled=False, conns={"tls": conn}
        )
        monitor.curr_time = 1000
        monitor._check_heartbeat()
        conn.conn.force_close.assert_not_called()
        conn.send_heartbeat_async.assert_called_once_with(Types.PING)

    def test_async_close_failure_releases_guard_only_after_completion(self, monkeypatch):
        waiting = threading.Event()

        class PendingClose(Future):
            def result(self, timeout=None):
                waiting.set()
                return super().result(timeout)

        pending = PendingClose()
        conn = FakeSfmConn(stall_sec=0, last_activity=100)
        healthy = FakeSfmConn(stall_sec=0, last_activity=100, reports_receive_progress=False)
        original_close = conn.conn.force_close
        conn.conn.force_close = MagicMock(return_value=pending)
        conn.receive_idle_timeout_triggered = True
        monitor = self._make_monitor(
            monkeypatch,
            hb_interval=10,
            stall_timeout=30,
            close_enabled=False,
            conns={"pending": conn, "healthy": healthy},
            receive_idle_timeout=20,
        )
        monitor.curr_time = 121
        with ThreadGroup() as workers:
            workers.start(monitor._force_close, conn)
            try:
                assert waiting.wait(WAIT_TIMEOUT), "close worker did not await the transport outcome"
                assert conn.receive_idle_timeout_triggered
                monitor._check_heartbeat()
                conn.conn.force_close.assert_called_once()
                healthy.send_heartbeat_async.assert_called_once_with(Types.PING)
            finally:
                pending.set_exception(OSError("event-loop abort failed"))
        assert not conn.receive_idle_timeout_triggered
        conn.conn.force_close = original_close
        monitor._check_heartbeat()
        assert conn.conn.force_close_called.wait(WAIT_TIMEOUT)
        original_close.assert_called_once()

    def test_monitor_keeps_connection_during_large_transfer_on_transport_without_progress(self, monkeypatch):
        sfm_conn = FakeSfmConn(stall_sec=0.0, last_activity=100.0, reports_receive_progress=False)
        monitor = self._make_monitor(
            monkeypatch,
            hb_interval=10,
            stall_timeout=30.0,
            close_enabled=False,
            conns={"c1": sfm_conn},
            receive_idle_timeout=20.0,
        )

        monitor.curr_time = 121.0
        monitor._check_heartbeat()

        sfm_conn.conn.force_close.assert_not_called()
        sfm_conn.send_heartbeat_async.assert_called_once_with(Types.PING)

    def test_blocking_force_close_does_not_block_heartbeat_scan(self, monkeypatch):
        stalled = FakeSfmConn(stall_sec=0.0, last_activity=100.0)
        healthy = FakeSfmConn(stall_sec=0.0, last_activity=100.0, reports_receive_progress=False)
        close_started = threading.Event()
        release_close = threading.Event()
        close_finished = threading.Event()
        scan_finished = threading.Event()

        def blocking_close():
            close_started.set()
            release_close.wait()
            close_finished.set()

        stalled.conn.force_close.side_effect = blocking_close
        monitor = self._make_monitor(
            monkeypatch,
            hb_interval=10,
            stall_timeout=30.0,
            close_enabled=False,
            conns={"stalled": stalled, "healthy": healthy},
            receive_idle_timeout=20.0,
        )

        monitor.curr_time = 121.0

        def scan():
            monitor._check_heartbeat()
            scan_finished.set()

        try:
            with ThreadGroup(release_close) as workers:
                workers.start(scan)
                assert close_started.wait(WAIT_TIMEOUT)
                assert scan_finished.wait(WAIT_TIMEOUT), "deadline scan waited for transport close"
                healthy.send_heartbeat_async.assert_called_once_with(Types.PING)
                monitor._check_heartbeat()
                stalled.conn.force_close.assert_called_once()
        finally:
            release_close.set()
            if close_started.is_set():
                assert close_finished.wait(WAIT_TIMEOUT), "force-close worker survived gate release"

    def test_receive_deadline_allows_heartbeat_scan_cadence(self, monkeypatch):
        conn = FakeSfmConn(stall_sec=0, last_activity=100)
        monitor = self._make_monitor(
            monkeypatch, hb_interval=1, stall_timeout=45, close_enabled=False, conns={"fast-peer": conn}
        )
        # A configured 1-second heartbeat still runs on the 5-second scanner.
        # Its default 3-second deadline must not close before the first PING.
        monitor.curr_time = 105
        monitor._check_heartbeat()
        conn.conn.force_close.assert_not_called()
        conn.send_heartbeat_async.assert_called_once_with(Types.PING)
        monitor.curr_time = 116
        monitor._check_heartbeat()
        assert conn.conn.force_close_called.wait(WAIT_TIMEOUT)
        conn.conn.force_close.assert_called_once()

    def test_receive_deadline_allows_slower_peer_heartbeat_interval(self, monkeypatch):
        conn = FakeSfmConn(stall_sec=0, last_activity=100)
        conn.peer_heartbeat_interval = 600
        monitor = self._make_monitor(
            monkeypatch, hb_interval=60, stall_timeout=45, close_enabled=False, conns={"slow-peer": conn}
        )
        # The local default is 180 seconds, but the peer only sends every 600.
        monitor.curr_time = 701
        monitor._check_heartbeat()
        conn.conn.force_close.assert_not_called()
        monitor.curr_time = 1901
        monitor._check_heartbeat()
        assert conn.conn.force_close_called.wait(WAIT_TIMEOUT)
        conn.conn.force_close.assert_called_once()

    def test_monitor_keeps_legacy_peer_without_periodic_heartbeats(self, monkeypatch):
        # A legacy receiver suppresses PING while receiving our DATA. Our PING
        # cannot overtake that DATA, so a healthy sender sees no reverse frames.
        conn = FakeSfmConn(stall_sec=0, last_activity=100)
        conn.peer_heartbeat_interval = 0.0
        monitor = self._make_monitor(
            monkeypatch, hb_interval=60, stall_timeout=45, close_enabled=False, conns={"legacy": conn}
        )
        monitor.curr_time = 500
        monitor._check_heartbeat()
        conn.conn.force_close.assert_not_called()
        conn.send_heartbeat_async.assert_called_once_with(Types.PING)

    def test_monitor_does_not_close_connection_before_handshake(self, monkeypatch):
        sfm_conn = FakeSfmConn(stall_sec=0.0, last_activity=0.0)
        sfm_conn.sfm_endpoint = None
        monitor = self._make_monitor(
            monkeypatch,
            hb_interval=10,
            stall_timeout=30.0,
            close_enabled=False,
            conns={"c1": sfm_conn},
            receive_idle_timeout=20.0,
        )

        monitor.curr_time = 121.0
        monitor._check_heartbeat()

        sfm_conn.conn.close.assert_not_called()

    def test_monitor_keeps_connection_open_when_receive_timeout_is_disabled(self, monkeypatch):
        sfm_conn = FakeSfmConn(stall_sec=0.0, last_activity=100.0)
        monitor = self._make_monitor(
            monkeypatch,
            hb_interval=10,
            stall_timeout=30.0,
            close_enabled=False,
            conns={"c1": sfm_conn},
            receive_idle_timeout=0.0,
        )

        monitor.curr_time = 121.0
        monitor._check_heartbeat()

        sfm_conn.conn.close.assert_not_called()

    def test_monitor_does_not_apply_receive_timeout_without_heartbeat_support(self, monkeypatch):
        sfm_conn = FakeSfmConn(stall_sec=0.0, last_activity=100.0, send_heartbeat_supported=False)
        monitor = self._make_monitor(
            monkeypatch,
            hb_interval=10,
            stall_timeout=30.0,
            close_enabled=False,
            conns={"c1": sfm_conn},
            receive_idle_timeout=20.0,
        )

        monitor.curr_time = 121.0
        monitor._check_heartbeat()

        sfm_conn.conn.close.assert_not_called()

    def test_monitor_closes_stalled_connection_when_enabled(self, monkeypatch):
        sfm_conn = FakeSfmConn(stall_sec=20.0, last_activity=0.0)
        monitor = self._make_monitor(
            monkeypatch,
            hb_interval=60,
            stall_timeout=10.0,
            close_enabled=True,
            conns={"c1": sfm_conn},
        )

        monitor.curr_time = 100.0
        monitor._check_heartbeat()

        sfm_conn.conn.close.assert_called_once()
        sfm_conn.send_heartbeat_async.assert_not_called()

    def test_monitor_closes_only_after_consecutive_guard_threshold(self, monkeypatch):
        sfm_conn = FakeSfmConn(stall_sec=20.0, last_activity=0.0)
        monitor = self._make_monitor(
            monkeypatch,
            hb_interval=60,
            stall_timeout=10.0,
            close_enabled=True,
            conns={"c1": sfm_conn},
            consecutive_checks=3,
        )

        monitor.curr_time = 100.0
        monitor._check_heartbeat()
        monitor._check_heartbeat()
        assert sfm_conn.conn.close.call_count == 0

        monitor._check_heartbeat()
        assert sfm_conn.conn.close.call_count == 1

    def test_monitor_logs_warning_on_stall_detection(self, monkeypatch, caplog):
        sfm_conn = FakeSfmConn(stall_sec=20.0, last_activity=0.0)
        monitor = self._make_monitor(
            monkeypatch,
            hb_interval=60,
            stall_timeout=10.0,
            close_enabled=False,
            conns={"c1": sfm_conn},
            consecutive_checks=3,
        )

        caplog.set_level("WARNING")
        monitor.curr_time = 100.0
        monitor._check_heartbeat()

        assert any("Detected stalled send" in rec.message for rec in caplog.records)

    def test_monitor_warn_only_when_close_disabled(self, monkeypatch):
        sfm_conn = FakeSfmConn(stall_sec=20.0, last_activity=0.0)
        monitor = self._make_monitor(
            monkeypatch,
            hb_interval=60,
            stall_timeout=10.0,
            close_enabled=False,
            conns={"c1": sfm_conn},
        )

        monitor.curr_time = 100.0
        monitor._check_heartbeat()

        sfm_conn.conn.close.assert_not_called()
        sfm_conn.send_heartbeat_async.assert_not_called()

    def test_monitor_sends_ping_when_idle_and_not_stalled(self, monkeypatch):
        sfm_conn = FakeSfmConn(stall_sec=0.0, last_activity=0.0, send_heartbeat_supported=True)
        monitor = self._make_monitor(
            monkeypatch,
            hb_interval=10,
            stall_timeout=30.0,
            close_enabled=False,
            conns={"c1": sfm_conn},
        )

        monitor.curr_time = 100.0
        monitor._check_heartbeat()

        sfm_conn.send_heartbeat_async.assert_called_once_with(Types.PING)
        sfm_conn.conn.close.assert_not_called()

    def test_monitor_skips_ping_when_driver_disables_heartbeat(self, monkeypatch):
        sfm_conn = FakeSfmConn(stall_sec=0.0, last_activity=0.0, send_heartbeat_supported=False)
        monitor = self._make_monitor(
            monkeypatch,
            hb_interval=10,
            stall_timeout=30.0,
            close_enabled=False,
            conns={"c1": sfm_conn},
        )

        monitor.curr_time = 100.0
        monitor._check_heartbeat()

        sfm_conn.send_heartbeat_async.assert_not_called()

    def test_monitor_keeps_default_heartbeat_when_capabilities_are_unspecified(self, monkeypatch):
        sfm_conn = FakeSfmConn(stall_sec=0.0, last_activity=0.0, send_heartbeat_supported=None)
        monitor = self._make_monitor(
            monkeypatch,
            hb_interval=10,
            stall_timeout=30.0,
            close_enabled=False,
            conns={"c1": sfm_conn},
        )

        monitor.curr_time = 100.0
        monitor._check_heartbeat()

        sfm_conn.send_heartbeat_async.assert_called_once_with(Types.PING)

    def test_monitor_has_no_stall_warning_in_normal_non_stalled_flow(self, monkeypatch, caplog):
        sfm_conn = FakeSfmConn(stall_sec=0.0, last_activity=0.0)
        monitor = self._make_monitor(
            monkeypatch,
            hb_interval=10,
            stall_timeout=30.0,
            close_enabled=True,
            conns={"c1": sfm_conn},
            consecutive_checks=3,
        )

        caplog.set_level("WARNING")
        monitor.curr_time = 100.0
        monitor._check_heartbeat()

        assert not any("Detected stalled send" in rec.message for rec in caplog.records)
        assert sfm_conn.conn.close.call_count == 0

    def test_intermittent_stall_resets_counter_and_suppresses_false_close(self, monkeypatch):
        sfm_conn = MutableFakeSfmConn(stall_sec=20.0, last_activity=0.0)
        monitor = self._make_monitor(
            monkeypatch,
            hb_interval=60,
            stall_timeout=10.0,
            close_enabled=True,
            conns={"c1": sfm_conn},
            consecutive_checks=3,
        )

        monitor.curr_time = 100.0
        monitor._check_heartbeat()  # stall count 1
        sfm_conn.set_stall(0.0)
        monitor._check_heartbeat()  # reset to 0
        sfm_conn.set_stall(20.0)
        monitor._check_heartbeat()  # stall count 1 again
        monitor._check_heartbeat()  # stall count 2

        # Should not close yet because we did not hit 3 consecutive stalled checks after reset.
        assert sfm_conn.conn.close.call_count == 0


class TestSfmConnectionSendState:
    @pytest.mark.parametrize("mode", [Mode.ACTIVE, Mode.PASSIVE])
    def test_handshake_advertises_monitor_interval_after_config_reload(self, monkeypatch, tmp_path, mode):
        monkeypatch.setattr(CommConfigurator, "_config_loaded", False)
        monkeypatch.setattr(CommConfigurator, "_configuration", None)
        monkeypatch.setattr(ConfigService, "_var_values", {})
        monkeypatch.setattr(ConfigService, "_config_path", [])
        monkeypatch.setattr(ConfigService, "_cmd_args", None)
        monkeypatch.setattr(ConfigService, "_var_dict", None)
        monkeypatch.delenv("NVFLARE_HEARTBEAT_INTERVAL", raising=False)
        config = tmp_path / "comm_config.json"
        config.write_text('{"heartbeat_interval": 60}')
        CommConfigurator.reload_from_dir(str(tmp_path))
        manager = ConnManager(Endpoint("local"))
        try:
            config.write_text('{"heartbeat_interval": 10}')
            CommConfigurator.reload_from_dir(str(tmp_path))
            # Job-pod bootstrap refreshes the scalar cache after config reload.
            ConfigService.refresh_config_path([str(tmp_path)])
            assert CommConfigurator().get_heartbeat_interval(60) == 10
            assert manager.heartbeat_monitor.interval == 60
            transport = MagicMock(name="transport")
            transport.name = "after-reload"
            transport.connector.mode = mode
            manager.handle_new_connection(transport)
            if mode == Mode.PASSIVE:
                manager.sfm_conns[transport.name].send_handshake(Types.READY)
            frame = transport.send_frame.call_args.args[0]
            handshake = ConnManager.get_dict_payload(Prefix.from_bytes(frame), frame)
            assert handshake[HandshakeKeys.HEARTBEAT_INTERVAL] == manager.heartbeat_monitor.interval
        finally:
            manager.stop()

    @pytest.mark.parametrize("frame_type", [Types.PING, Types.PONG])
    def test_failed_heartbeat_thread_start_allows_retry(self, monkeypatch, frame_type):
        from nvflare.fuel.f3.sfm import sfm_conn as sfm_module

        conn = SfmConnection(DummySendConn(), Endpoint("local"))
        conn.send_heartbeat = MagicMock()
        other_type = Types.PONG if frame_type == Types.PING else Types.PING
        conn.control_sends_in_flight.add(other_type)
        worker = MagicMock()
        factory = MagicMock(return_value=worker)
        monkeypatch.setattr(sfm_module, "threading", SimpleNamespace(Thread=factory))
        worker.start.side_effect = RuntimeError("thread start failed")
        with pytest.raises(RuntimeError, match="thread start failed"):
            conn.send_heartbeat_async(frame_type)
        assert conn.control_sends_in_flight == {other_type}
        conn.send_heartbeat.assert_not_called()

        worker.start.side_effect = lambda: factory.call_args.kwargs["target"]()
        conn.send_heartbeat_async(frame_type)
        conn.send_heartbeat.assert_called_once_with(frame_type, None)
        assert conn.control_sends_in_flight == {other_type}

    def test_send_state_resets_after_successful_send(self):
        conn = DummySendConn(should_raise=False)
        sfm_conn = SfmConnection(conn=conn, local_endpoint=Endpoint("local"))

        sfm_conn.send_dict(Types.PING, 1, {"k": "v"})

        assert conn.send_calls == 1
        assert sfm_conn.get_send_stall_seconds() == 0.0

    def test_send_state_resets_after_send_exception(self):
        conn = DummySendConn(should_raise=True)
        sfm_conn = SfmConnection(conn=conn, local_endpoint=Endpoint("local"))

        with pytest.raises(RuntimeError, match="send failed"):
            sfm_conn.send_dict(Types.PING, 1, {"k": "v"})

        # Ensure finally block clears tracking state even on failure.
        assert sfm_conn.get_send_stall_seconds() == 0.0


class TestHolBlockingBehavior:
    def test_without_mitigation_send_lock_can_cause_hol_blocking(self):
        """A second sender must actually contend with the in-flight frame write."""
        conn = BlockingSendConn()
        sfm_conn = SfmConnection(conn=conn, local_endpoint=Endpoint("local"))
        sfm_conn.lock = ObservedLock(sfm_conn.lock)
        with ThreadGroup(conn.release_send) as workers:
            workers.start(sfm_conn.send_dict, Types.PING, 1, {"k": "v"})
            assert conn.first_send_entered.wait(WAIT_TIMEOUT)
            workers.start(sfm_conn.send_dict, Types.PING, 1, {"k": "v"})
            assert sfm_conn.lock.blocked.wait(WAIT_TIMEOUT), "second sender never contended with the frame write"
            assert conn.send_calls == 1
        assert conn.send_calls == 2


class TestFix3OnlyRecovery:
    def test_fix3_close_enabled_unblocks_stalled_send(self, monkeypatch):
        from nvflare.fuel.f3.sfm import sfm_conn as sfm_module

        clock = ManualClock()
        monkeypatch.setattr(sfm_module, "time", clock)
        conn = BlockingSendConn()
        sfm_conn = SfmConnection(conn=conn, local_endpoint=Endpoint("local"))
        monkeypatch.setattr(CommConfigurator, "get_heartbeat_interval", lambda self, default: 60)
        monkeypatch.setattr(CommConfigurator, "get_sfm_send_stall_timeout", lambda self, default: 0.01)
        monkeypatch.setattr(CommConfigurator, "get_sfm_close_stalled_connection", lambda self, default=False: True)
        monkeypatch.setattr(CommConfigurator, "get_sfm_send_stall_consecutive_checks", lambda self, default=3: 1)
        with ThreadGroup(conn.release_send) as workers:
            sender = workers.start(sfm_conn.send_dict, Types.PING, 1, {"k": "v"})
            assert conn.first_send_entered.wait(WAIT_TIMEOUT)
            clock.advance(0.03)
            monitor = HeartbeatMonitor({"c1": sfm_conn})
            monitor.curr_time = clock.time()
            monitor._check_heartbeat()
            assert conn.close.called is True
            assert conn.release_send.is_set()
        assert not sender.is_alive()

    def test_fix3_close_disabled_keeps_stalled_send_blocked(self, monkeypatch):
        from nvflare.fuel.f3.sfm import sfm_conn as sfm_module

        clock = ManualClock()
        monkeypatch.setattr(sfm_module, "time", clock)
        conn = BlockingSendConn()
        sfm_conn = SfmConnection(conn=conn, local_endpoint=Endpoint("local"))
        monkeypatch.setattr(CommConfigurator, "get_heartbeat_interval", lambda self, default: 60)
        monkeypatch.setattr(CommConfigurator, "get_sfm_send_stall_timeout", lambda self, default: 0.01)
        monkeypatch.setattr(CommConfigurator, "get_sfm_close_stalled_connection", lambda self, default=False: False)
        monkeypatch.setattr(CommConfigurator, "get_sfm_send_stall_consecutive_checks", lambda self, default=3: 1)
        with ThreadGroup(conn.release_send) as workers:
            sender = workers.start(sfm_conn.send_dict, Types.PING, 1, {"k": "v"})
            assert conn.first_send_entered.wait(WAIT_TIMEOUT)
            clock.advance(0.03)
            monitor = HeartbeatMonitor({"c1": sfm_conn})
            monitor.curr_time = clock.time()
            monitor._check_heartbeat()
            assert conn.close.called is False
            assert sender.is_alive()


def test_heartbeat_monitor_force_closes_stalled_handshake_once():
    conn = FakeSfmConn(stall_sec=0, last_activity=0)
    conn.sfm_endpoint = None
    conn.created_at = 100.0
    conn.handshake_timeout_triggered = False

    completed = FakeSfmConn(stall_sec=0, last_activity=0)
    completed.created_at = 100.0
    completed.handshake_timeout_triggered = False

    monitor = HeartbeatMonitor({"stalled": conn, "ready": completed})
    monitor.curr_time = 100.0 + DEFAULT_HANDSHAKE_TIMEOUT - 1.0
    monitor._check_heartbeat()
    assert not conn.conn.force_close.called
    assert not completed.conn.force_close.called

    monitor.curr_time = 100.0 + DEFAULT_HANDSHAKE_TIMEOUT + 1.0
    monitor._check_heartbeat()
    assert conn.conn.force_close_called.wait(WAIT_TIMEOUT)
    assert conn.conn.force_close.call_count == 1
    assert not completed.conn.force_close.called

    monitor._check_heartbeat()
    assert conn.conn.force_close.call_count == 1


@pytest.mark.parametrize("configured_timeout,expected_close", [(120.0, False), (0.0, False), (15.0, True)])
def test_heartbeat_monitor_handshake_timeout_is_configurable(monkeypatch, configured_timeout, expected_close):
    monkeypatch.setattr(CommConfigurator, "get_sfm_handshake_timeout", lambda self, default: configured_timeout)
    conn = FakeSfmConn(stall_sec=0, last_activity=0)
    conn.sfm_endpoint = None
    conn.created_at = 100.0
    conn.handshake_timeout_triggered = False

    monitor = HeartbeatMonitor({"c1": conn})
    monitor.curr_time = 100.0 + DEFAULT_HANDSHAKE_TIMEOUT + 1.0
    monitor._check_heartbeat()
    if expected_close:
        assert conn.conn.force_close_called.wait(WAIT_TIMEOUT)
        assert conn.conn.force_close.call_count == 1
    else:
        assert not conn.conn.force_close.called
