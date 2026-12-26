# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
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
import logging
import time
from concurrent.futures import Future
from threading import Event, Thread
from typing import Dict

from nvflare.fuel.f3.comm_config import CommConfigurator
from nvflare.fuel.f3.drivers.driver_params import DriverCap
from nvflare.fuel.f3.sfm.constants import DEFAULT_HEARTBEAT_INTERVAL, Types
from nvflare.fuel.f3.sfm.sfm_conn import SfmConnection

log = logging.getLogger(__name__)

HEARTBEAT_TICK = 5
DEFAULT_HANDSHAKE_TIMEOUT = 60.0
DEFAULT_SEND_STALL_CONSECUTIVE_CHECKS = 3
DEFAULT_RECEIVE_IDLE_TIMEOUT_MULTIPLIER = 3


class HeartbeatMonitor(Thread):
    def __init__(self, conns: Dict[str, SfmConnection]):
        Thread.__init__(self, name="hb_mon", daemon=True)
        self.conns = conns
        self.stopped = Event()
        self.curr_time = 0
        config = CommConfigurator()
        self.interval = config.get_heartbeat_interval(DEFAULT_HEARTBEAT_INTERVAL)
        self.receive_idle_timeout = config.get_sfm_receive_idle_timeout(
            self.interval * DEFAULT_RECEIVE_IDLE_TIMEOUT_MULTIPLIER
        )
        self.send_stall_timeout = config.get_sfm_send_stall_timeout(45.0)
        self.handshake_timeout = config.get_sfm_handshake_timeout(DEFAULT_HANDSHAKE_TIMEOUT)
        self.close_stalled_connection = config.get_sfm_close_stalled_connection(False)
        self.stall_consecutive_checks = max(
            1, config.get_sfm_send_stall_consecutive_checks(DEFAULT_SEND_STALL_CONSECUTIVE_CHECKS)
        )
        self.stall_counts = {}
        self.last_heartbeat = {}
        if self.interval < HEARTBEAT_TICK:
            log.warning(f"Heartbeat interval is too small ({self.interval} < {HEARTBEAT_TICK})")

    def stop(self):
        self.stopped.set()

    def run(self):

        while not self.stopped.is_set():
            try:
                self.curr_time = time.monotonic()
                self._check_heartbeat()
            except Exception as ex:
                log.error(f"Heartbeat check failed: {ex}")

            self.stopped.wait(HEARTBEAT_TICK)

        log.debug("Heartbeat monitor stopped")

    def _check_heartbeat(self):

        active_keys = set()
        for sfm_conn in list(self.conns.values()):
            conn_key = sfm_conn.get_name() if hasattr(sfm_conn, "get_name") else str(id(sfm_conn))
            active_keys.add(conn_key)
            driver = sfm_conn.conn.connector.driver
            caps = driver.capabilities()
            sends_heartbeat = not caps or caps.get(DriverCap.SEND_HEARTBEAT.value, False)
            reports_receive_progress = caps and caps.get(DriverCap.REPORT_RECEIVE_PROGRESS.value, False)
            last_activity = sfm_conn.get_last_activity()
            # Reverse PINGs must have time to arrive while our DATA blocks our
            # own control frames, even when the peers use different intervals.
            receive_idle_timeout = max(
                self.receive_idle_timeout,
                max(sfm_conn.peer_heartbeat_interval, HEARTBEAT_TICK) * DEFAULT_RECEIVE_IDLE_TIMEOUT_MULTIPLIER,
            )

            created_at = getattr(sfm_conn, "created_at", 0.0)
            if (
                self.handshake_timeout > 0
                and sfm_conn.sfm_endpoint is None
                and created_at > 0
                and self.curr_time - created_at > self.handshake_timeout
            ):
                if not getattr(sfm_conn, "handshake_timeout_triggered", False):
                    sfm_conn.handshake_timeout_triggered = True
                    elapsed = self.curr_time - created_at
                    log.warning(
                        f"Closing connection {sfm_conn.conn} that did not complete handshake in {elapsed:.1f}s "
                        f"(timeout {self.handshake_timeout:.1f}s)"
                    )
                    try:
                        Thread(
                            target=self._force_close,
                            args=(sfm_conn, "handshake_timeout_triggered"),
                            name="hb_force_close",
                            daemon=True,
                        ).start()
                    except Exception as ex:
                        sfm_conn.handshake_timeout_triggered = False
                        log.debug(f"Failed to start force-close worker for {sfm_conn.conn}: {ex}")
                continue

            if (
                self.receive_idle_timeout > 0
                and sends_heartbeat
                and reports_receive_progress
                # TLS readers expose plaintext only after a record completes;
                # encrypted bytes can still be arriving without a callback.
                and not getattr(sfm_conn.conn, "secure", False)
                and sfm_conn.peer_heartbeat_interval > 0
                and sfm_conn.sfm_endpoint is not None
                and last_activity > 0
                and self.curr_time - last_activity > receive_idle_timeout
            ):
                if not sfm_conn.receive_idle_timeout_triggered:
                    sfm_conn.receive_idle_timeout_triggered = True
                    idle_seconds = self.curr_time - last_activity
                    log.warning(
                        f"Closing inactive connection {sfm_conn.conn}: "
                        f"no frame received for {idle_seconds:.1f}s "
                        f"(timeout {receive_idle_timeout:.1f}s)"
                    )
                    try:
                        Thread(target=self._force_close, args=(sfm_conn,), name="hb_force_close", daemon=True).start()
                    except Exception as ex:
                        sfm_conn.receive_idle_timeout_triggered = False
                        log.debug(f"Failed to start force-close worker for {sfm_conn.conn}: {ex}")
                continue

            stall_sec = sfm_conn.get_send_stall_seconds()
            if stall_sec > self.send_stall_timeout:
                count = self.stall_counts.get(conn_key, 0) + 1
                self.stall_counts[conn_key] = count
                log.warning(
                    f"Detected stalled send on {sfm_conn.conn}: blocked {stall_sec:.1f}s "
                    f"({count}/{self.stall_consecutive_checks})"
                )
                if self.close_stalled_connection and count >= self.stall_consecutive_checks:
                    sfm_conn.conn.close()
                continue

            self.stall_counts[conn_key] = 0

            if not sends_heartbeat:
                continue

            # Incoming DATA may occupy the peer's outgoing stream longer than
            # its receive deadline. Keep the reverse direction alive even while
            # local receive progress is fresh; PING/PONG cannot overtake DATA.
            last_heartbeat = self.last_heartbeat.setdefault(conn_key, last_activity)
            if self.curr_time - last_heartbeat > self.interval:
                try:
                    sfm_conn.send_heartbeat_async(Types.PING)
                except Exception as ex:
                    log.debug(f"Failed to dispatch heartbeat for {sfm_conn.conn}: {ex}")
                    continue
                self.last_heartbeat[conn_key] = self.curr_time
                log.debug(f"Heartbeat sent to connection: {sfm_conn.conn}")

        for state in (self.stall_counts, self.last_heartbeat):
            stale_keys = [k for k in state if k not in active_keys]
            for k in stale_keys:
                state.pop(k, None)

    @staticmethod
    def _force_close(sfm_conn, flag_attr: str = "receive_idle_timeout_triggered"):
        try:
            completion = sfm_conn.conn.force_close()
            if isinstance(completion, Future):
                completion.result()
        except Exception as ex:
            setattr(sfm_conn, flag_attr, False)
            log.debug(f"Failed to force-close stalled connection {sfm_conn.conn}: {ex}")
