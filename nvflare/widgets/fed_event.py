# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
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
import time
import uuid
from collections import OrderedDict

from nvflare.apis.client_engine_spec import ClientEngineSpec
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import EventScope, FedEventHeader, FLContextKey, ReservedKey, ReturnCode
from nvflare.apis.fl_context import FLContext
from nvflare.apis.server_engine_spec import ServerEngineSpec
from nvflare.apis.shareable import Shareable, make_reply
from nvflare.private.defs import InternalFLContextKey
from nvflare.widgets.widget import Widget

FED_EVENT_TOPIC = "fed.event"
MAX_EVENT_ID_CACHE_SIZE = 10000
_REJECTION_WARNING_INTERVAL = 60.0


class FedEventRunner(Widget):
    def __init__(self, topic=FED_EVENT_TOPIC, regular_interval=0.01, grace_period=2.0, queue_empty_period=2.0):
        """Init FedEventRunner.

        The FedEventRunner handles posting and receiving of fed events.
        The system will do its best to fire off all events in the queue before shutdown
        using the ABOUT_TO_END_RUN event and a grace period during END_RUN.

        Args:
            topic: the fed event topic to be handled. Defaults to 'fed.event'
        """
        Widget.__init__(self)
        self.topic = topic
        self.abort_signal = None
        self.asked_to_stop = False
        self.regular_interval = regular_interval
        self.grace_period = grace_period
        self.queue_empty_period = queue_empty_period
        self.engine = None
        self.received_event_ids = {}  # client name => bounded ordered set of event IDs
        self.in_events = []
        self.in_lock = threading.Lock()
        self.last_queue_empty_time = time.time()  # last time when the in_events queue became empty
        self.poster = None

    def handle_event(self, event_type: str, fl_ctx: FLContext):
        if event_type == EventType.START_RUN or event_type == EventType.SYSTEM_BOOTSTRAP:
            self.engine = fl_ctx.get_engine()
            self.engine.register_aux_message_handler(topic=self.topic, message_handle_func=self._receive)
            self.abort_signal = fl_ctx.get_run_abort_signal()
            self.asked_to_stop = False
        elif event_type == EventType.END_RUN:
            self.asked_to_stop = True
            if self.poster is not None and self.poster.is_alive():
                self.poster.join()
        elif event_type == EventType.CHECK_END_RUN_READINESS:
            # Are we ready to end the run?
            ready_to_end = True
            with self.in_lock:
                if len(self.in_events) > 0:
                    # we still have unprocessed incoming events.
                    ready_to_end = False
                elif time.time() - self.last_queue_empty_time < self.queue_empty_period:
                    # there are no pending incoming events, but we want to wait for self.queue_empty_period in case
                    # some clients still send us events.
                    ready_to_end = False
            if not ready_to_end:
                # tell the controller that we are not ready to end the run!
                fl_ctx.set_prop(FLContextKey.NOT_READY_TO_END_RUN, value=True, private=True, sticky=False)
        else:
            # handle outgoing fed events
            event_scope = fl_ctx.get_prop(key=FLContextKey.EVENT_SCOPE, default=EventScope.LOCAL)
            if event_scope != EventScope.FEDERATION:
                return

            event_data = fl_ctx.get_prop(FLContextKey.EVENT_DATA, None)
            if not isinstance(event_data, Shareable):
                self.log_error(fl_ctx, "bad fed event: expect data to be Shareable but got {}".format(type(event_data)))
                return

            direction = event_data.get_header(FedEventHeader.DIRECTION, "out")
            if direction != "out":
                # ignore incoming events
                return

            event_data.set_header(FedEventHeader.EVENT_TYPE, event_type)
            event_data.set_header(FedEventHeader.ORIGIN, fl_ctx.get_identity_name())
            event_data.set_header(FedEventHeader.TIMESTAMP, time.time())
            event_data.set_header(FedEventHeader.EVENT_ID, uuid.uuid4().hex)

            targets = event_data.get_header(FedEventHeader.TARGETS, None)
            self.fire_and_forget_request(request=event_data, fl_ctx=fl_ctx, targets=targets, secure=False)

    def fire_and_forget_request(self, request: Shareable, fl_ctx: FLContext, targets=None, secure=False):
        pass

    def _receive(self, topic: str, request: Shareable, fl_ctx: FLContext) -> Shareable:
        peer_name = request.get_peer_prop(ReservedKey.IDENTITY_NAME, None)
        if not peer_name:
            self.log_error(fl_ctx, "missing identity name of the data sender")
            return make_reply(ReturnCode.MISSING_PEER_CONTEXT)

        timestamp = request.get_header(FedEventHeader.TIMESTAMP, None)
        if timestamp is None:
            self.log_error(fl_ctx, "missing timestamp in incoming fed event")
            return make_reply(ReturnCode.BAD_REQUEST_DATA)

        event_id = request.get_header(FedEventHeader.EVENT_ID, None)
        if event_id is not None and (not isinstance(event_id, str) or not event_id):
            self.log_error(fl_ctx, f"invalid event ID in incoming fed event: {event_id}")
            return make_reply(ReturnCode.BAD_REQUEST_DATA)

        event_type = request.get_header(FedEventHeader.EVENT_TYPE, None)
        if event_type is None:
            self.log_error(fl_ctx, "missing event_type in incoming fed event")
            return make_reply(ReturnCode.BAD_REQUEST_DATA)

        with self.in_lock:
            if self.poster is None:
                # create the poster thread now
                self.poster = threading.Thread(target=self._post, name="fed_event_poster")
                self.poster.start()

            # Legacy senders do not provide a stable event ID. Accept their events unconditionally because
            # timestamps are neither unique nor ordered. This avoids dropping valid events at the cost of
            # possible duplicate processing if a legacy sender retransmits an event.
            if event_id and self._is_duplicate(peer_name, event_id):
                return make_reply(ReturnCode.OK)

            request.set_header(FedEventHeader.DIRECTION, "in")
            self.in_events.append(request)

        # NOTE: we do not fire event here since event process could take time.
        # Instead, we simply add the package to the queue and return quickly.
        # The posting of events will be handled in the poster thread
        return make_reply(ReturnCode.OK)

    def _is_duplicate(self, peer_name: str, event_id: str) -> bool:
        """Record an event ID and report whether it was already received from this peer."""
        peer_event_ids = self.received_event_ids.setdefault(peer_name, OrderedDict())
        if event_id in peer_event_ids:
            return True

        peer_event_ids[event_id] = None
        if len(peer_event_ids) > MAX_EVENT_ID_CACHE_SIZE:
            peer_event_ids.popitem(last=False)
        return False

    def _post(self):
        """Post an event.

        During ABOUT_TO_END_RUN, sleep_time is 0 and system will flush
         in_events by firing events without delay.

        During END_RUN, system will wait for self.grace_period, even the queue is empty,
        so any new item can be processed.

        However, since the system does not guarantee the receiving side of _post is still
        alive, we catch the exception and show warning messages to users if events can not
        be handled by receiving side.
        """
        sleep_time = self.regular_interval
        while True:
            time.sleep(sleep_time)
            if self.abort_signal.triggered:
                break
            n = len(self.in_events)
            if n > 0:
                sleep_time = 0.0
                with self.in_lock:
                    event_to_post = self.in_events.pop(0)
                    if len(self.in_events) == 0:
                        self.last_queue_empty_time = time.time()
            elif self.asked_to_stop:
                time.sleep(self.grace_period)
                if len(self.in_events) > 0:
                    continue
                else:
                    break
            else:
                sleep_time = self.regular_interval
                continue

            with self.engine.new_context() as fl_ctx:
                if self.asked_to_stop:
                    self.log_warning(fl_ctx, f"{n} items remained in in_events.  Will stop when it reaches 0.")
                fl_ctx.set_prop(key=FLContextKey.EVENT_DATA, value=event_to_post, private=True, sticky=False)
                fl_ctx.set_prop(key=FLContextKey.EVENT_SCOPE, value=EventScope.FEDERATION, private=True, sticky=False)

                event_type = event_to_post.get_header(FedEventHeader.EVENT_TYPE)
                try:
                    self.engine.fire_event(event_type=event_type, fl_ctx=fl_ctx)
                except Exception as e:
                    if self.asked_to_stop:
                        self.log_warning(fl_ctx, f"event {event_to_post} fired unsuccessfully during END_RUN")
                    else:
                        raise e


class ServerFedEventRunner(FedEventRunner):
    def __init__(self, topic=FED_EVENT_TOPIC, regular_interval=0.01, grace_period=2.0, queue_empty_period=2.0):
        """Init ServerFedEventRunner."""
        FedEventRunner.__init__(self, topic, regular_interval, grace_period, queue_empty_period)
        self._rejection_lock = threading.Lock()
        self._rejection_warnings = {}  # (reason, verified client) -> (next warning time, suppressed count)

    def _warn_rejection(self, fl_ctx: FLContext, reason: str, client_name=None):
        # Never key counters or format logs with sender-supplied peer context.
        key = (reason, client_name)
        with self._rejection_lock:
            now = time.monotonic()
            next_warning, suppressed = self._rejection_warnings.get(key, (now, 0))
            if now < next_warning:
                self._rejection_warnings[key] = (next_warning, suppressed + 1)
                return
            self._rejection_warnings[key] = (now + _REJECTION_WARNING_INTERVAL, 0)

        client = f", verified_client={client_name!r}" if client_name else ""
        self.logger.warning(
            f"Rejected federated event (job={fl_ctx.get_job_id()!r}{client}, suppressed={suppressed}) due to {reason}."
        )

    def handle_event(self, event_type: str, fl_ctx: FLContext):
        super().handle_event(event_type, fl_ctx)
        if event_type in (EventType.END_RUN, EventType.SYSTEM_END):
            # Report short bursts even if no further rejection arrives.
            with self._rejection_lock:
                pending, self._rejection_warnings = self._rejection_warnings, {}
            for (reason, client_name), (_, count) in pending.items():
                if count:
                    self.logger.warning(
                        f"Federated event rejection summary (job={fl_ctx.get_job_id()!r}, "
                        f"verified_client={client_name!r}, suppressed={count}) for {reason}."
                    )

    def _receive(self, topic: str, request: Shareable, fl_ctx: FLContext) -> Shareable:
        """Bind incoming events to the client authenticated by the server's aux transport."""
        client_name = fl_ctx.get_prop(InternalFLContextKey.VERIFIED_AUX_CLIENT_NAME)
        if not isinstance(client_name, str) or not client_name.strip():
            client_name = None
        peer_name = request.get_peer_prop(ReservedKey.IDENTITY_NAME, None)
        if not isinstance(peer_name, str) or not peer_name:
            self._warn_rejection(fl_ctx, "a missing or invalid peer name", client_name)
            return make_reply(ReturnCode.MISSING_PEER_CONTEXT)
        if client_name is None:
            self._warn_rejection(
                fl_ctx,
                "an unverified sender. Check the job participant credentials, Cell address and parent connection",
            )
            return make_reply(ReturnCode.BAD_PEER_CONTEXT)
        if peer_name != client_name:
            self._warn_rejection(fl_ctx, "a peer name mismatch", client_name)
            return make_reply(ReturnCode.BAD_PEER_CONTEXT)

        # The posting thread uses a fresh context. Keep the event origin consistent
        # with the verified peer before the base runner deduplicates and queues it.
        request.set_header(FedEventHeader.ORIGIN, client_name)
        return super()._receive(topic, request, fl_ctx)

    def fire_and_forget_request(self, request: Shareable, fl_ctx: FLContext, targets=None, secure=False):
        if not isinstance(self.engine, ServerEngineSpec):
            raise TypeError("self.engine must be ServerEngineSpec but got {}".format(type(self.engine)))
        self.engine.fire_and_forget_aux_request(
            topic=self.topic, targets=targets, request=request, fl_ctx=fl_ctx, secure=secure
        )


class ClientFedEventRunner(FedEventRunner):
    def __init__(self, topic=FED_EVENT_TOPIC):
        """Init ClientFedEventRunner."""
        FedEventRunner.__init__(self, topic)
        self.ready = False

    def handle_event(self, event_type: str, fl_ctx: FLContext):
        super().handle_event(event_type, fl_ctx)

        if event_type == EventType.START_RUN or event_type == EventType.SYSTEM_BOOTSTRAP:
            self.ready = True

    def fire_and_forget_request(self, request: Shareable, fl_ctx: FLContext, targets=None, secure=False):
        if not self.ready:
            self.log_warning(fl_ctx, "Engine in not ready, skip the fed event firing.")
            return

        if not isinstance(self.engine, ClientEngineSpec):
            raise TypeError("self.engine must be ClientEngineSpec but got {}".format(type(self.engine)))
        self.engine.fire_and_forget_aux_request(topic=self.topic, request=request, fl_ctx=fl_ctx, secure=secure)
