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

"""Harmless jobs used by the secure server-command authorization regression."""

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nvflare
from nvflare.apis.controller_spec import Task
from nvflare.apis.executor import Executor
from nvflare.apis.fl_constant import ReservedKey
from nvflare.apis.fl_constant import ReturnCode as AppReturnCode
from nvflare.apis.impl.controller import Controller
from nvflare.apis.shareable import ReservedHeaderKey, Shareable, make_reply
from nvflare.app_common.abstract.learnable import Learnable
from nvflare.app_common.ccwf.client_controller_executor import ClientControllerExecutor
from nvflare.app_common.ccwf.common import Constant, topic_for_end_workflow
from nvflare.app_common.ccwf.swarm_client_ctl import SwarmClientController
from nvflare.collab.api.app import ClientApp
from nvflare.collab.api.context import get_call_context
from nvflare.collab.api.decorators import publish
from nvflare.collab.runtime.defs import (
    CALL_PROTOCOL_VERSION,
    MSG_CHANNEL,
    MSG_TOPIC,
    CallHeaderKey,
    CallReplyKey,
    ObjectCallKey,
)
from nvflare.collab.runtime.dispatch import prepare_for_remote_call
from nvflare.fuel.f3.cellnet.defs import CellChannel, MessageHeaderKey, MessagePropKey, ReturnCode
from nvflare.fuel.f3.message import Message
from nvflare.fuel.f3.streaming.stream_const import StreamHeaderKey
from nvflare.private.defs import CellMessageHeaderKeys, InternalFLContextKey, new_cell_message


def record(fl_ctx, name, data):
    run = Path(fl_ctx.get_workspace().get_run_dir(fl_ctx.get_job_id()))
    path = run / name
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data))
    pending.replace(path)


def collab_call(cell, target, name, caller, method="mutate"):
    return cell.send_request(
        channel=MSG_CHANNEL,
        topic=MSG_TOPIC,
        target=target,
        request=new_cell_message(
            {
                CallHeaderKey.PROTOCOL_VERSION: CALL_PROTOCOL_VERSION,
                CallHeaderKey.TARGET_NAME: f"{name}.client",
                CallHeaderKey.METHOD_NAME: method,
            },
            {
                ObjectCallKey.CALLER: caller,
                ObjectCallKey.TARGET_NAME: f"{name}.client",
                ObjectCallKey.METHOD_NAME: method,
            },
        ),
        timeout=3,
    )


class CollabProbe:
    def __init__(self, cell, fl_ctx, participants):
        self.cell, self.fl_ctx, self.participants = cell, fl_ctx, participants
        self.callers = []

    @publish
    def mutate(self):
        self.callers.append(get_call_context().caller)
        record(self.fl_ctx, "collab_calls.json", self.callers)
        return "mutated"

    @publish
    def is_holding(self):
        run = Path(self.fl_ctx.get_workspace().get_run_dir(self.fl_ctx.get_job_id()))
        return (run / "holding.json").exists()

    @publish
    def check_direct_auth(self):
        caller = get_call_context().caller
        target = next(fqcn for fqcn, name in self.participants.items() if name == caller)
        reply = self.cell.core_cell.send_request("auth_probe", "inspect", target, Message(), timeout=5)
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
        assert reply.payload["peer"] == self.cell.get_fqcn()
        return not reply.payload["has_auth"]

    @publish
    def roundtrip(self):
        caller = get_call_context().caller
        target = next(fqcn for fqcn, name in self.participants.items() if name == caller)
        reply = collab_call(self.cell, target, caller, "server")
        assert reply.payload[CallReplyKey.RESULT] == "mutated"
        return "roundtrip"


def prepare_probe(cell, fl_ctx, participants, executor):
    cell.core_cell.register_request_cb(
        "auth_probe",
        "inspect",
        lambda msg: Message(
            payload={
                "peer": msg.get_prop(MessagePropKey.ENDPOINT).name,
                "has_auth": any(
                    msg.get_header(key)
                    for key in (
                        CellMessageHeaderKeys.CLIENT_NAME,
                        CellMessageHeaderKeys.TOKEN,
                        CellMessageHeaderKeys.TOKEN_SIGNATURE,
                        CellMessageHeaderKeys.SSID,
                    )
                ),
            }
        ),
    )
    probe = CollabProbe(cell, fl_ctx, participants)
    app = ClientApp(probe)
    app.name = participants[cell.get_fqcn()]
    prepare_for_remote_call(cell, app, probe_logger, executor, participants)
    return probe


probe_logger = logging.getLogger(__name__)


class ControlExecutor(Executor):
    def execute(self, task_name, shareable, fl_ctx, abort_signal):
        if task_name == "attack":
            cell = fl_ctx.get_engine().get_cell()
            victim = shareable["victim"]
            assert victim != fl_ctx.get_job_id()
            target = f"server.{victim}"
            reply = cell.send_request(
                channel=CellChannel.SERVER_COMMAND,
                topic="abort",
                target=target,
                request=new_cell_message({}, Shareable()),
                timeout=10,
            )
            # Obtain the headers from an ordinary authenticated parent reply, without accessing its key.
            parent_reply = cell.send_request(
                channel=CellChannel.SERVER_PARENT_LISTENER,
                topic="get_clients",
                target="server",
                request=new_cell_message({CellMessageHeaderKeys.JOB_ID: fl_ctx.get_job_id()}, None),
                timeout=10,
            )
            assert parent_reply.get_header(MessageHeaderKey.RETURN_CODE) == "ok"
            credentials = {
                key: parent_reply.get_header(key)
                for key in (
                    CellMessageHeaderKeys.CLIENT_NAME,
                    CellMessageHeaderKeys.TOKEN,
                    CellMessageHeaderKeys.TOKEN_SIGNATURE,
                )
            }
            assert all(value is None for value in credentials.values())
            # Model credentials captured from an older deployment. Only the test's
            # server job supplies these; ordinary client-directed replies must not.
            credentials = shareable["captured_parent_credentials"]

            def replay_parent(request):
                if (
                    request.get_header(StreamHeaderKey.CHANNEL) == CellChannel.SERVER_COMMAND
                    and request.get_header(StreamHeaderKey.TOPIC) == "abort"
                ):
                    request.add_headers(credentials)
                    request.set_header(MessageHeaderKey.ORIGIN, "server")

            cell.core_cell.add_outgoing_request_filter("*", "*", replay_parent)
            replay = cell.send_request(
                channel=CellChannel.SERVER_COMMAND,
                topic="abort",
                target=target,
                request=new_cell_message({}, Shareable()),
                timeout=3,
            )
            # The same old server credential must not authorize a forged job origin
            # on the Collab stream channel, which is separate from command handling.
            victim_client = shareable["victim_client"]

            def forge_collab(request):
                if request.get_header(StreamHeaderKey.CHANNEL) == MSG_CHANNEL:
                    request.add_headers(credentials)
                    request.set_header(MessageHeaderKey.ORIGIN, f"server.{victim}")

            cell.core_cell.add_outgoing_request_filter("*", "*", forge_collab)
            collab_reply = collab_call(cell, victim_client, "site-2", "server")
            assert collab_reply.get_header(MessageHeaderKey.RETURN_CODE) != ReturnCode.OK
            # A sibling job on this site reaches its victim through the client
            # parent, without crossing the server's authentication filter.
            local_victim = f"{cell.get_fqcn().rsplit('.', 1)[0]}.{victim}"
            local_reply = collab_call(cell, local_victim, "site-1", "server")
            assert local_reply.get_header(MessageHeaderKey.RETURN_CODE) != ReturnCode.OK
            result = {
                "local_collab_replay_rc": local_reply.get_header(MessageHeaderKey.RETURN_CODE),
                "collab_replay_rc": collab_reply.get_header(MessageHeaderKey.RETURN_CODE),
                "parent_reply_route": [entry[0] for entry in parent_reply.get_header(MessageHeaderKey.ROUTE)],
                "replay_rc": replay.get_header(MessageHeaderKey.RETURN_CODE),
                "origin": cell.get_fqcn(),
                "target": target,
                "attacker_job": fl_ctx.get_job_id(),
                "victim_job": victim,
                "rc": reply.get_header(MessageHeaderKey.RETURN_CODE),
                "source": nvflare.__file__,
            }
            record(fl_ctx, "attack.json", result)
            return Shareable(result)
        run = Path(fl_ctx.get_workspace().get_run_dir(fl_ctx.get_job_id()))
        cell = fl_ctx.get_engine().get_cell()
        with ThreadPoolExecutor(max_workers=2) as executor:
            prepare_probe(cell, fl_ctx, shareable["participants"], executor)
            reply = collab_call(
                cell, f"server.{fl_ctx.get_job_id()}", "server", fl_ctx.get_identity_name(), "roundtrip"
            )
            assert reply.payload[CallReplyKey.RESULT] == "roundtrip"
            if cell.core_cell.connector_manager.adhoc_allowed:
                server_job = f"server.{fl_ctx.get_job_id()}"
                deadline = time.monotonic() + 30
                while True:
                    agent = cell.core_cell.agents.get(server_job)
                    if agent and agent.endpoint.name == server_job:
                        break
                    assert time.monotonic() < deadline, "ad-hoc server-job connection not established"
                    time.sleep(0.1)
                direct_reply = cell.core_cell.send_request("auth_probe", "inspect", server_job, Message(), timeout=5)
                assert direct_reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
                assert direct_reply.get_prop(MessagePropKey.ENDPOINT).name == server_job
                assert not any(
                    direct_reply.get_header(key)
                    for key in (
                        CellMessageHeaderKeys.CLIENT_NAME,
                        CellMessageHeaderKeys.TOKEN,
                        CellMessageHeaderKeys.TOKEN_SIGNATURE,
                        CellMessageHeaderKeys.SSID,
                    )
                )
                checked = collab_call(cell, server_job, "server", fl_ctx.get_identity_name(), "check_direct_auth")
                assert checked.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
                assert checked.payload[CallReplyKey.RESULT] is True
                record(fl_ctx, "adhoc_auth.json", {"request_no_auth": True, "reply_no_auth": True})
            if shareable.get("peer") and fl_ctx.get_identity_name() == "site-1":
                target = next(fqcn for fqcn, name in shareable["participants"].items() if name == "site-2")
                deadline = time.monotonic() + 30
                while True:
                    # A lost reply can follow a successful call. Only retry the read-only probe.
                    reply = collab_call(cell, target, "site-2", "site-1", "is_holding")
                    if (
                        reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
                        and reply.payload[CallReplyKey.RESULT]
                    ):
                        break
                    assert time.monotonic() < deadline, reply.headers
                    time.sleep(0.2)
                reply = collab_call(cell, target, "site-2", "site-1")
                assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK, reply.headers
                assert reply.payload[CallReplyKey.RESULT] == "mutated"
            record(fl_ctx, "holding.json", {"job": fl_ctx.get_job_id(), "pid": os.getpid(), "source": nvflare.__file__})
            while not abort_signal.triggered and not (run / "release").exists():
                time.sleep(0.1)
        return Shareable({"job": fl_ctx.get_job_id(), "aborted": abort_signal.triggered})


class ControlController(Controller):
    def __init__(self, victim=""):
        super().__init__()
        self.victim = victim

    def start_controller(self, fl_ctx):
        pass

    def control_flow(self, abort_signal, fl_ctx):
        with ThreadPoolExecutor(max_workers=2) as executor:
            self._control_flow(abort_signal, fl_ctx, executor)

    def _control_flow(self, abort_signal, fl_ctx, executor):
        cell = fl_ctx.get_engine().get_cell()
        participants = {f"server.{fl_ctx.get_job_id()}": "server"}
        participants.update(
            {f"{c.get_fqcn()}.{fl_ctx.get_job_id()}": c.name for c in fl_ctx.get_engine().get_clients()}
        )
        prepare_probe(cell, fl_ctx, participants, executor)
        record(fl_ctx, "running.json", {"job": fl_ctx.get_job_id(), "pid": os.getpid(), "source": nvflare.__file__})
        data = Shareable(
            {"victim": self.victim, "participants": participants, "peer": not self.victim and len(participants) == 3}
        )
        if self.victim:
            cell = fl_ctx.get_engine().get_cell()
            parent_reply = cell.send_request(
                CellChannel.SERVER_PARENT_LISTENER,
                "get_clients",
                "server",
                new_cell_message({CellMessageHeaderKeys.JOB_ID: fl_ctx.get_job_id()}, None),
                timeout=10,
            )
            data["victim_client"] = f"site-2.{self.victim}"
            data["captured_parent_credentials"] = {
                key: parent_reply.get_header(key)
                for key in (
                    CellMessageHeaderKeys.CLIENT_NAME,
                    CellMessageHeaderKeys.TOKEN,
                    CellMessageHeaderKeys.TOKEN_SIGNATURE,
                )
            }
            assert data["captured_parent_credentials"][CellMessageHeaderKeys.TOKEN_SIGNATURE]
        task = Task("attack" if self.victim else "hold", data, timeout=90, result_received_cb=self.received)
        self.broadcast_and_wait(task, fl_ctx, min_responses=len(participants) - 1, abort_signal=abort_signal)
        if self.victim:
            cell = fl_ctx.get_engine().get_cell()

            def claim_parent(request):
                if (
                    request.get_header(StreamHeaderKey.CHANNEL) == CellChannel.SERVER_COMMAND
                    and request.get_header(StreamHeaderKey.TOPIC) == "abort"
                ):
                    request.set_header(MessageHeaderKey.ORIGIN, "server")

            # Keep the job's real signed token; change only the claimed sender after transport stamping.
            cell.core_cell.add_outgoing_request_filter("*", "*", claim_parent)
            reply = cell.send_request(
                channel=CellChannel.SERVER_COMMAND,
                topic="abort",
                target=f"server.{self.victim}",
                request=new_cell_message({}, Shareable()),
                timeout=3,
            )
            record(
                fl_ctx,
                "forged_origin.json",
                {"sender": cell.get_fqcn(), "rc": reply.get_header(MessageHeaderKey.RETURN_CODE)},
            )

    def received(self, client_task, fl_ctx):
        record(fl_ctx, "received.json", {k: v for k, v in client_task.result.items() if k != ReservedHeaderKey.HEADERS})

    def stop_controller(self, fl_ctx):
        pass


_CCWF_WORKFLOWS = ("swarm", "executor")
_CCWF_SHARE_RESULT = f"{Constant.TOPIC_SHARE_RESULT}.swarm"
_CCWF_STATE = "ccwf-test-state"


class CcwfTerminationProbe(Executor):
    """Keep real CCWF handlers and job transport, with a small in-memory learning task."""

    def execute(self, task_name, shareable, fl_ctx, abort_signal):
        engine = fl_ctx.get_engine()
        if task_name == "ccwf-setup":
            swarm = SwarmClientController()
            swarm.config = {Constant.RESULT_CLIENTS: []}
            swarm.best_result = Learnable({"weights": [1]})
            assert swarm.set_learn_task(Shareable(), fl_ctx)
            self.workflows = {"swarm": swarm, "executor": ClientControllerExecutor(["test"])}
            for workflow_id, controller in self.workflows.items():
                controller.workflow_id = workflow_id
                engine.register_aux_message_handler(
                    topic_for_end_workflow(workflow_id), controller._process_end_workflow
                )
            engine.register_aux_message_handler(_CCWF_SHARE_RESULT, swarm._process_share_result)
            engine.register_aux_message_handler(_CCWF_STATE, self._get_state)
            return make_reply(AppReturnCode.OK)

        if task_name == "ccwf-peer":
            job_id = fl_ctx.get_job_id()
            cell = engine.get_cell()
            denied = {}
            for workflow_id in _CCWF_WORKFLOWS:
                request = Shareable()
                request.set_peer_props(
                    {
                        ReservedKey.IDENTITY_NAME: "server",
                        ReservedKey.RUN_NUM: job_id,
                        InternalFLContextKey.TRUSTED_AUX_ORIGIN: f"server.{job_id}",
                    }
                )
                response = cell.send_request(
                    channel=CellChannel.AUX_COMMUNICATION,
                    topic=topic_for_end_workflow(workflow_id),
                    target=shareable["target"],
                    request=Message(payload=request),
                    timeout=10,
                )
                assert response.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
                denied[workflow_id] = response.payload.get_return_code()
            result = engine.send_aux_request(
                targets=["site-1"], topic=_CCWF_SHARE_RESULT, request=Shareable(), timeout=10, fl_ctx=fl_ctx
            )
            return Shareable({"peer_end": denied, "peer_share_result": result["site-1"].get_return_code()})

        return make_reply(AppReturnCode.TASK_UNKNOWN)

    def _get_state(self, topic, request, fl_ctx):
        return Shareable(
            {
                "stopped": {name: c.asked_to_stop for name, c in self.workflows.items()},
                "finalized": {name: c.workflow_done for name, c in self.workflows.items()},
                "aborted": self.workflows["swarm"].learn_task.abort_signal.triggered,
            }
        )


class CcwfTerminationController(Controller):
    def __init__(self, check_ad_hoc_route=False):
        super().__init__()
        self.check_ad_hoc_route = check_ad_hoc_route

    def start_controller(self, fl_ctx):
        pass

    def stop_controller(self, fl_ctx):
        pass

    def control_flow(self, abort_signal, fl_ctx):
        def run_task(site, name, data=None):
            replies = {}

            def collect(client_task, fl_ctx):
                replies[site] = client_task.result

            task = Task(name, Shareable(data or {}), timeout=30, result_received_cb=collect)
            self.broadcast_and_wait(task, fl_ctx, targets=[site], abort_signal=abort_signal)
            assert site in replies, f"{site} did not reply to {name}: {task.completion_status}"
            return replies[site]

        engine = fl_ctx.get_engine()
        assert run_task("site-1", "ccwf-setup").get_return_code() == AppReturnCode.OK
        target = f"{engine.get_client_from_name('site-1').get_fqcn()}.{fl_ctx.get_job_id()}"
        peer = run_task("site-2", "ccwf-peer", {"target": target})

        def read_state():
            replies = engine.send_aux_request(
                targets=["site-1"], topic=_CCWF_STATE, request=Shareable(), timeout=10, fl_ctx=fl_ctx
            )
            return replies["site-1"]

        before = read_state()
        next_hop = None
        if self.check_ad_hoc_route:
            cell = engine.get_cell()
            deadline = time.monotonic() + 15
            while not cell.is_cell_connected(target):
                assert time.monotonic() < deadline, "direct client connection did not establish"
                time.sleep(0.1)
            error, endpoint = cell.core_cell._find_endpoint(target, Message())
            assert not error, error
            next_hop = endpoint.name

        server = {}
        for workflow_id in _CCWF_WORKFLOWS:
            replies = engine.send_aux_request(
                targets=["site-1"],
                topic=topic_for_end_workflow(workflow_id),
                request=Shareable(),
                timeout=10,
                fl_ctx=fl_ctx,
            )
            server[workflow_id] = replies["site-1"].get_return_code()
        after = read_state()

        def result_fields(reply):
            return {k: v for k, v in reply.items() if k != ReservedHeaderKey.HEADERS}

        record(
            fl_ctx,
            "ccwf_termination.json",
            {
                "target": target,
                "next_hop": next_hop,
                "peer": result_fields(peer),
                "server": server,
                "before": result_fields(before),
                "after": result_fields(after),
            },
        )
