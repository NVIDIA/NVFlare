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

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nvflare.apis.fl_constant import ReservedKey, ReturnCode
from nvflare.apis.shareable import Shareable
from nvflare.app_common.ccwf.client_controller_executor import ClientControllerExecutor
from nvflare.app_common.ccwf.common import topic_for_end_workflow
from nvflare.app_common.ccwf.swarm_client_ctl import SwarmClientController
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, MessagePropKey
from nvflare.fuel.f3.cellnet.defs import ReturnCode as CellReturnCode
from nvflare.fuel.f3.drivers.connector_info import Mode
from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.endpoint import Endpoint
from nvflare.fuel.f3.message import Message
from nvflare.private.aux_runner import AuxRunner
from nvflare.private.defs import InternalFLContextKey
from nvflare.private.fed.client.command_agent import CommandAgent
from tests.unit_test.fl_context_helper import make_fl_context


@pytest.mark.parametrize("controller_type", [SwarmClientController, ClientControllerExecutor])
@pytest.mark.parametrize(
    "origin,endpoint,security,job_id,workflow_id,allowed",
    [
        ("server.job-1", "server.job-1", "mtls", "job-1", "workflow", True),
        ("server.job-1", "relay.site-2", "mtls", "job-1", "workflow", True),
        ("server.job-1", "server", "mtls", "job-1", "workflow", True),
        ("relay.site-1.job-1", "relay.site-2", "mtls", "job-1", "workflow", False),
        ("server.job-1", "relay.site-1.job-1", "mtls", "job-1", "workflow", False),
        ("server.job-1", "server.job-1", "tls", "job-1", "workflow", False),
        ("server.job-2", "server", "mtls", "job-1", "workflow", False),
        ("server", "server", "mtls", "job-1", "workflow", False),
        ("server.job-1", None, None, "job-1", "workflow", False),
        (None, "server", "mtls", "job-1", "workflow", False),
        ("server.job-1", "server", "mtls", None, "workflow", False),
        ("server.job-1", "server", "mtls", "job-1", "another-workflow", False),
    ],
    ids=[
        "direct-job",
        "via-client-parent",
        "via-server",
        "peer-with-forged-properties",
        "forged-origin",
        "unverified-listener",
        "wrong-job",
        "root-only",
        "missing-endpoint",
        "missing-origin",
        "missing-local-job",
        "stale-workflow-topic",
    ],
)
def test_aux_workflow_end_requires_trusted_server_job(
    controller_type, origin, endpoint, security, job_id, workflow_id, allowed
):
    controller = controller_type() if controller_type is SwarmClientController else controller_type(["controller"])
    controller.workflow_id = workflow_id
    controller.fire_event = Mock()
    if controller_type is SwarmClientController:
        controller._abort_current_task = Mock()

    topic = topic_for_end_workflow("workflow")
    engine = Mock()
    fl_ctx = make_fl_context(engine=engine, identity_name="site-2", run_num=job_id)
    fl_ctx.put(InternalFLContextKey.TRUSTED_AUX_ORIGIN, "server.job-1", private=False, sticky=True)
    engine.new_context.return_value = fl_ctx
    runner = AuxRunner(engine)
    runner.register_aux_message_handler(topic, controller._process_end_workflow)
    engine.dispatch = runner.dispatch
    agent = CommandAgent(Mock(cell=Mock(get_fqcn=Mock(return_value="relay.site-2.job-1"))))
    agent.engine = engine

    payload = Shareable()
    payload.set_peer_props(
        {
            ReservedKey.IDENTITY_NAME: "server",
            ReservedKey.RUN_NUM: "job-1",
            InternalFLContextKey.TRUSTED_AUX_ORIGIN: "server.job-1",
        }
    )
    request = Message(headers={MessageHeaderKey.TOPIC: topic, MessageHeaderKey.ORIGIN: origin}, payload=payload)
    if endpoint is not None:
        request.set_prop(MessagePropKey.ENDPOINT, Endpoint(endpoint))
        request.set_prop(
            MessagePropKey.CONNECTION,
            SimpleNamespace(
                connector=SimpleNamespace(
                    mode=Mode.PASSIVE,
                    params={DriverParams.SCHEME.value: "stcp", DriverParams.CONNECTION_SECURITY.value: security},
                )
            ),
        )

    response = agent.aux_communication(request)
    assert response.get_header(MessageHeaderKey.RETURN_CODE) == CellReturnCode.OK
    assert response.payload.get_return_code() == (ReturnCode.OK if allowed else CellReturnCode.UNAUTHENTICATED)
    assert controller.asked_to_stop is allowed
    assert controller.workflow_done is allowed
    assert controller.fire_event.call_count == int(allowed)
    if controller_type is SwarmClientController:
        assert controller._abort_current_task.call_count == int(allowed)
    assert InternalFLContextKey.TRUSTED_AUX_ORIGIN not in response.payload.get_peer_context().get_all_public_props()
