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

"""Exercise the course controllers in process with a simulated broadcast boundary."""

import runpy
from pathlib import Path
from unittest.mock import Mock

import pytest

from nvflare.apis.client import Client
from nvflare.apis.controller_spec import ClientTask, TaskCompletionStatus
from nvflare.apis.fl_constant import ReturnCode
from nvflare.apis.shareable import make_reply
from nvflare.apis.signal import Signal

COURSE = Path(__file__).resolve().parents[3] / "examples/tutorials/self-paced-training"
SITES = ["north", "south", "east", "west"]


def lesson(section, module):
    return runpy.run_path(str(next(COURSE.glob(f"part-4_*/chapter-9_*/{section}_*/code/{module}.py"))))


@pytest.fixture
def context():
    ctx = Mock()
    ctx.get_engine.return_value.get_clients.return_value = [Client(name, "") for name in SITES]
    return ctx


@pytest.mark.parametrize("section, name", [("09.1", "ReadyController"), ("09.3", "PeerController")])
def test_all_named_sites_participate(section, name, context):
    controller = lesson(section, "server")[name]()
    controller.start_controller(context)
    controller.log_info = Mock()

    def broadcast(task, **kwargs):
        assert set(kwargs["targets"]) == set(SITES)
        if name == "PeerController":
            assert set(task.data["sites"]) == set(SITES)
        for site in context.get_engine().get_clients():
            reply = ClientTask(site, task)
            reply.result = make_reply(ReturnCode.OK)
            task.result_received_cb(reply, context)
        task.completion_status = TaskCompletionStatus.OK

    controller.broadcast_and_wait = broadcast
    controller.control_flow(Signal(), context)
    assert controller.completed == set(SITES)


@pytest.mark.parametrize("missing_site", [False, True])
def test_count_requires_every_named_site(context, missing_site):
    controller = lesson("09.2", "server")["CountController"](threshold=10)
    executor = lesson("09.2", "client")["CountExecutor"]()
    controller.start_controller(context)
    controller.log_info = Mock()

    def broadcast(task, **kwargs):
        assert set(kwargs["targets"]) == set(SITES)
        for site in context.get_engine().get_clients():
            if missing_site and site.name == "west":
                continue
            context.get_identity_name.return_value = site.name
            reply = ClientTask(site, task)
            reply.result = executor.execute(task.name, task.data, context, Signal())
            task.result_received_cb(reply, context)
        task.completion_status = TaskCompletionStatus.TIMEOUT if missing_site else TaskCompletionStatus.OK

    controller.broadcast_and_wait = broadcast
    if missing_site:
        with pytest.raises(RuntimeError, match="west"):
            controller.control_flow(Signal(), context)
        assert not any("Payments at or above" in call.args[1] for call in controller.log_info.call_args_list)
    else:
        controller.control_flow(Signal(), context)
        controller.log_info.assert_called_with(context, "Payments at or above 10 = 40")


@pytest.mark.parametrize("failed_task", ["hello", "say_hello", "reply"])
@pytest.mark.parametrize("failure", ["timeout", "executor"])
def test_failed_greeting_stops_the_sequence(context, failed_task, failure):
    controller = lesson("09.2", "server")["HelloController"]()
    sent = []

    def broadcast(task, **kwargs):
        sent.append(task.name)
        task.completion_status = TaskCompletionStatus.OK
        if task.name != failed_task:
            return
        if failure == "timeout":
            task.completion_status = TaskCompletionStatus.TIMEOUT
        elif task.result_received_cb:
            reply = ClientTask(context.get_engine().get_clients()[0], task)
            reply.result = make_reply(ReturnCode.EXECUTION_EXCEPTION)
            # The workflow communicator records callback failures on the task.
            try:
                task.result_received_cb(reply, context)
            except RuntimeError as exc:
                task.exception = exc
                task.completion_status = TaskCompletionStatus.ERROR

    controller.broadcast_and_wait = broadcast
    with pytest.raises(RuntimeError, match=failed_task):
        controller.control_flow(Signal(), context)
    assert sent[-1] == failed_task
