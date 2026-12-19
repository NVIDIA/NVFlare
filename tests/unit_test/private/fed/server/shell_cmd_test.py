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

import shlex
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nvflare.fuel.hci.cmd_arg_utils import split_to_args
from nvflare.fuel.hci.conn import Connection
from nvflare.fuel.hci.server.authz import PreAuthzReturnCode
from nvflare.fuel.hci.server.constants import ConnProps
from nvflare.private.admin_defs import Message
from nvflare.private.defs import RequestHeader, SysCommandTopic
from nvflare.private.fed.client import shell_cmd as client_shell_cmd
from nvflare.private.fed.server import shell_cmd as server_shell_cmd
from nvflare.private.fed.server.message_send import ClientReply
from nvflare.private.fed.server.server_engine_internal_spec import ServerEngineInternalSpec


@pytest.fixture
def grep():
    return next(spec for spec in server_shell_cmd.ShellCommandModule().get_spec().cmd_specs if spec.name == "grep")


@pytest.mark.parametrize(
    "operands, expected",
    [
        (""""'-literal'" startup/start.sh""", ["--", "'-literal'", "startup/start.sh"]),
        ('"two words" -in run.log', ["-n", "-i", "--", "two words", "run.log"]),
        ("-12 run.log", ["--", "-12", "run.log"]),
        ("-- -n -run.log", ["--", "-n", "-run.log"]),
        ('"" run.log', ["--", "", "run.log"]),
    ],
)
def test_server_grep_passes_validated_operands_to_process(grep, monkeypatch, operands, expected):
    execute = Mock(return_value="match")
    monkeypatch.setattr(server_shell_cmd, "execute_command_directly", execute)
    conn = Connection()
    args = split_to_args(f"grep server {operands}")

    assert grep.authz_func(conn, args) == PreAuthzReturnCode.REQUIRE_AUTHZ
    grep.handler_func(conn, args)

    execute.assert_called_once_with(["grep", *expected])
    assert "match" in conn.close()


def test_server_head_passes_validated_arguments_to_process(monkeypatch):
    execute = Mock(return_value="log excerpt")
    monkeypatch.setattr(server_shell_cmd, "execute_command_directly", execute)
    head = next(spec for spec in server_shell_cmd.ShellCommandModule().get_spec().cmd_specs if spec.name == "head")
    conn = Connection()
    args = split_to_args("head server -n 20 -- -run.log")

    assert head.authz_func(conn, args) == PreAuthzReturnCode.REQUIRE_AUTHZ
    head.handler_func(conn, args)

    execute.assert_called_once_with(["head", "-n", "20", "--", "-run.log"])


@pytest.mark.parametrize(
    "operands, error",
    [
        ("-r search run.log", "unrecognized arguments"),
        ("search server.key", "Only files with the following extensions"),
        ("search ../run.log", ".. in path name is not allowed"),
        ("search first.log second.log", "only one file is allowed"),
    ],
)
def test_grep_still_rejects_unsupported_flags_and_files(grep, operands, error):
    conn = Connection()

    assert grep.authz_func(conn, split_to_args(f"grep server {operands}")) == PreAuthzReturnCode.ERROR
    assert error in conn.close()


def test_forwarded_grep_preserves_quotes_and_client_authorization(grep, monkeypatch):
    execute = Mock(return_value="client match")
    monkeypatch.setattr(client_shell_cmd, "execute_command_directly", execute)
    processor = client_shell_cmd.ShellCommandProcessor()
    engine = Mock(spec=ServerEngineInternalSpec)
    engine.validate_targets.return_value = ([SimpleNamespace(token="site-token")], [])
    server = Mock(timeout=10)
    server.send_request_to_client.side_effect = lambda req, token, timeout_secs: ClientReply(
        token, "site-1", req, processor.process(req, None)
    )
    conn = Connection(app_ctx=engine, props={ConnProps.ADMIN_SERVER: server, ConnProps.CMD_ENTRY: grep})
    args = split_to_args("""grep site-1 -b "'-literal'" run.log""")

    assert grep.authz_func(conn, args) == PreAuthzReturnCode.OK
    grep.handler_func(conn, args)

    request, token = server.send_request_to_client.call_args.args
    assert token == "site-token"
    assert request.get_header(RequestHeader.REQUIRE_AUTHZ) == "true"
    expected = ["grep", "-b", "--", "'-literal'", "run.log"]
    assert shlex.split(request.body) == expected
    execute.assert_called_once_with(expected)
    assert "client match" in conn.close()


def test_client_grep_marks_operands_from_a_legacy_server(monkeypatch):
    execute = Mock(return_value="legacy client match")
    monkeypatch.setattr(client_shell_cmd, "execute_command_directly", execute)
    request = Message(topic=SysCommandTopic.SHELL, body="grep -12 run.log")

    reply = client_shell_cmd.ShellCommandProcessor().process(request, None)

    execute.assert_called_once_with(["grep", "--", "-12", "run.log"])
    assert reply.body == "legacy client match"
