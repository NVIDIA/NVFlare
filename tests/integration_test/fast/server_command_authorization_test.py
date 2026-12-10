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

"""Two real jobs, distinct owners/sites, normal provisioning, enrollment and secure transport."""

import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest
import yaml

import nvflare
from nvflare.apis.fl_constant import AdminCommandNames
from nvflare.apis.fl_constant import ReturnCode as AppReturnCode
from nvflare.fuel.f3.cellnet.defs import ReturnCode
from nvflare.fuel.flare_api.api_spec import AuthorizationError
from nvflare.fuel.flare_api.flare_api import new_secure_session
from nvflare.fuel.hci.client.api_status import APIStatus
from nvflare.fuel.utils.network_utils import get_open_ports
from nvflare.job_config.api import FedJob
from nvflare.lighter.prov_utils import prepare_builders
from nvflare.lighter.provision import prepare_project
from nvflare.lighter.provisioner import Provisioner
from nvflare.lighter.utils import update_storage_locations
from tests.process_test_utils import OwnedProcesses, process_running, wait_for_processes


def wait_for(check, description, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(0.2)
    raise AssertionError(f"timed out waiting for {description}")


# Each case provisions and runs a full secure federation (~1.5 min). Keep the cases that
# reach distinct code: nested relays (a superset of direct and one-relay routing), plain
# TLS, and ad hoc connections.
@pytest.fixture(
    params=[(2, "mtls"), (0, "tls"), (0, "mtls", True)],
    ids=["nested-mtls", "direct-tls", "adhoc-mtls"],
)
def federation(tmp_path, monkeypatch, request):
    via_relay, connection_security = request.param[:2]
    adhoc = len(request.param) == 3
    repo = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(repo / "tests/integration_test/data/server_command"))
    module = importlib.import_module("control_job")
    source = Path(nvflare.__file__).resolve().parent.parent
    env = dict(
        os.environ, PYTHONPATH=str(source), PATH=f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"
    )
    project = yaml.safe_load((repo / "tests/integration_test/data/projects/client_api.yml").read_text())
    project["name"] = "server_command_authorization"
    project["connection_security"] = connection_security
    project["participants"].extend(
        {"name": name, "type": "admin", "org": "nvidia", "role": "lead"}
        for name in ["victim@test.org", "attacker@test.org"]
    )
    server = project["participants"][0]
    server["fed_learn_port"], server["admin_port"] = get_open_ports(2)
    for participant in project["participants"]:
        if participant["type"] in ["server", "client"]:
            participant["listening_host"] = {
                "scheme": "stcp",
                "default_host": "localhost",
                "connection_security": connection_security,
            }
    for depth in range(1, via_relay + 1):
        relay = {
            "name": f"relay-{depth}",
            "type": "relay",
            "org": "nvidia",
            "listening_host": {
                "scheme": "stcp",
                "default_host": "localhost",
                "port": get_open_ports(1)[0],
                "connection_security": connection_security,
            },
        }
        if depth > 1:
            relay["connect_to"] = {"name": f"relay-{depth - 1}", "connection_security": connection_security}
        project["participants"].append(relay)
    if via_relay:
        project["participants"][1]["connect_to"] = {
            "name": f"relay-{via_relay}",
            "connection_security": connection_security,
        }
    Provisioner(str(tmp_path), prepare_builders(project)).provision(prepare_project(project))
    kits = tmp_path / project["name"] / "prod_00"
    for name in ["localhost", "site-1", "site-2"]:
        comm_path = kits / name / "local/comm_config.json"
        comm_config = json.loads(comm_path.read_text())
        if adhoc:
            comm_config["allow_adhoc_conns"] = True
            comm_config["adhoc"] = {"scheme": "stcp", "resources": {"connection_security": connection_security}}
            comm_path.write_text(json.dumps(comm_config))
        internal = comm_config["internal"]
        assert internal["scheme"] == "stcp"
        assert internal["resources"]["connection_security"] == connection_security
    update_storage_locations(str(kits / "localhost/local"), str(tmp_path))
    processes, streams, sessions = OwnedProcesses(), [], []
    server_process = None
    server_launch = None
    try:
        sites = [("localhost", "server")]
        sites.extend((f"relay-{depth}", "relay") for depth in range(1, via_relay + 1))
        sites.extend([("site-1", "client"), ("site-2", "client")])
        for name, kind in sites:
            workspace = kits / name
            stream = (tmp_path / f"{name}.stdout").open("w")
            streams.append(stream)
            command = [
                sys.executable,
                "-u",
                "-m",
                f"nvflare.private.fed.app.{kind}.{kind if kind == 'relay' else kind + '_train'}",
                "-m",
                str(workspace),
                "-s",
                f"fed_{kind}.json",
                "--set",
                "secure_train=true",
                "config_folder=config",
                "org=nvidia",
            ]
            if kind == "client":
                command.append(f"uid={name}")
            process = processes.start(command, cwd=workspace, env=env, stdout=stream, stderr=subprocess.STDOUT)
            if kind == "server":
                server_process = process
                server_launch = (command, workspace, stream)
        for name in ["victim@test.org", "attacker@test.org"]:
            sessions.append(
                new_secure_session(name, str(kits / name), timeout=45, command_timeout=15, auto_login_max_tries=1)
            )
            processes.callbacks.append(sessions[-1].close)
        victim, attacker = sessions
        wait_for(lambda: len(victim.get_system_info().client_info) == 2, "two enrolled clients")

        def restart_server():
            server_process.terminate()
            server_process.wait(timeout=15)
            command, workspace, stream = server_launch
            processes.start(command, cwd=workspace, env=env, stdout=stream, stderr=subprocess.STDOUT)

        yield kits, module, victim, attacker, via_relay, restart_server, adhoc
    finally:
        try:
            processes.close()
        finally:
            for stream in streams:
                stream.close()


def submit(kits, module, session, name, site, victim=""):
    job = FedJob(name=name, min_clients=1)
    job.to(module.ControlController(victim=victim), "server")
    job.to(module.ControlExecutor(), site, tasks=["attack" if victim else "hold"])
    if name == "victim":
        job.to(module.ControlExecutor(), "site-1", tasks=["hold"])
    path = kits.parent / "exports" / name
    job.export_job(str(path))
    return session.submit_job(str(path / name))


def status(session, job):
    return session.get_job_meta(job)["status"]


def holding(kits, job, session, site="site-2"):
    run = kits / site / job
    wait_for(lambda: (run / "holding.json").exists(), f"victim task running: {job}")
    assert status(session, job) == "RUNNING"
    assert (kits / "localhost" / job / "running.json").exists()
    return run


def runner_aborted(result_dir):
    return any("asked to abort - triggered abort_signal" in p.read_text() for p in result_dir.rglob("log.txt"))


def nested_relay_peers(session):
    reply = session.do_command("cellnet.peers relay-1.relay-2")
    text = json.dumps(reply)
    return "relay-1.relay-2.site-1" in text and "Total Agents:" in text


@pytest.mark.timeout(300)
def test_enrolled_job_cannot_control_another_server_job(federation, tmp_path, monkeypatch):
    kits, module, victim_session, attacker_session, via_relay, restart_server, adhoc = federation
    if via_relay == 2:
        assert nested_relay_peers(victim_session), "nested relay must answer root's NetAgent query before restart"
    victim = submit(kits, module, victim_session, "victim", "site-2")
    run = holding(kits, victim, victim_session)
    peer_run = holding(kits, victim, victim_session, "site-1")
    if adhoc:
        assert json.loads((run / "adhoc_auth.json").read_text()) == {"request_no_auth": True, "reply_no_auth": True}
    local_calls_before = json.loads((peer_run / "collab_calls.json").read_text())
    assert sorted(json.loads((run / "collab_calls.json").read_text())) == ["server", "site-1"]
    evidence = {
        "source": str(Path(nvflare.__file__).resolve()),
        "victim_job": victim,
        "before": status(victim_session, victim),
    }
    server_run = kits / "localhost" / victim
    server_started = json.loads((server_run / "running.json").read_text())
    client_started = json.loads((run / "holding.json").read_text())
    evidence["server_source"] = str(Path(server_started["source"]).resolve())
    evidence["victim_client_source"] = str(Path(client_started["source"]).resolve())
    assert evidence["server_source"] == evidence["victim_client_source"] == evidence["source"]
    server_pid = server_started["pid"]
    assert psutil.pid_exists(server_pid)
    # Same policy applies to both lead users: managing somebody else's job is denied.
    with pytest.raises(AuthorizationError) as denied:
        attacker_session.abort_job(victim)
    evidence["admin_denial"] = str(denied.value)
    assert status(victim_session, victim) == "RUNNING"
    attacker = submit(kits, module, attacker_session, "attacker", "site-1", victim)
    attack_file = kits / "site-1" / attacker / "attack.json"
    wait_for(attack_file.exists, "attack reply")
    attack = json.loads(attack_file.read_text())
    assert attack["local_collab_replay_rc"] != ReturnCode.OK
    assert json.loads((peer_run / "collab_calls.json").read_text()) == local_calls_before
    evidence["attack"] = attack
    assert str(Path(attack["source"]).resolve()) == evidence["source"]
    relay_prefix = "".join(f"relay-{depth}." for depth in range(1, via_relay + 1))
    assert attack["origin"] == f"{relay_prefix}site-1.{attacker}"
    assert ("relay-1" in attack["parent_reply_route"]) is bool(via_relay)
    assert attack["target"] == f"server.{victim}"
    assert victim != attacker
    wait_for(lambda: status(attacker_session, attacker) == "FINISHED:COMPLETED", "attacker task/update completion")
    attacker_result = Path(attacker_session.download_job_result(attacker))
    evidence["forged_origin"] = json.loads(next(attacker_result.rglob("forged_origin.json")).read_text())
    assert evidence["forged_origin"]["sender"] == f"server.{attacker}"
    rejection = "rejected message: origin does not belong to sending peer"
    evidence["forged_origin_rejected"] = rejection in (kits / "localhost/log.txt").read_text()
    rejection = "rejected message: origin does not belong to sending peer"
    evidence["server_credential_replay_rejected"] = rejection in (kits / "localhost/log.txt").read_text()
    if (
        attack["rc"] == ReturnCode.AUTHENTICATION_ERROR
        and evidence["forged_origin_rejected"]
        and evidence["server_credential_replay_rejected"]
    ):
        assert status(victim_session, victim) == "RUNNING"
        assert sorted(json.loads((run / "collab_calls.json").read_text())) == ["server", "site-1"]
        (run / "release").touch()
        (peer_run / "release").touch()
    evidence["after"] = wait_for(
        lambda: (s if (s := status(victim_session, victim)).startswith("FINISHED:") else None), "victim terminal state"
    )
    wait_for(lambda: not psutil.pid_exists(server_pid), "victim server process exit")
    evidence["server_process_exited"] = True
    result_dir = Path(victim_session.download_job_result(victim))
    evidence["victim_result_received"] = bool(list(result_dir.rglob("received.json")))
    evidence["runner_aborted"] = runner_aborted(result_dir)
    # Authorized owner -> admin server -> parent server -> server-job abort must still work.
    authorized = submit(kits, module, victim_session, "authorized-abort", "site-1")
    holding(kits, authorized, victim_session, "site-1")
    evidence["authorized_job"] = authorized
    victim_session.abort_job(authorized)
    evidence["authorized_abort"] = wait_for(
        lambda: (s if (s := status(victim_session, authorized)).startswith("FINISHED:") else None), "authorized abort"
    )
    authorized_result = Path(victim_session.download_job_result(authorized))
    evidence["authorized_runner_aborted"] = runner_aborted(authorized_result)
    (tmp_path / "evidence.json").write_text(json.dumps(evidence, indent=2))
    print(json.dumps(evidence, indent=2))
    assert evidence["authorized_abort"] == "FINISHED:ABORTED"
    assert evidence["authorized_runner_aborted"] is True
    assert attack["rc"] == ReturnCode.AUTHENTICATION_ERROR
    assert attack["collab_replay_rc"] != ReturnCode.OK
    assert evidence["forged_origin_rejected"] is True
    assert evidence["server_credential_replay_rejected"] is True
    assert evidence["runner_aborted"] is False
    assert evidence["after"] == "FINISHED:COMPLETED"
    received = json.loads(next(result_dir.rglob("received.json")).read_text())
    assert received["job"] == victim and received["aborted"] is False
    # Drop the live transport without restarting the server. The next ordinary
    # command must reauthenticate and log in without an explicit try_connect.
    old_cell = victim_session.api.cell
    reconnect = victim_session.api._cell_auth_monitor.reconnected
    old_cell.core_cell.communicator.remove_endpoint("server")
    wait_for(reconnect.is_set, "admin reconnection after transport loss")
    # Registration and CERT_LOGIN succeed, but simulate one missing command-list
    # reply. An ordinary retry must recover even with the new monitor unset and
    # server_sess_active false, without another transport READY event.
    with monkeypatch.context() as patcher:
        patcher.setattr(victim_session.api, "_get_command_list_from_server", lambda: False)
        failed = victim_session.api.do_command(f"{AdminCommandNames.CHECK_STATUS} server")
        assert failed["status"] == APIStatus.ERROR_RUNTIME
    assert not victim_session.api.server_sess_active
    assert not victim_session.api._cell_auth_monitor.reconnected.is_set()
    assert len(victim_session.get_system_info().client_info) == 2
    assert victim_session.api.cell is not old_cell
    # Same-key restart loses server-side token registrations. Existing admin
    # sessions must recover from the ordinary command path without explicit login.
    restart_server()
    wait_for(lambda: victim_session.api._cell_auth_monitor.reconnected.is_set(), "admin transport reconnection")
    wait_for(
        lambda: len(victim_session.get_system_info().client_info) == 2,
        "client/relay recovery after restart",
        timeout=90,
    )
    if via_relay == 2:
        # Its parent never disconnects, so recovery must not rely on READY events.
        wait_for(lambda: nested_relay_peers(victim_session), "nested relay NetAgent recovery", timeout=90)


@pytest.mark.timeout(40)
def test_process_ownership_survives_early_parent_exit(tmp_path):
    ready = tmp_path / "child.pid"
    child = None
    try:
        with OwnedProcesses(grace=0.2) as owner:
            parent = owner.start(
                [sys.executable, str(Path(__file__).parents[1] / "data/server_command/orphan_parent.py"), str(ready)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            assert parent.wait(timeout=15) == 0
            child = psutil.Process(int(ready.read_text()))
            assert process_running(child)
            assert child.ppid() != parent.pid
        assert not process_running(child), "orphaned job survived federation cleanup"
    finally:
        if child is not None and process_running(child):
            child.kill()
            _, alive = wait_for_processes([child], timeout=5)
            assert not alive


@pytest.mark.timeout(180)
@pytest.mark.parametrize(
    "federation,expected_ad_hoc_route",
    [
        ((0, "mtls"), None),
        ((1, "mtls"), None),
        ((0, "tls"), None),
        ((1, "tls"), None),
        ((0, "mtls", True), "peer"),
        ((0, "tls", True), "server"),
    ],
    indirect=["federation"],
    ids=["direct-mtls", "relay-mtls", "direct-tls", "relay-tls", "adhoc-mtls", "adhoc-tls"],
)
def test_ccwf_only_the_active_server_job_can_end_a_workflow(federation, expected_ad_hoc_route):
    kits, module, session, _, via_relay, *_ = federation
    job = FedJob(name="ccwf-termination", min_clients=2)
    job.to(module.CcwfTerminationController(check_ad_hoc_route=expected_ad_hoc_route is not None), "server")
    job.to(module.CcwfTerminationProbe(), "site-2", tasks=["ccwf-peer"])
    # Site-1 is the receiver because the fixture routes it through the relay.
    job.to(module.CcwfTerminationProbe(), "site-1", tasks=["ccwf-setup"])
    path = kits.parent / "exports" / "ccwf-termination"
    job.export_job(str(path))
    job_id = session.submit_job(str(path / "ccwf-termination"))

    terminal = wait_for(
        lambda: (s if (s := status(session, job_id)).startswith("FINISHED:") else None),
        "CCWF termination authorization job completion",
        timeout=100,
    )
    assert terminal == "FINISHED:COMPLETED"
    result_dir = Path(session.download_job_result(job_id, destination=str(kits.parent / "results")))
    (evidence_path,) = result_dir.rglob("ccwf_termination.json")
    evidence = json.loads(evidence_path.read_text())
    site = "relay-1.site-1" if via_relay else "site-1"
    assert evidence["target"] == f"{site}.{job_id}"
    if expected_ad_hoc_route is not None:
        expected_hop = evidence["target"] if expected_ad_hoc_route == "peer" else "server"
        assert evidence["next_hop"] == expected_hop
    workflows = ["swarm", "executor"]
    assert evidence["peer"]["peer_end"] == dict.fromkeys(workflows, ReturnCode.UNAUTHENTICATED)
    assert evidence["peer"]["peer_share_result"] == AppReturnCode.OK
    assert evidence["server"] == dict.fromkeys(workflows, AppReturnCode.OK)
    assert evidence["before"] == {
        "stopped": dict.fromkeys(workflows, False),
        "finalized": dict.fromkeys(workflows, False),
        "aborted": False,
    }
    assert evidence["after"] == {
        "stopped": dict.fromkeys(workflows, True),
        "finalized": dict.fromkeys(workflows, True),
        "aborted": True,
    }
