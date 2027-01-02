# Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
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

import io
import os
import posixpath
import shutil
import threading
import time
import uuid
import weakref
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

from nvflare.apis.client import Client, ClientDictKey
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import (
    AdminCommandNames,
    ConfigVarName,
    FLContextKey,
    RunProcessKey,
    SecureTrainConst,
    SiteType,
    SystemComponents,
    SystemConfigs,
    WorkspaceConstants,
)
from nvflare.apis.fl_context import FLContext
from nvflare.apis.job_def import ALL_SITES, Job, JobMetaKey, RunStatus
from nvflare.apis.job_def_manager_spec import JobDefManagerSpec
from nvflare.apis.job_launcher_spec import JobReturnCode
from nvflare.apis.job_scheduler_spec import DispatchInfo
from nvflare.apis.storage import StorageException
from nvflare.apis.workspace import Workspace
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.f3.cellnet.identity import get_cert_common_name_from_file
from nvflare.fuel.utils.archive_source import ArchivePlatformUnsupported
from nvflare.fuel.utils.config_service import ConfigService
from nvflare.lighter.tool_consts import NVFLARE_SIG_FILE
from nvflare.lighter.utils import verify_folder_signature
from nvflare.private.admin_defs import Message, MsgHeader, ReturnCode
from nvflare.private.defs import RequestHeader, TrainingTopic
from nvflare.private.fed.resource_stats.collector import assemble_participant_summary
from nvflare.private.fed.resource_stats.handoff import read_terminal_handoff, remove_terminal_handoff
from nvflare.private.fed.resource_stats.measurements import canonical_json_bytes
from nvflare.private.fed.resource_stats.message_traffic import retire_job_traffic
from nvflare.private.fed.server.admin import check_client_replies
from nvflare.private.fed.server.job_outputs import link_job_outputs
from nvflare.private.fed.server.server_state import HotState
from nvflare.private.fed.utils.app_deployer import AppDeployer
from nvflare.private.fed.utils.fed_utils import extract_participants, require_signed_jobs, set_message_security_data
from nvflare.private.fed.utils.job_cert_utils import (
    JOB_CERT_VALID_DAYS,
    JobCertError,
    load_job_cert_issuer,
    pack_job_cert_header,
    remove_job_cert,
    write_job_cert,
)
from nvflare.security.logging import secure_format_exception

WORKSPACE_SAVE_RETRY_GRACE_TIME = 60


@dataclass
class _FinishedJobState:
    status: RunStatus
    workspace_archival_complete: bool = False
    workspace_save_started_at: float | None = None
    workspace_archive_written: bool = False
    workspace_archive_sources: Tuple[str, ...] = ()


def _send_to_clients(admin_server, client_sites: List[str], engine, message, timeout=None, optional=False):
    clients, invalid_inputs = engine.validate_targets(client_sites)
    if invalid_inputs:
        raise RuntimeError(f"unknown clients: {invalid_inputs}.")
    requests = {}
    for c in clients:
        requests.update({c.token: message})

    if timeout is None:
        timeout = admin_server.timeout
    with admin_server.sai.new_context() as fl_ctx:
        replies = admin_server.send_requests(requests, fl_ctx, timeout_secs=timeout, optional=optional)
    return replies


def _get_active_job_participants(connected_clients: Dict[str, Client], participants: Dict[str, Client]) -> List[str]:
    """Gets active job participants.

        Some clients might be dropped/dead during job execution.
        No need to abort those clients.

    Args:
        connected_clients: Clients that are currently connected.
        participants: Clients that were participating when the job started.

    Returns:
        A list of active job participants name.
    """
    client_sites_names = []
    for token, client in participants.items():
        if token in connected_clients:
            client_sites_names.append(client.name)

    return client_sites_names


class JobRunner(FLComponent):
    STARTING = object()
    JOB_NOT_FOUND = object()

    def __init__(self, workspace_root: str) -> None:
        super().__init__()
        self.workspace_root = workspace_root
        self.ask_to_stop = False
        self.scheduler = None
        self.running_jobs = {}
        self._finished_job_states = {}
        self._server_resource_launches = {}
        self._client_cleanup_deadlines = {}
        self._pending_client_outcomes = {}
        self.client_cleanup_timeout = ConfigService.get_float_var(
            name=ConfigVarName.CLIENT_OUTCOME_WAIT_TIMEOUT, conf=SystemConfigs.APPLICATION_CONF, default=60.0
        )
        self.job_cert_valid_days = ConfigService.get_int_var(
            name=ConfigVarName.JOB_CERT_VALID_DAYS,
            conf=[SystemConfigs.STARTUP_CONF, SystemConfigs.RESOURCES_CONF],
            default=JOB_CERT_VALID_DAYS,
        )
        if self.job_cert_valid_days <= 0:
            raise ValueError(f"{ConfigVarName.JOB_CERT_VALID_DAYS} must be positive, got {self.job_cert_valid_days}")
        self.lock = threading.Lock()
        # Protect the lock registry and startup claims. Job-store I/O uses per-job locks.
        self._start_lock = threading.Lock()
        self._job_start_locks = weakref.WeakValueDictionary()
        # SUBMITTED while deploying, DISPATCHED once committed to launch.
        self._starting_jobs: dict[str, RunStatus] = {}
        # A failed status write must not make a SUBMITTED job deploy again.
        # Only the scheduling thread owns this retry state; it is not persisted.
        self._pending_failed_jobs = {}

    def get_job_blocking_shutdown(self):
        """Return the ID of a job that is starting, or is tracked and not aborted; None if there is none."""
        with self._start_lock:
            if self._starting_jobs:
                return sorted(self._starting_jobs)[0]
        with self.lock:
            for job_id, job in self.running_jobs.items():
                if not job.run_aborted:
                    return job_id
        return None

    def is_client_outcome_pending(self, job_id: str, client_name: str) -> bool:
        with self.lock:
            return client_name in self._pending_client_outcomes.get(job_id, set())

    def resolve_client_outcome(self, job_id: str, client_name: str):
        with self.lock:
            self._pending_client_outcomes.get(job_id, set()).discard(client_name)

    def get_client_outcome_jobs(self, client_name: str = None) -> set:
        with self.lock:
            if client_name is None:
                return set(self._pending_client_outcomes)
            return {job_id for job_id, clients in self._pending_client_outcomes.items() if client_name in clients}

    def _prune_client_cleanup(self, now):
        """Called under self.lock; retain expired entries while startup/archival owns the job."""
        for job_id, deadline in list(self._client_cleanup_deadlines.items()):
            if deadline <= now and job_id not in self.running_jobs:
                self._client_cleanup_deadlines.pop(job_id, None)

    def _record_client_cleanup(self, engine, job_id, status):
        """Called under runner/engine locks; reconciliation never starts a fresh clock."""
        completion_times = getattr(engine, "job_completion_times", {})
        observed_at = completion_times.get(job_id) if isinstance(completion_times, dict) else None
        if status == RunStatus.FINISHED_COMPLETED and observed_at is not None:
            deadline = observed_at + self.client_cleanup_timeout
            if deadline > time.monotonic():
                self._client_cleanup_deadlines.setdefault(job_id, deadline)
                return
        self._client_cleanup_deadlines.pop(job_id, None)

    def get_client_cleanup_jobs(self, engine):
        """Protect successful CJs' local finalization until the cleanup deadline."""
        with self.lock:
            now = time.monotonic()
            self._prune_client_cleanup(now)
            # Cover the gap between SJ exit and verdict selection, including a
            # fast SJ exiting before startup registers it in running_jobs.
            with engine.lock:
                for job_id in self.running_jobs.keys() | engine.job_completion_times.keys():
                    if job_id in engine.run_processes:
                        continue
                    job = self.running_jobs.get(job_id)
                    finished = self._finished_job_states.get(job_id)
                    if finished:
                        status = finished.status
                    elif job and job.run_aborted:
                        status = RunStatus.FINISHED_ABORTED
                    else:
                        status = self._classify_finished_job_status(engine.exception_run_processes.get(job_id))
                    self._record_client_cleanup(engine, job_id, status)
            return {job_id for job_id, deadline in self._client_cleanup_deadlines.items() if deadline > now}

    def bind_server_resource_launch(self, job_id: str, generation: str, launch_id: str) -> None:
        with self.lock:
            self._server_resource_launches[job_id] = (generation, launch_id)

    def _queue_server_resource_report(self, job_id, resource_launch, fl_ctx):
        generation, launch_id = resource_launch
        try:
            run_dir = fl_ctx.get_workspace().get_run_dir(job_id)
            try:
                handoff = read_terminal_handoff(run_dir, expected_generation=launch_id)
            finally:
                remove_terminal_handoff(run_dir, expected_generation=launch_id)
            if handoff is not None:
                report = assemble_participant_summary(
                    job_id=job_id, participant_name=SiteType.SERVER, child_handoff=handoff
                )
                engine = fl_ctx.get_engine()
                if not engine.queue_server_resource_report(job_id, generation, canonical_json_bytes(report)):
                    self.log_warning(fl_ctx, f"Job {job_id}: could not queue server resource statistics")
        except Exception as e:
            self.log_warning(
                fl_ctx, f"Job {job_id}: could not capture server resource statistics: {secure_format_exception(e)}"
            )

    def handle_event(self, event_type: str, fl_ctx: FLContext):
        if event_type == EventType.SYSTEM_START:
            engine = fl_ctx.get_engine()
            self.scheduler = engine.get_component(SystemComponents.JOB_SCHEDULER)
        elif event_type == EventType.END_RUN:
            self._save_workspace(fl_ctx)
        elif event_type == EventType.SYSTEM_END:
            self.stop()

    @staticmethod
    def _make_deploy_message(job: Job, app_data, app_name, fl_ctx):
        message = Message(topic=TrainingTopic.DEPLOY, body=app_data)
        message.set_header(RequestHeader.REQUIRE_AUTHZ, "true")

        message.set_header(RequestHeader.ADMIN_COMMAND, AdminCommandNames.SUBMIT_JOB)
        message.set_header(RequestHeader.JOB_ID, job.job_id)
        message.set_header(RequestHeader.APP_NAME, app_name)

        set_message_security_data(message, job, fl_ctx)
        return message

    def _deploy_job(self, job: Job, sites: dict, fl_ctx: FLContext) -> Tuple[str, list]:
        """Deploy the application to the list of participants

        Args:
            job: job to be deployed
            sites: participating sites
            fl_ctx: FLContext

        Returns:  job id, failed_clients

        """
        fl_ctx.remove_prop(FLContextKey.JOB_RUN_NUMBER)
        fl_ctx.remove_prop(FLContextKey.JOB_DEPLOY_DETAIL)
        engine = fl_ctx.get_engine()
        run_number = job.job_id
        fl_ctx.set_prop(FLContextKey.JOB_RUN_NUMBER, run_number)
        workspace = Workspace(root_dir=self.workspace_root, site_name=SiteType.SERVER)

        client_deploy_requests = {}
        client_token_to_name = {}
        client_token_to_reply = {}
        deploy_detail = []
        fl_ctx.set_prop(FLContextKey.JOB_DEPLOY_DETAIL, deploy_detail)

        job_cert_issuer = None
        if fl_ctx.get_prop(FLContextKey.SECURE_MODE, False):
            # secure jobs run only on per-job credentials: a missing or expiring job CA fails the deploy
            try:
                job_cert_issuer = load_job_cert_issuer(workspace.get_startup_kit_dir())
            except JobCertError as e:
                deploy_detail.append(f"server: {e}")
                raise RuntimeError(f"cannot issue job credentials: {e}") from e

        for app_name, participants in job.get_deployment().items():
            app_data = job.get_application(app_name, fl_ctx)
            participants = extract_participants(participants)

            if len(participants) == 1 and participants[0].upper() == ALL_SITES:
                participants = [SiteType.SERVER]
                participants.extend([client.name for client in engine.get_clients()])

            client_sites = []
            for p in participants:
                if p == SiteType.SERVER:
                    self.fire_event(EventType.DEPLOY_JOB_TO_SERVER, fl_ctx)
                    app_deployer = AppDeployer()
                    err = app_deployer.deploy(
                        app_name=app_name,
                        workspace=workspace,
                        job_id=job.job_id,
                        job_meta=job.meta,
                        app_data=app_data,
                        fl_ctx=fl_ctx,
                    )
                    if err:
                        deploy_detail.append(f"server: {err}")
                        raise RuntimeError(f"Failed to deploy app '{app_name}': {err}")

                    app_path = workspace.get_app_dir(job.job_id)
                    root_ca_path = os.path.join(workspace.get_startup_kit_dir(), "rootCA.pem")
                    sig_file = os.path.join(app_path, NVFLARE_SIG_FILE)
                    if os.path.exists(sig_file):
                        if not verify_folder_signature(app_path, root_ca_path):
                            err = "job signature verification failed"
                            deploy_detail.append(f"server: {err}")
                            raise RuntimeError(f"Failed to verify app '{app_name}': {err}")
                    elif require_signed_jobs(workspace):
                        err = "unsigned job rejected — require_signed_jobs is enabled"
                        deploy_detail.append(f"server: {err}")
                        raise RuntimeError(f"UNSIGNED_JOB_REJECTED: {err}")

                    self.log_info(
                        fl_ctx, f"Application {app_name} deployed to the server for job: {run_number}", fire_event=False
                    )
                    deploy_detail.append("server: OK")
                else:
                    if p in sites:
                        client_sites.append(p)

            if client_sites:
                self.fire_event(EventType.DEPLOY_JOB_TO_CLIENT, fl_ctx)
                clients, invalid_inputs = engine.validate_targets(client_sites)

                if invalid_inputs:
                    deploy_detail.append("invalid_clients: {}".format(",".join(invalid_inputs)))
                    raise RuntimeError(f"unknown clients: {invalid_inputs}.")

                # each site receives only its own job credential, so the deploy message is per site
                # (the app bytes stay shared). c.name equals the CN of the client's registered
                # cert (registration enforces CN == client name)
                job_creds = {}
                if job_cert_issuer:
                    site_owners = {c.name: c.get_fqcn() or c.name for c in clients}
                    job_creds = job_cert_issuer.issue_many(site_owners, job.job_id, self.job_cert_valid_days)

                for c in clients:
                    assert isinstance(c, Client)
                    client_token_to_name[c.token] = c.name
                    client_request = self._make_deploy_message(job, app_data, app_name, fl_ctx)
                    if c.name in job_creds:
                        client_request.set_header(RequestHeader.JOB_CERT, pack_job_cert_header(*job_creds[c.name]))
                    client_deploy_requests[c.token] = client_request
                    client_token_to_reply[c.token] = None

                display_sites = ",".join(client_sites)
                self.log_info(
                    fl_ctx,
                    f"App {app_name} to be deployed to the clients: {display_sites} for run: {run_number}",
                    fire_event=False,
                )

        if job_cert_issuer:
            # write the SJ credential only after all apps are deployed: AppDeployer wipes the
            # run dir. The SJ cert must present the CN of the site's server cert — that is the
            # identity peers expect for server FQCNs (fl_ctx.get_identity_name() is the literal
            # "server")
            server_cert_path = fl_ctx.get_prop(FLContextKey.SERVER_CONFIG)[0][SecureTrainConst.SSL_CERT]
            server_cn = get_cert_common_name_from_file(server_cert_path)
            cert_pem, key_pem = job_cert_issuer.issue(server_cn, job.job_id, FQCN.ROOT_SERVER, self.job_cert_valid_days)
            write_job_cert(workspace.get_run_dir(job.job_id), cert_pem, key_pem)

        abort_job = False
        failed_clients = []
        if client_deploy_requests:
            engine = fl_ctx.get_engine()
            admin_server = engine.server.admin_server
            client_token_to_reply = admin_server.send_requests_and_get_reply_dict(
                client_deploy_requests, timeout_secs=admin_server.timeout
            )

            # check replies and see whether required clients are okay
            for client_token, reply in client_token_to_reply.items():
                client_name = client_token_to_name[client_token]
                if reply:
                    assert isinstance(reply, Message)
                    rc = reply.get_header(MsgHeader.RETURN_CODE, ReturnCode.OK)
                    if rc != ReturnCode.OK:
                        failed_clients.append(client_name)
                        deploy_detail.append(f"{client_name}: {reply.body}")
                    else:
                        deploy_detail.append(f"{client_name}: OK")
                else:
                    # No reply means the client timed out during deployment.
                    # Count this as a failure so the min_sites / required_sites check
                    # can decide whether to abort, rather than silently treating a
                    # timed-out client as successfully deployed.
                    failed_clients.append(client_name)
                    deploy_detail.append(f"{client_name}: no reply (deployment timeout)")

            # see whether any of the failed clients are required
            if failed_clients:
                num_ok_sites = len(client_deploy_requests) - len(failed_clients)
                if job.min_sites and num_ok_sites < job.min_sites:
                    abort_job = True
                    deploy_detail.append(f"num_ok_sites {num_ok_sites} < required_min_sites {job.min_sites}")
                elif job.required_sites:
                    for c in failed_clients:
                        if c in job.required_sites:
                            abort_job = True
                            deploy_detail.append(f"failed to deploy to required client {c}")

        if abort_job:
            raise RuntimeError("deploy failure", deploy_detail)

        self.fire_event(EventType.JOB_DEPLOYED, fl_ctx)
        return run_number, failed_clients

    def _start_run(
        self,
        job_id: str,
        job: Job,
        client_sites: Dict[str, DispatchInfo],
        fl_ctx: FLContext,
        expected_client_names=None,
    ):
        """Start the application

        Args:
            job_id: job_id
            client_sites: participating sites
            fl_ctx: FLContext
        """
        engine = fl_ctx.get_engine()
        job_clients = engine.get_job_clients(client_sites)

        # job_clients is a dict of: token => Client
        assert isinstance(job_clients, dict)
        expected_names = list(client_sites if expected_client_names is None else expected_client_names)
        job.meta.pop(JobMetaKey.RESOURCE_GENERATION, None)
        try:
            generation = uuid.uuid4().hex
            job_manager = engine.get_component(SystemComponents.JOB_MANAGER)
            job_manager.start_resource_run(
                job_id,
                generation,
                expected_names,
                fl_ctx,
                disabled_names=set(expected_names).difference(client_sites),
            )
            job.meta[JobMetaKey.RESOURCE_GENERATION] = generation
        except Exception as e:
            self.log_warning(
                fl_ctx,
                f"Resource statistics are unavailable for job ({job_id}): {secure_format_exception(e)}",
            )
        participating_clients = [c.to_dict() for c in job_clients.values()]
        # start_client_job serializes job.meta into request headers; make sure
        # JOB_CLIENTS is available before client startup.
        job.meta[JobMetaKey.JOB_CLIENTS] = participating_clients
        err = engine.start_app_on_server(fl_ctx, job=job, job_clients=job_clients)
        if err:
            raise RuntimeError(f"Could not start the server App for job: {job_id}.")

        with self.lock:
            self._pending_client_outcomes[job_id] = set(client_sites)
        replies = engine.start_client_job(job, client_sites, fl_ctx)
        all_client_sites = list(client_sites.keys())
        active_client_sites = list(all_client_sites)
        strict_start_reply_check = ConfigService.get_bool_var(
            name=ConfigVarName.STRICT_START_JOB_REPLY_CHECK,
            conf=SystemConfigs.APPLICATION_CONF,
            default=False,
        )
        timed_out = check_client_replies(
            replies=replies,
            client_sites=all_client_sites,
            command=f"start job ({job_id})",
            strict=strict_start_reply_check,
        )
        if timed_out:
            active_count = len(all_client_sites) - len(timed_out)

            # A required site timing out is fatal regardless of min_sites, same as deploy phase.
            if job.required_sites:
                for c in timed_out:
                    if c in job.required_sites:
                        raise RuntimeError(f"start job ({job_id}): required client {c} timed out")

            if job.min_sites and active_count < job.min_sites:
                raise RuntimeError(
                    f"start job ({job_id}): {len(timed_out)} client(s) timed out and remaining "
                    f"{active_count} < min_sites {job.min_sites}: {timed_out}"
                )
            self.log_warning(
                fl_ctx,
                f"start job ({job_id}): {len(timed_out)} client(s) timed out at start-job: {timed_out}; "
                f"{active_count} of {len(all_client_sites)} clients started successfully.",
            )
            active_client_sites = [c for c in all_client_sites if c not in timed_out]

        if not strict_start_reply_check:
            # In non-strict mode, check_client_replies() does not return timed-out clients.
            # Build active clients directly from actual replies so JOB_CLIENTS stays accurate.
            replies_by_client = {r.client_name: r for r in replies}
            active_client_sites = []
            for client_name in all_client_sites:
                client_reply = replies_by_client.get(client_name)
                if client_reply and client_reply.reply:
                    active_client_sites.append(client_name)

        # Set metadata once, after any timeout exclusion, so it always reflects active participants.
        active_sites = set(active_client_sites)
        participating_clients = [c.to_dict() for c in job_clients.values() if c.name in active_sites]
        job.meta[JobMetaKey.JOB_CLIENTS] = participating_clients
        with self.lock:
            # A failure accepted during startup already closed outcome authority.
            pending = self._pending_client_outcomes.get(job_id)
            if pending is not None:
                pending.intersection_update(active_sites)
        display_sites = ",".join(active_client_sites)

        self.log_info(fl_ctx, f"Started run: {job_id} for clients: {display_sites}")
        self._fire_job_lifecycle_event(EventType.JOB_STARTED, job_id, fl_ctx)

    def _fire_job_lifecycle_event(self, event_type: str, job_id: str, fl_ctx: FLContext):
        self.fire_event_with_data(
            event_type,
            fl_ctx,
            FLContextKey.EVENT_DATA,
            {JobMetaKey.JOB_ID.value: job_id},
        )

    def _stop_run(self, job_id, fl_ctx: FLContext):
        """Stop the application

        Args:
            job_id: job_id to be stopped
            fl_ctx: FLContext
        """
        engine = fl_ctx.get_engine()
        run_process = engine.run_processes.get(job_id)
        if run_process:
            participants: Dict[str, Client] = run_process.get(RunProcessKey.PARTICIPANTS)
            active_client_sites_names = _get_active_job_participants(
                connected_clients=engine.client_manager.clients, participants=participants
            )

            try:
                self.abort_client_run(job_id, active_client_sites_names, fl_ctx)
            finally:
                err = engine.abort_app_on_server(job_id)
                if err:
                    self.log_error(fl_ctx, f"Failed to abort the server for run: {job_id}: {err}")

    def abort_client_run(self, job_id, client_sites: List[str], fl_ctx):
        """Send the abort run command to the clients

        Args:
            job_id: job_id
            client_sites: Clients to be aborted
            fl_ctx: FLContext
        """
        engine = fl_ctx.get_engine()
        admin_server = engine.server.admin_server
        message = Message(topic=TrainingTopic.ABORT, body="")
        message.set_header(RequestHeader.JOB_ID, str(job_id))
        self.log_debug(fl_ctx, f"Send abort command to the clients for run: {job_id}")
        try:
            _ = _send_to_clients(admin_server, client_sites, engine, message, timeout=2.0, optional=True)
            # There isn't much we can do here if a client didn't get the message or send a reply
            # check_client_replies(replies=replies, client_sites=client_sites, command="abort the run")
        except RuntimeError as e:
            self.log_error(fl_ctx, f"Failed to abort run ({job_id}) on the clients: {secure_format_exception(e)}")

    def _delete_run(self, job_id, client_sites: List[str], fl_ctx: FLContext):
        """Deletes the run workspace

        Args:
            job_id: job_id
            client_sites: participating sites
            fl_ctx: FLContext
        """
        engine = fl_ctx.get_engine()

        admin_server = engine.server.admin_server
        message = Message(topic=TrainingTopic.DELETE_RUN, body="")
        message.set_header(RequestHeader.JOB_ID, str(job_id))
        self.log_debug(fl_ctx, f"Send delete_run command to the clients for run: {job_id}")
        try:
            replies = _send_to_clients(admin_server, client_sites, engine, message)
            check_client_replies(replies=replies, client_sites=client_sites, command="send delete_run command")
        except RuntimeError as e:
            self.log_error(
                fl_ctx, f"Failed to execute delete run ({job_id}) on the clients: {secure_format_exception(e)}"
            )

        err = engine.delete_job_id(job_id)
        if err:
            self.log_error(fl_ctx, f"Failed to delete_run the server for run: {job_id}")

    def _job_complete_process(self, engine):
        job_manager = engine.get_component(SystemComponents.JOB_MANAGER)
        while not self.ask_to_stop:
            with self.lock:
                self._prune_client_cleanup(time.monotonic())
            for job_id in list(self.running_jobs.keys()):
                if job_id not in engine.run_processes.keys():
                    job = self.running_jobs.get(job_id)
                    if job:
                        with engine.new_context() as completion_ctx:
                            completion_ctx.set_prop(FLContextKey.CURRENT_JOB_ID, job.job_id, sticky=False)
                            resource_launch = None
                            with self.lock:
                                # Select the verdict atomically with accepted aborts. No
                                # client shutdown or statistics wait can change it afterward.
                                finished_state = self._finished_job_states.get(job_id)
                                first_completion = finished_state is None
                                if first_completion:
                                    with engine.lock:
                                        status = (
                                            RunStatus.FINISHED_ABORTED
                                            if job.run_aborted
                                            else self._get_finished_job_status(engine, job, completion_ctx)
                                        )
                                        self._record_client_cleanup(engine, job_id, status)
                                    self._pending_client_outcomes.pop(job_id, None)
                                    resource_launch = self._server_resource_launches.pop(job_id, None)
                                    finished_state = _FinishedJobState(status=status)
                                    self._finished_job_states[job_id] = finished_state
                            status = finished_state.status
                            if first_completion and status != RunStatus.FINISHED_COMPLETED and not job.run_aborted:
                                try:
                                    self._abort_clients_after_server_failure(engine, job, completion_ctx)
                                except Exception as e:
                                    self.log_exception(
                                        completion_ctx,
                                        f"Failed to cancel clients for job ({job_id}): {secure_format_exception(e)}",
                                    )
                            if resource_launch:
                                self._queue_server_resource_report(job_id, resource_launch, completion_ctx)
                            # Publish terminal status after the normal artifacts are ready for download.
                            if not finished_state.workspace_archival_complete:
                                try:
                                    self._save_workspace(completion_ctx, finished_state, job.job_id)
                                except ArchivePlatformUnsupported as e:
                                    self.log_error(
                                        completion_ctx,
                                        f"Cannot archive workspace for finished job ({job.job_id}) on this platform. "
                                        f"Workspace sources were retained. {secure_format_exception(e)}",
                                    )
                                except Exception as e:
                                    now = time.monotonic()
                                    if finished_state.workspace_save_started_at is None:
                                        finished_state.workspace_save_started_at = now
                                    if now - finished_state.workspace_save_started_at < WORKSPACE_SAVE_RETRY_GRACE_TIME:
                                        self.log_exception(
                                            completion_ctx,
                                            f"Failed to save workspace for finished job ({job.job_id}): "
                                            f"{secure_format_exception(e)}",
                                        )
                                        continue
                                    if finished_state.workspace_archive_written:
                                        self.log_error(
                                            completion_ctx,
                                            f"Workspace cleanup for finished job ({job.job_id}) kept failing for "
                                            f"{WORKSPACE_SAVE_RETRY_GRACE_TIME} seconds; publishing terminal status with "
                                            f"archived artifacts: {secure_format_exception(e)}",
                                        )
                                    else:
                                        self.log_error(
                                            completion_ctx,
                                            f"Workspace archival for finished job ({job.job_id}) kept failing for "
                                            f"{WORKSPACE_SAVE_RETRY_GRACE_TIME} seconds; publishing terminal status without "
                                            f"archived artifacts: {secure_format_exception(e)}",
                                        )
                                finished_state.workspace_archival_complete = True
                            try:
                                job_manager.set_status(job.job_id, status, completion_ctx)
                            except Exception as e:
                                self.log_exception(
                                    completion_ctx,
                                    f"Failed to publish finished status for job ({job.job_id}): {secure_format_exception(e)}",
                                )
                                continue
                            try:
                                retire_job_traffic(engine.get_cell(), job_id, job.meta.get(JobMetaKey.JOB_CLIENTS, ()))
                            except Exception:
                                pass
                            with self.lock:
                                del self.running_jobs[job_id]
                                self._finished_job_states.pop(job_id, None)
                            if status == RunStatus.FINISHED_ABORTED:
                                self._fire_job_lifecycle_event(EventType.JOB_ABORTED, job_id, completion_ctx)
                            self._fire_job_lifecycle_event(EventType.JOB_COMPLETED, job_id, completion_ctx)
                            self.log_debug(completion_ctx, f"Finished running job:{job.job_id}")
                    engine.remove_exception_process(job_id)
            time.sleep(1.0)

    @staticmethod
    def _classify_finished_job_status(run_process):
        if run_process is None:
            return RunStatus.FINISHED_COMPLETED

        if run_process.get(RunProcessKey.ABORT_REQUESTED):
            return RunStatus.FINISHED_ABORTED
        finished = run_process.get(RunProcessKey.PROCESS_FINISHED, False)
        process_return_code = run_process.get(RunProcessKey.PROCESS_RETURN_CODE)
        if process_return_code == ProcessExitCode.INFRASTRUCTURE_ERROR:
            return RunStatus.FINISHED_ABNORMAL
        if process_return_code == JobReturnCode.ABORTED:
            return RunStatus.FINISHED_ABORTED
        if process_return_code in (
            ProcessExitCode.CONFIG_ERROR,
            ProcessExitCode.EXCEPTION,
            ProcessExitCode.UNSAFE_COMPONENT,
            JobReturnCode.EXECUTION_ERROR,
        ):
            # An external failure (e.g. launcher resource timeout) marked
            # the run as exception. Preserve that even if the SJ later
            # reported a clean shutdown via UPDATE_RUN_STATUS.
            return RunStatus.FINISHED_EXECUTION_EXCEPTION
        if finished:
            # job status is already reported from the Job cell!
            if run_process.get(RunProcessKey.PROCESS_EXE_ERROR, False):
                return RunStatus.FINISHED_EXECUTION_EXCEPTION
            return RunStatus.FINISHED_COMPLETED
        # never got job status report from job cell
        if process_return_code == -9:
            return RunStatus.FINISHED_ABNORMAL
        return RunStatus.FINISHED_EXECUTION_EXCEPTION

    def _get_finished_job_status(self, engine, job, fl_ctx):
        return self._classify_finished_job_status(engine.exception_run_processes.get(job.job_id))

    def _abort_clients_after_server_failure(self, engine, job, fl_ctx):
        """Dispatch cleanup after the verdict is selected, without holding lifecycle locks."""
        run_process = engine.exception_run_processes.get(job.job_id)
        if run_process is not None:
            self.log_info(fl_ctx, f"Try to abort job ({job.job_id}) on clients ...")
            participants = run_process.get(RunProcessKey.PARTICIPANTS, {})
            active_client_sites_names = _get_active_job_participants(
                connected_clients=engine.client_manager.clients, participants=participants
            )
            self.abort_client_run(job.job_id, active_client_sites_names, fl_ctx)

    def _save_workspace(
        self, fl_ctx: FLContext, finished_state: _FinishedJobState | None = None, job_id: str | None = None
    ):
        if job_id is None:
            job_id = fl_ctx.get_prop(FLContextKey.CURRENT_JOB_ID)
        if finished_state and finished_state.workspace_archive_written:
            ws_dirs = list(finished_state.workspace_archive_sources)
        else:
            workspace = fl_ctx.get_workspace()
            run_dir, result_root, log_root, audit_root = workspace.get_job_archive_dirs(job_id)
            # the archive is served by download_job; the job credential is dead and must not be in it
            if not os.path.islink(run_dir) and os.path.isdir(run_dir):
                remove_job_cert(run_dir)

            ws_dirs = []
            seen_paths = set()
            for path in (run_dir, result_root, log_root, audit_root):
                if path in seen_paths:
                    continue
                seen_paths.add(path)
                if os.path.islink(path) or not os.path.isdir(path):
                    self.log_warning(fl_ctx, f"Skipping unavailable workspace archive source for job {job_id}: {path}")
                    continue
                ws_dirs.append(path)

            if not ws_dirs:
                self.log_warning(fl_ctx, f"No workspace archive sources are available for finished job {job_id}")
                return

            engine = fl_ctx.get_engine()
            job_manager = engine.get_component(SystemComponents.JOB_MANAGER)
            # the job's outputs are stored apart from the rest, so each file is stored once
            split = self._save_job_outputs(job_manager, job_id, ws_dirs, fl_ctx)
            try:
                location = job_manager.save_workspace(job_id, split.rest_dirs if split else ws_dirs, fl_ctx)
            finally:
                if split:
                    self._remove_links(split, job_id, fl_ctx)
            if finished_state:
                # Latch the successful archive publication before cleanup so a cleanup retry cannot rewrite it from
                # sources that an earlier cleanup attempt may have partially removed.
                finished_state.workspace_archive_written = True
                finished_state.workspace_archive_sources = tuple(ws_dirs)
            self.log_debug(fl_ctx, f"Workspace {ws_dirs} saved to {location}")

        # Only remove sources after the complete set has been archived successfully.
        for d in ws_dirs:
            try:
                shutil.rmtree(d)
            except FileNotFoundError:
                self.log_warning(fl_ctx, f"Workspace archive source disappeared before cleanup for job {job_id}: {d}")

    def _save_job_outputs(self, job_manager, job_id: str, ws_dirs: list, fl_ctx: FLContext):
        """Store the job's outputs as their own archive, and return the split for the workspace archive.

        The outputs and the rest of the workspace are named by folders of hard links beside the workspace folders,
        so each file is stored once and the workspace folders are never changed. The outputs are linked and stored
        first; the rest is then linked from a fresh walk, so a file created or replaced meanwhile is archived as it
        is. The job's meta records that the outputs are stored apart (``job_outputs_stored``), which downloads rely
        on. A retry rebuilds the links from the same files; a crash leaves only extra links behind.

        The outputs are the files the job produced: everything but the unchanged files of the server app deployed
        with it, its job files, and the server's logs and system files.

        Returns:
            The split, whose rest folders the workspace archive is built from; or None, in which case the workspace
            folders are archived whole.
        """
        if getattr(type(job_manager), "save_job_outputs", None) is JobDefManagerSpec.save_job_outputs:
            return None  # the job store does not store outputs apart
        split = None
        job = None
        recorded = False  # whether the record may have been set, even if setting it raised
        try:
            job = job_manager.get_job(job_id, fl_ctx)
            if not job:
                # its deployed app is unknown: store the workspace whole, and clear a record an earlier attempt may
                # have left
                self.log_debug(fl_ctx, f"Job {job_id} cannot be read; storing its workspace whole")
            else:
                split = link_job_outputs(
                    ws_dirs, self._deployed_files(job, fl_ctx), self._job_client_names(job_id, job)
                )
                if not split:
                    self.log_info(fl_ctx, f"The outputs of job {job_id} are kept in its workspace archive")
                elif not job_manager.save_job_outputs(job_id, split.output_dirs, fl_ctx):
                    self.log_info(fl_ctx, f"The job store did not save the outputs of job {job_id} apart")
                else:
                    split.link_rest()
                    # downloads rely on this record, not on listing components, to know the workspace lacks them
                    recorded = True
                    job_manager.update_meta(job_id, {JobMetaKey.JOB_OUTPUTS_STORED.value: True}, fl_ctx)
                    self.log_debug(fl_ctx, f"{len(split.found)} outputs of job {job_id} saved")
                    return split
        except Exception as e:
            self.log_warning(fl_ctx, f"Cannot save the outputs of job {job_id}: {secure_format_exception(e)}")
        if split:
            self._remove_links(split, job_id, fl_ctx)
        self._clear_job_outputs_stored(job_manager, job, job_id, fl_ctx, recorded)
        return None

    def _job_client_names(self, job_id: str, stored_job: Job) -> Set[str]:
        """The names of the job's clients, whose streamed logs the server keeps in ``<client>/`` folders.

        Recorded in the running job's meta when the job started (the stored meta may lack them).
        """
        with self.lock:
            running_job = self.running_jobs.get(job_id)
        for job in (running_job, stored_job):
            clients = job.meta.get(JobMetaKey.JOB_CLIENTS) if job else None
            if isinstance(clients, list) and clients:
                return {
                    c.get(ClientDictKey.NAME)
                    for c in clients
                    if isinstance(c, dict) and isinstance(c.get(ClientDictKey.NAME), str)
                }
        return set()

    @staticmethod
    def _deployed_files(job: Job, fl_ctx: FLContext) -> Dict[str, Tuple[int, int]]:
        """Run-folder path -> (size, CRC-32) of each file deployed with the job's server app, read from the stored job.

        Raises when the app cannot be read: without this list, the job's own files would count as its outputs.
        """
        app_folder = WorkspaceConstants.APP_PREFIX + SiteType.SERVER
        for app_name, participants in job.get_deployment().items():
            sites = extract_participants(participants)
            if SiteType.SERVER in sites or any(s.upper() == ALL_SITES for s in sites):
                with zipfile.ZipFile(io.BytesIO(job.get_application(app_name, fl_ctx))) as z:
                    return {
                        posixpath.join(app_folder, info.filename): (info.file_size, info.CRC)
                        for info in z.infolist()
                        if not info.is_dir()
                    }
        return {}

    def _clear_job_outputs_stored(self, job_manager, job, job_id: str, fl_ctx: FLContext, recorded: bool = False):
        # an earlier attempt stored outputs apart, or this one may have recorded it before failing; this attempt
        # archives the workspace whole, so downloads must not use that outputs archive. When the job could not be
        # read, clear it anyway.
        if not recorded and job is not None and job.meta.get(JobMetaKey.JOB_OUTPUTS_STORED.value) is not True:
            return
        # Not caught: if the record cannot be cleared, the archival fails and is retried, rather than leave an older
        # outputs archive authoritative over this whole workspace.
        job_manager.update_meta(job_id, {JobMetaKey.JOB_OUTPUTS_STORED.value: False}, fl_ctx)

    def _remove_links(self, split, job_id: str, fl_ctx: FLContext):
        failed = split.remove()
        if failed:
            self.log_warning(fl_ctx, f"Cannot remove output link folders of job {job_id}: {failed}")

    def run(self, fl_ctx: FLContext):
        """Keep scheduling after a failed pass; preserve its traceback for diagnosis."""
        engine = fl_ctx.get_engine()
        job_manager = engine.get_component(SystemComponents.JOB_MANAGER)
        if job_manager:
            thread = threading.Thread(target=self._job_complete_process, args=[engine])
            thread.start()
            while not self.ask_to_stop:
                time.sleep(1.0)
                try:
                    self._run_scheduling_pass(engine, job_manager, fl_ctx)
                except Exception:
                    self.log_exception(fl_ctx, "Error in job scheduling pass")
            thread.join()
        else:
            self.log_error(fl_ctx, "There's no Job Manager defined. Won't be able to run the jobs.")

    def _run_scheduling_pass(self, engine, job_manager, fl_ctx: FLContext):
        """Run one scheduling attempt, retaining failed writes before admitting jobs again."""
        if not isinstance(engine.server.server_state, HotState):
            return

        self._retry_failed_job_updates(job_manager, fl_ctx)

        if not engine.get_clients():
            # no clients registered yet - don't try to schedule!
            return

        approved_jobs = [
            job for job in job_manager.get_jobs_to_schedule(fl_ctx) if job.job_id not in self._pending_failed_jobs
        ]
        self.log_debug(fl_ctx, f"{fl_ctx.get_identity_name()} Got approved_jobs: {approved_jobs} from the job_manager")

        if not self.scheduler:
            return

        ready_job, sites = self.scheduler.schedule_job(
            job_manager=job_manager, job_candidates=approved_jobs, fl_ctx=fl_ctx
        )

        if not ready_job:
            return

        client_sites = {k: v for k, v in sites.items() if k != SiteType.SERVER}
        # No deployment has been attempted yet. A failed reload only releases
        # reservations and retries admission later; it must not fail the job.
        try:
            with self._get_job_start_lock(ready_job.job_id):
                can_deploy = self._load_job_status(job_manager, ready_job.job_id, fl_ctx) == RunStatus.SUBMITTED
                if can_deploy:
                    with self._start_lock:
                        self._starting_jobs[ready_job.job_id] = RunStatus.SUBMITTED
        except Exception:
            self.log_exception(fl_ctx, f"Cannot check job {ready_job.job_id} before deployment; will retry")
            self._cancel_pending_client_resources(engine, client_sites, ready_job.job_id, fl_ctx)
            return
        if not can_deploy:
            self.log_info(fl_ctx, f"Job: {ready_job.job_id} is not in SUBMITTED. It won't be deployed.")
            self._cancel_pending_client_resources(engine, client_sites, ready_job.job_id, fl_ctx)
            return

        job_id = None
        try:
            fl_ctx.remove_prop(FLContextKey.JOB_DEPLOY_DETAIL)
            self.log_info(fl_ctx, f"Got the job: {ready_job.job_id} from the scheduler to run")
            fl_ctx.set_prop(FLContextKey.CURRENT_JOB_ID, ready_job.job_id, sticky=False)
            job_id, failed_clients = self._deploy_job(ready_job, sites, fl_ctx)
            # Claim start atomically with pre-run abort. Once claimed, abort
            # returns busy until startup finishes; deployment and launch stay unlocked.
            with self._get_job_start_lock(ready_job.job_id):
                can_start = self._load_job_status(job_manager, ready_job.job_id, fl_ctx) == RunStatus.SUBMITTED
                if can_start:
                    with self._start_lock:
                        self._starting_jobs[ready_job.job_id] = RunStatus.DISPATCHED
            if not can_start:
                self.log_info(
                    fl_ctx,
                    f"Job {ready_job.job_id} is no longer SUBMITTED after deployment; skipping start.",
                )
                self._cancel_pending_client_resources(engine, client_sites, ready_job.job_id, fl_ctx)
                return
            job_manager.set_status(ready_job.job_id, RunStatus.DISPATCHED, fl_ctx)

            deploy_detail = fl_ctx.get_prop(FLContextKey.JOB_DEPLOY_DETAIL)
            if deploy_detail:
                job_manager.update_meta(
                    ready_job.job_id,
                    {
                        JobMetaKey.JOB_DEPLOY_DETAIL.value: deploy_detail,
                        JobMetaKey.SCHEDULE_COUNT.value: ready_job.meta[JobMetaKey.SCHEDULE_COUNT.value],
                        JobMetaKey.LAST_SCHEDULE_TIME.value: ready_job.meta[JobMetaKey.LAST_SCHEDULE_TIME.value],
                        JobMetaKey.SCHEDULE_HISTORY.value: ready_job.meta[JobMetaKey.SCHEDULE_HISTORY.value],
                    },
                    fl_ctx,
                )
                self.log_info(fl_ctx, f"Updated the schedule history of Job: {job_id}")

            if failed_clients:
                deployable_clients = {k: v for k, v in client_sites.items() if k not in failed_clients}
            else:
                deployable_clients = client_sites

            self._start_run(
                job_id=job_id,
                job=ready_job,
                client_sites=deployable_clients,
                fl_ctx=fl_ctx,
                expected_client_names=client_sites.keys(),
            )
            # Persist RUNNING before completion can select and publish a
            # terminal verdict for a server job that has already exited.
            job_manager.set_status(ready_job.job_id, RunStatus.RUNNING, fl_ctx)
            with self.lock:
                self.running_jobs[job_id] = ready_job
            self.log_info(fl_ctx, f"Job: {job_id} started to run, status changed to RUNNING.")
        except Exception:
            self._handle_failed_start(engine, job_manager, ready_job, client_sites, job_id, fl_ctx)
        finally:
            with self._start_lock:
                self._starting_jobs.pop(ready_job.job_id, None)

    def _handle_failed_start(self, engine, job_manager, ready_job, client_sites, job_id, fl_ctx):
        """Clean up deployment/startup failure after pre-deploy validation succeeds.

        Record the intended failure before attempting persistence; remove it only
        after saving succeeds. Always release scheduler capacity, even if a write
        fails. Later retries persist metadata without repeating cleanup or events.
        """
        self.log_exception(fl_ctx, f"Failed to run job {ready_job.job_id}")
        startup_aborted = False
        if job_id:
            startup_aborted = self._discard_failed_start(job_id, engine)
            try:
                self._stop_run(job_id, fl_ctx)
            except Exception as stop_error:
                self.log_error(fl_ctx, f"Failed to stop job {job_id}: {secure_format_exception(stop_error)}")
            try:
                retire_job_traffic(engine.get_cell(), job_id, ready_job.meta.get(JobMetaKey.JOB_CLIENTS, ()))
            except Exception:
                pass
        self._cancel_pending_client_resources(engine, client_sites, ready_job.job_id, fl_ctx)
        status = RunStatus.FINISHED_ABORTED if startup_aborted else RunStatus.FAILED_TO_RUN
        deploy_detail = fl_ctx.get_prop(FLContextKey.JOB_DEPLOY_DETAIL)
        self._pending_failed_jobs[ready_job.job_id] = (status, deploy_detail)
        try:
            self._persist_failed_job_state(job_manager, ready_job.job_id, status, deploy_detail, fl_ctx)
            self._pending_failed_jobs.pop(ready_job.job_id)
        except Exception:
            self.log_exception(
                fl_ctx, f"Cannot persist failure state for job {ready_job.job_id}; deferring rescheduling"
            )
        finally:
            # Release scheduler capacity even when failure metadata cannot be saved.
            self._fire_job_lifecycle_event(EventType.JOB_ABORTED, ready_job.job_id, fl_ctx)

    def _persist_failed_job_state(self, job_manager, job_id, status, deploy_detail, fl_ctx):
        """Save startup failure under the same per-job lock used by abort and deletion.

        The shared status loader distinguishes read failures from deletion when
        an authoritative presence check is available. Custom managers without
        that optional API retain their legacy None-as-missing behavior.
        """
        with self._get_job_start_lock(job_id):
            current_status = self._load_job_status(job_manager, job_id, fl_ctx)
            if current_status is None:
                return
            if current_status != RunStatus.FINISHED_ABORTED:
                job_manager.set_status(job_id, status, fl_ctx)
            if deploy_detail:
                job_manager.update_meta(job_id, {JobMetaKey.JOB_DEPLOY_DETAIL.value: deploy_detail}, fl_ctx)

    def _retry_failed_job_updates(self, job_manager, fl_ctx):
        """Retry storage writes, not deployment, while allowing healthy jobs through.

        The first failure is logged by the startup handler. Subsequent failures
        stay pending without emitting the same error every second. Recovery or
        deletion reported by the manager removes the entry. JOB_ABORTED is not
        emitted twice.
        """
        for job_id, (status, deploy_detail) in list(self._pending_failed_jobs.items()):
            try:
                self._persist_failed_job_state(job_manager, job_id, status, deploy_detail, fl_ctx)
            except Exception:
                continue
            self._pending_failed_jobs.pop(job_id)
            self.log_info(fl_ctx, f"Resolved pending failure-state update for job {job_id}")

    def _discard_failed_start(self, job_id, engine):
        """Discard startup bookkeeping and prevent a late waiter from recreating it."""
        with self.lock:
            job = self.running_jobs.pop(job_id, None)
            self._server_resource_launches.pop(job_id, None)
            self._client_cleanup_deadlines.pop(job_id, None)
            self._pending_client_outcomes.pop(job_id, None)
            with engine.lock:
                run_process = engine.run_processes.get(job_id)
                exception = engine.exception_run_processes.pop(job_id, None)
                getattr(engine, "job_completion_times", {}).pop(job_id, None)
                aborted = bool(job and job.run_aborted) or bool(
                    (exception or run_process or {}).get(RunProcessKey.ABORT_REQUESTED)
                )
                if run_process is not None:
                    run_process[RunProcessKey.STARTUP_FAILED] = True
                return aborted

    def abort_before_start(self, job_id: str, fl_ctx: FLContext):
        """Abort before launch and return the previous status, STARTING, or JOB_NOT_FOUND."""
        manager = fl_ctx.get_engine().job_def_manager
        with self._get_job_start_lock(job_id):
            with self._start_lock:
                if self._starting_jobs.get(job_id) == RunStatus.DISPATCHED:
                    return self.STARTING
            job = manager.get_job(job_id, fl_ctx)
            if job is None:
                return self.JOB_NOT_FOUND
            status = job.meta.get(JobMetaKey.STATUS)
            if status in (RunStatus.SUBMITTED, RunStatus.DISPATCHED):
                manager.set_status(job_id, RunStatus.FINISHED_ABORTED, fl_ctx)
            return status

    @contextmanager
    def guard_job_update(self, job_id: str):
        """Serialize scheduler writes and deletion with abort and startup for this job."""
        with self._get_job_start_lock(job_id):
            with self._start_lock:
                can_update = job_id not in self._starting_jobs
            yield can_update

    guard_job_deletion = guard_job_update

    def _get_job_start_lock(self, job_id: str):
        with self._start_lock:
            lock = self._job_start_locks.get(job_id)
            if lock is None:
                lock = threading.Lock()
                self._job_start_locks[job_id] = lock
            return lock

    def _cancel_pending_client_resources(self, engine, client_sites, job_id: str, fl_ctx: FLContext):
        # Cancel pending reservations without freeing allocations of started clients.
        try:
            engine.cancel_client_resources(
                {site: (True, info.token) for site, info in client_sites.items()},
                {site: info.resource_requirements for site, info in client_sites.items()},
                fl_ctx,
            )
        except Exception:
            self.log_exception(fl_ctx, f"Failed to cancel resources for job {job_id}")

    @staticmethod
    def _load_job_status(job_manager, job_id, fl_ctx) -> RunStatus | None:
        """Return the verified job status, or None for a missing job.

        get_job() can hide a storage read error by returning None. An available
        presence check distinguishes that error from deletion. Before deployment,
        the caller cancels reservations and retries admission on a read fault;
        after an attempt, it retains the failure for persistence rather than
        deploying the same job again after reads recover.

        For custom managers without the optional job_exists() API, preserve the
        existing convention that get_job() returning None means missing. These
        managers must raise read errors to distinguish them from deletion;
        retaining every None would otherwise leak retries for deleted jobs.
        """
        job = job_manager.get_job(job_id, fl_ctx)
        if job is not None:
            if job.job_id != job_id:
                raise StorageException(f"Reloaded job ID does not match requested job {job_id}")
            # A missing or unrecognized status cannot establish a state transition.
            return RunStatus(job.meta.get(JobMetaKey.STATUS))
        try:
            if job_manager.job_exists(job_id, fl_ctx) is False:
                return None
        except NotImplementedError:
            return None
        raise StorageException(f"Cannot read job {job_id} to check its status")

    def stop(self):
        self.ask_to_stop = True

    def restore_running_job(self, job_id: str, job_clients, snapshot, fl_ctx: FLContext):
        engine = fl_ctx.get_engine()

        try:
            job_manager = engine.get_component(SystemComponents.JOB_MANAGER)
            job = job_manager.get_job(jid=job_id, fl_ctx=fl_ctx)
            job.meta.pop(JobMetaKey.RESOURCE_GENERATION, None)
            err = engine.start_app_on_server(
                fl_ctx, job=job, job_clients=job_clients, snapshot=snapshot, restored_attempt=True
            )
            if err:
                raise RuntimeError(f"Could not restore the server App for job: {job_id}.")
            with self.lock:
                self.running_jobs[job_id] = job
                self._pending_client_outcomes[job_id] = {c.name for c in job_clients.values()}
            self.scheduler.restore_scheduled_job(job_id)
        except Exception as e:
            self.log_error(
                fl_ctx, f"Failed to restore the job: {job_id} to the running job table: {secure_format_exception(e)}."
            )

    def update_abnormal_finished_jobs(self, running_job_ids, fl_ctx: FLContext):
        engine = fl_ctx.get_engine()
        job_manager = engine.get_component(SystemComponents.JOB_MANAGER)
        all_jobs = self._get_all_running_jobs(job_manager, fl_ctx)

        for job in all_jobs:
            if job.job_id not in running_job_ids:
                try:
                    job_manager.set_status(job.job_id, RunStatus.FINISHED_ABNORMAL, fl_ctx)
                    self.logger.info(f"Update the previous running job: {job.job_id} to {RunStatus.FINISHED_ABNORMAL}.")
                except Exception as e:
                    self.log_error(
                        fl_ctx,
                        f"Failed to update the job: {job.job_id} to {RunStatus.FINISHED_ABNORMAL}: "
                        f"{secure_format_exception(e)}.",
                    )

    def update_unfinished_jobs(self, fl_ctx: FLContext):
        engine = fl_ctx.get_engine()
        job_manager = engine.get_component(SystemComponents.JOB_MANAGER)
        all_jobs = self._get_all_running_jobs(job_manager, fl_ctx)

        for job in all_jobs:
            try:
                job_manager.set_status(job.job_id, RunStatus.ABANDONED, fl_ctx)
                self.logger.info(f"Update the previous running job: {job.job_id} to {RunStatus.ABANDONED}.")
            except Exception as e:
                self.log_error(
                    fl_ctx,
                    f"Failed to update the job: {job.job_id} to {RunStatus.ABANDONED}: {secure_format_exception(e)}.",
                )

    @staticmethod
    def _get_all_running_jobs(job_manager, fl_ctx):
        return job_manager.get_jobs_by_status([RunStatus.RUNNING, RunStatus.DISPATCHED], fl_ctx)

    @staticmethod
    def _is_server_job_running(engine, job_id: str) -> bool:
        """Called under engine.lock, shared with SJ status updates and process exit."""
        run_process = engine.run_processes.get(job_id)
        return (
            run_process is not None
            and not run_process.get(RunProcessKey.PROCESS_FINISHED, False)
            and not run_process.get(RunProcessKey.PROCESS_EXITED, False)
            and not run_process.get(RunProcessKey.STARTUP_FAILED, False)
        )

    # from_client on stop_run and fail_run is temporary. Remove it once operator aborts
    # lose result authority at the same cutoff as clients (NVIDIA/NVFlare#5933).
    def stop_run(self, job_id: str, fl_ctx: FLContext, *, from_client: bool = False):
        engine = fl_ctx.get_engine()
        with self.lock:
            with engine.lock:
                if from_client and not self._is_server_job_running(engine, job_id):
                    return ""
                result = self._mark_run_aborted(job_id, fl_ctx, engine)
        if not result:
            # Record the accepted abort before a slow RPC can race SJ exit and
            # completion. Its result remains successful even if cleanup finishes here.
            self._stop_run(job_id, fl_ctx)
        return result

    def mark_run_aborted(self, job_id: str, fl_ctx: FLContext):
        engine = fl_ctx.get_engine()
        with self.lock:
            with engine.lock:
                return self._mark_run_aborted(job_id, fl_ctx, engine)

    def _mark_run_aborted(self, job_id: str, fl_ctx: FLContext, engine):
        """Record abort intent under both lifecycle locks, including during startup."""
        job = self.running_jobs.get(job_id)
        run_process = engine.run_processes.get(job_id)
        if (job is None and run_process is None) or (
            run_process is not None and run_process.get(RunProcessKey.STARTUP_FAILED)
        ):
            self.log_info(fl_ctx, f"Job {job_id} is not running. It can not be stopped.")
            return f"Job {job_id} is not running."
        if job is not None:
            job.run_aborted = True
        self._client_cleanup_deadlines.pop(job_id, None)
        if run_process is not None:
            # The process exists before running_jobs registration. Preserve the
            # accepted abort there so a clean SJ exit cannot erase a startup abort.
            run_process = engine.exception_run_processes.get(job_id, run_process)
            run_process[RunProcessKey.ABORT_REQUESTED] = True
            run_process[RunProcessKey.PROCESS_RETURN_CODE] = JobReturnCode.ABORTED
            engine.exception_run_processes[job_id] = run_process
        self.log_info(fl_ctx, f"Stop the job run: {job_id}")
        fl_ctx.set_prop(FLContextKey.CURRENT_JOB_ID, job_id, sticky=False)
        return ""

    def fail_run(self, job_id: str, process_return_code: int, fl_ctx: FLContext, *, from_client: bool = False):
        engine = fl_ctx.get_engine()
        with self.lock:
            with engine.lock:
                # A client failure is authoritative only while SJ is executing.
                # Check under the lock used by UPDATE_RUN_STATUS and process exit,
                # including the window before the completion loop runs.
                if from_client and not self._is_server_job_running(engine, job_id):
                    return ""
                if job_id not in self.running_jobs and job_id not in engine.run_processes:
                    job_is_active = False
                else:
                    job_is_active = True
                    if not self._record_run_failure(job_id, process_return_code, engine):
                        return ""
            if not job_is_active:
                self.log_info(fl_ctx, f"Job {job_id} is not running. It can not be failed.")
                return f"Job {job_id} is not running."
            self._client_cleanup_deadlines.pop(job_id, None)
            self._pending_client_outcomes.pop(job_id, None)
        self._stop_run(job_id, fl_ctx)

        job = self.running_jobs.get(job_id)
        if job:
            self.log_info(fl_ctx, f"Fail the job run: {job_id}")
            fl_ctx.set_prop(FLContextKey.CURRENT_JOB_ID, job.job_id, sticky=False)
            return ""
        else:
            self.log_info(fl_ctx, f"Job {job_id} is not running. It can not be failed.")
            return f"Job {job_id} is not running."

    def _record_run_failure(self, job_id, process_return_code, engine):
        """Record failure under runner.lock and engine.lock, without cancellation I/O."""
        run_process = engine.exception_run_processes.get(job_id)
        if run_process is None:
            run_process = engine.run_processes.get(job_id)
        if run_process is None:
            run_process = {RunProcessKey.PARTICIPANTS: {}}
        if run_process.get(RunProcessKey.STARTUP_FAILED) or run_process.get(RunProcessKey.ABORT_REQUESTED):
            return False
        existing_code = run_process.get(RunProcessKey.PROCESS_RETURN_CODE)
        if existing_code != ProcessExitCode.INFRASTRUCTURE_ERROR and (
            existing_code is None or process_return_code != JobReturnCode.ABORTED
        ):
            run_process[RunProcessKey.PROCESS_RETURN_CODE] = process_return_code
        engine.exception_run_processes[job_id] = run_process
        return True

    def process_client_outcome(self, job_id, client_name, code, fl_ctx):
        """Consume a live outcome and commit any eligible failure before dispatching cleanup."""
        engine = fl_ctx.get_engine()
        cancel = False
        with self.lock:
            pending = self._pending_client_outcomes.get(job_id)
            if pending is None or client_name not in pending:
                return
            pending.remove(client_name)
            with engine.lock:
                if self._is_server_job_running(engine, job_id):
                    if code == ProcessExitCode.UNSAFE_COMPONENT:
                        cancel = not self._mark_run_aborted(job_id, fl_ctx, engine)
                    elif code in (
                        ProcessExitCode.CONFIG_ERROR,
                        ProcessExitCode.EXCEPTION,
                        ProcessExitCode.INFRASTRUCTURE_ERROR,
                        JobReturnCode.ABORTED,
                    ):
                        failure_code = ProcessExitCode.EXCEPTION if code == ProcessExitCode.CONFIG_ERROR else code
                        cancel = self._record_run_failure(job_id, failure_code, engine)
                        if cancel:
                            self._pending_client_outcomes.pop(job_id, None)

        if cancel:
            self._stop_run(job_id, fl_ctx)

    def stop_all_runs(self, fl_ctx: FLContext):
        engine = fl_ctx.get_engine()
        for job_id in engine.run_processes.keys():
            self.stop_run(job_id, fl_ctx)

        self.log_info(fl_ctx, "Stop all the running jobs.")
        # also stop the job runner
        self.ask_to_stop = True

    def remove_running_job(self, job_id: str):
        with self.lock:
            if job_id in self.running_jobs:
                del self.running_jobs[job_id]
            self._server_resource_launches.pop(job_id, None)
            self._pending_client_outcomes.pop(job_id, None)
            self._client_cleanup_deadlines.pop(job_id, None)
        self.scheduler.remove_scheduled_job(job_id)
