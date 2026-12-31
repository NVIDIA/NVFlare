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

"""Provides a command line interface for a federated client trainer."""

import argparse
import os
import sys
import threading

from nvflare.apis.fl_constant import ConfigVarName, FLContextKey, JobConstants, SiteType, SystemConfigs
from nvflare.apis.job_launcher_spec import JobProcessEnv, pop_credential_env
from nvflare.apis.workspace import Workspace
from nvflare.app_opt.job_launcher.workspace_cell_transfer import download_workspace, upload_results_on_shutdown
from nvflare.fuel.f3.mpm import MainProcessMonitor as mpm
from nvflare.fuel.utils.argument_utils import parse_vars
from nvflare.fuel.utils.config_service import ConfigService
from nvflare.fuel.utils.log_utils import configure_logging, get_script_logger
from nvflare.private.defs import RequestHeader
from nvflare.private.fed.app.fl_conf import FLClientStarterConfiger
from nvflare.private.fed.app.job_process_cleanup import shutdown_job_process_runtime
from nvflare.private.fed.app.utils import monitor_parent_process
from nvflare.private.fed.client.client_app_runner import ClientAppRunner
from nvflare.private.fed.client.client_status import ClientStatus
from nvflare.private.fed.resource_stats.collector import JobResourceCollector
from nvflare.private.fed.resource_stats.handoff import launch_generation_from_options, write_terminal_handoff
from nvflare.private.fed.resource_stats.message_traffic import snapshot_message_traffic
from nvflare.private.fed.utils.fed_utils import (
    create_stats_pool_files_for_job,
    fobs_initialize,
    register_ext_decomposers,
    security_init_for_job,
    set_stats_pool_config_for_job,
)
from nvflare.security.logging import secure_format_exception
from nvflare.utils.job_launcher_utils import refresh_custom_dir_import_path


def main(args):
    launch_generation = launch_generation_from_options(args.set, option_name=RequestHeader.CJ_LAUNCH_ID)
    # ConfigService must retain the exact launch ID even when parse_vars sees a number.
    if launch_generation:
        setattr(args, RequestHeader.CJ_LAUNCH_ID, launch_generation)
    kv_list = parse_vars(args.set)

    # get parent process id
    parent_pid = os.getppid()

    args.train_config = os.path.join("config", "config_train.json")
    config_folder = kv_list.get("config_folder", "")
    secure_train = kv_list.get("secure_train", True)
    if config_folder == "":
        args.client_config = JobConstants.CLIENT_JOB_CONFIG
    else:
        args.client_config = os.path.join(config_folder, JobConstants.CLIENT_JOB_CONFIG)
    args.config_folder = config_folder
    args.env = os.path.join("config", "environment.json")
    download_workspace(args, secure_train)
    workspace = Workspace(args.workspace, args.client_name, config_folder)
    refresh_custom_dir_import_path(workspace.get_app_custom_dir(args.job_id))
    resource_collector = None
    try:
        # Observe capacity within the existing job startup lifecycle. Keep
        # normal Python imports and dependency paths available throughout.
        resource_collector = JobResourceCollector()
    except Exception:
        # Resource reporting is observational and must never change the job outcome.
        pass
    set_stats_pool_config_for_job(workspace, args.job_id)

    try:
        remove_restart_file(workspace)
    except Exception:
        print("Could not remove the restart.fl / shutdown.fl file.  Please check your system before starting FL.")
        sys.exit(-1)

    restart_file = workspace.get_file_path_in_root("restart.fl")
    if os.path.exists(restart_file):
        os.remove(restart_file)

    fobs_initialize(workspace=workspace, job_id=args.job_id)

    # initialize security processing and ensure that content in the startup has not been tampered with.
    security_init_for_job(secure_train, workspace, SiteType.CLIENT, args.job_id)

    thread = None
    stop_event = threading.Event()
    deployer = None
    client_app_runner = None
    federated_client = None
    logger = None
    execution_failed = False
    message_traffic_incomplete = False

    app_root = workspace.get_app_dir(str(args.job_id))

    logger = None
    try:
        conf = FLClientStarterConfiger(
            workspace=workspace,
            args=args,
            kv_list=args.set,
        )
        conf.configure()

        decomposer_module = ConfigService.get_str_var(
            name=ConfigVarName.DECOMPOSER_MODULE, conf=SystemConfigs.RESOURCES_CONF
        )
        register_ext_decomposers(decomposer_module)

        configure_logging(workspace, args.job_id)
        logger = get_script_logger()
        logger.info("Worker_process started.")

        deployer = conf.base_deployer
        # federated_client = deployer.create_fed_client(args, args.sp_target)
        federated_client = deployer.create_fed_client(args)
        federated_client.status = ClientStatus.STARTING

        federated_client.communicator.set_auth(args.client_name, args.token, args.token_signature, args.ssid)
        federated_client.token = args.token
        federated_client.token_signature = args.token_signature
        federated_client.ssid = args.ssid
        federated_client.client_name = args.client_name
        federated_client.fl_ctx.set_prop(FLContextKey.CLIENT_NAME, args.client_name, private=False)
        federated_client.fl_ctx.set_prop(FLContextKey.WORKSPACE_ROOT, args.workspace, private=True)

        client_app_runner = ClientAppRunner(time_out=kv_list.get("app_runner_timeout", 60.0))
        # start parent process checking thread
        thread = threading.Thread(target=monitor_parent_process, args=(client_app_runner, parent_pid, stop_event))
        thread.start()

        client_app_runner.start_run(app_root, args, config_folder, federated_client, secure_train, conf.handlers)
    except Exception as e:
        execution_failed = True
        if logger:
            logger.error(f"FL client execution exception: {secure_format_exception(e)}")
        raise
    finally:

        def _archive_results():
            if resource_collector:
                try:
                    report = resource_collector.finish(
                        message_traffic=snapshot_message_traffic(
                            getattr(federated_client, "cell", None), incomplete=message_traffic_incomplete
                        )
                    )
                    write_terminal_handoff(
                        workspace.get_run_dir(args.job_id), report, launch_generation=launch_generation
                    )
                except Exception as e:
                    if logger:
                        try:
                            logger.warning(f"Could not write resource statistics: {secure_format_exception(e)}")
                        except Exception:
                            pass
            err = create_stats_pool_files_for_job(workspace, args.job_id)
            if err and logger:
                logger.warning(err)
            upload_results_on_shutdown(args, secure_train, log=logger)

        def _mark_callback_drain_incomplete():
            nonlocal message_traffic_incomplete
            message_traffic_incomplete = True
            if resource_collector:
                resource_collector.mark_cpu_consumption_incomplete()

        def _close_commands():
            try:
                client_app_runner.close()
            finally:
                if execution_failed:
                    # Reject new commands, then wake cooperative work before
                    # joining its executors. Waiting for the parent monitor to
                    # abort the runner after those joins is too late.
                    client_app_runner.stop()

        def _cleanup(*, stop_command_admission=None, before_streaming_shutdown=None):
            try:
                shutdown_job_process_runtime(
                    stop_command_admission=stop_command_admission,
                    wait_for_command_callbacks=(
                        client_app_runner.wait_for_command_callbacks if client_app_runner else None
                    ),
                    stop_cell=federated_client.stop_cell if federated_client else None,
                    logger=logger,
                    before_streaming_shutdown=before_streaming_shutdown,
                    mark_callback_drain_incomplete=_mark_callback_drain_incomplete,
                )
            finally:
                # Preserve the upload exception, but never let it bypass the remaining
                # process-local ownership cleanup.
                if deployer:
                    deployer.close()
                if federated_client:
                    federated_client.terminate()
                stop_event.set()
                if thread and thread.is_alive():
                    thread.join()

        if execution_failed:
            # Keep publication outside MPM's short cleanup grace period and
            # inside the original exception context. Workspace transfer has its
            # own connection/transfer timeouts and needs the F3/Cell services.
            try:
                if client_app_runner:
                    try:
                        _close_commands()
                    except Exception as e:
                        if logger:
                            logger.warning(f"failed to stop command admission: {secure_format_exception(e)}")
                # Preserve main's failure publication path and cleanup owner.
                # These callbacks have not drained; report best-effort subtotals.
                try:
                    _mark_callback_drain_incomplete()
                except Exception:
                    # Optional accounting must not prevent existing result publication.
                    pass
                _archive_results()
            except Exception as e:
                if logger:
                    logger.error(
                        f"failed to archive job results while handling another error: {secure_format_exception(e)}"
                    )
            finally:
                # Only the remaining teardown, which can block on executor or
                # transport joins, uses MPM's existing cleanup owner and budget.
                mpm.prepend_cleanup_cb(_cleanup)
        else:
            _cleanup(
                stop_command_admission=_close_commands if client_app_runner else None,
                before_streaming_shutdown=_archive_results,
            )


def parse_arguments():
    """Worker process start program."""
    # Credentials may arrive via the environment; a CLI-supplied value wins.
    creds = pop_credential_env()
    token = creds[JobProcessEnv.AUTH_TOKEN]
    ts = creds[JobProcessEnv.TOKEN_SIGNATURE]
    ssid = creds[JobProcessEnv.SSID]

    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", "-m", type=str, help="WORKSPACE folder", required=True)
    parser.add_argument("--startup", "-w", type=str, help="startup folder", required=True)
    parser.add_argument("--token", "-t", type=str, help="auth token", default=token, required=token is None)
    parser.add_argument(
        "--token_signature", "-ts", type=str, help="auth token signature", default=ts, required=ts is None
    )
    parser.add_argument("--ssid", "-d", type=str, help="ssid", default=ssid, required=ssid is None)
    parser.add_argument("--job_id", "-n", type=str, help="job_id", required=True)
    parser.add_argument("--client_name", "-c", type=str, help="client name", required=True)
    # parser.add_argument("--listen_port", "-p", type=str, help="listen port", required=True)
    parser.add_argument("--sp_target", "-g", type=str, help="Sp target", required=True)
    parser.add_argument("--sp_scheme", "-scheme", type=str, help="Sp connection scheme", required=True)
    parser.add_argument("--parent_url", "-p", type=str, help="parent_url", required=True)
    parser.add_argument(
        "--parent_conn_sec",
        type=str,
        help="parent conn security",
        required=False,
        default="",
    )
    parser.add_argument(
        "--fed_client", "-s", type=str, help="an aggregation server specification json file", required=True
    )
    parser.add_argument("--set", metavar="KEY=VALUE", nargs="*")
    parser.add_argument("--local_rank", type=int, default=0)
    args = parser.parse_args()
    args.job_cert_pem = creds[JobProcessEnv.JOB_CERT]
    args.job_key_pem = creds[JobProcessEnv.JOB_KEY]
    return args


def remove_restart_file(workspace: Workspace):
    """To remove the restart.fl file.

    Args:
        workspace: workspace object

    """
    restart_file = workspace.get_file_path_in_root("restart.fl")
    if os.path.exists(restart_file):
        os.remove(restart_file)
    restart_file = workspace.get_file_path_in_root("shutdown.fl")
    if os.path.exists(restart_file):
        os.remove(restart_file)


if __name__ == "__main__":
    """
    This is the program when starting the child process for running the NVIDIA FLARE executor.
    """

    # main()
    args = parse_arguments()
    run_dir = os.path.join(args.workspace, args.job_id)
    rc = mpm.run(main_func=main, run_dir=run_dir, args=args)
    sys.exit(rc)
