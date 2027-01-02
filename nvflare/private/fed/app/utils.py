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
import os
import signal
import sys
import threading

import psutil

from nvflare.apis.fl_constant import FLContextKey, WorkspaceConstants
from nvflare.apis.fl_context import FLContext
from nvflare.apis.fl_exception import UnsafeComponentError
from nvflare.fuel.sec.security_content_service import SecurityContentService
from nvflare.private.fed.runner import Runner
from nvflare.private.fed.server.admin import FedAdminServer
from nvflare.private.fed.server.fed_server import FederatedServer

_MIN_PYTHON_VERSION = (3, 11)
_MAX_PYTHON_VERSION = (3, 15)


def _format_python_version(version):
    return f"{version[0]}.{version[1]}"


_SUPPORTED_PYTHON_VERSION_RANGE = (
    f"{_format_python_version(_MIN_PYTHON_VERSION)} through {_format_python_version(_MAX_PYTHON_VERSION)}"
)
_LOWEST_UNSUPPORTED_PYTHON_VERSION = (_MAX_PYTHON_VERSION[0], _MAX_PYTHON_VERSION[1] + 1)
_HIGHEST_UNSUPPORTED_PYTHON_VERSION = (_MIN_PYTHON_VERSION[0], _MIN_PYTHON_VERSION[1] - 1)


def _parent_process_alive(parent_pid, direct_parent):
    """Check whether the expected launcher is still alive.

    For a POSIX direct child, compare the current parent PID with the expected
    launcher PID. The OS reparents the worker when the launcher exits, so this
    needs no procfs access and cannot mistake a reused launcher PID for its parent.

    An intermediate launcher, such as torchrun, can make the expected launcher
    an ancestor rather than the immediate parent. In that case, POSIX signal 0
    probes PID existence without delivering a signal or reading procfs. This
    fallback retains PID-reuse and zombie-process limitations. Non-POSIX systems
    retain the psutil existence check.

    Args:
        parent_pid: PID of the launcher to monitor, possibly an ancestor.
        direct_parent: Whether that PID was the worker's immediate parent on
            POSIX when monitoring started. Keep this decision fixed across polls.
    """
    if direct_parent:
        # Reparenting also detects exit when the launcher's PID has been reused.
        return os.getppid() == parent_pid
    if os.name != "posix":
        return psutil.pid_exists(parent_pid)
    # Some launchers (for example torchrun) insert an intermediate parent.
    # Despite its name, kill(pid, 0) does not kill or deliver a signal to the process.
    # Signal 0 asks the kernel to check PID existence and signalling permission,
    # without reading procfs: success means the process exists and is signalable;
    # ProcessLookupError means it is gone; PermissionError means it exists but
    # cannot be signalled. Treat that permission denial as alive, not parent loss.
    try:
        os.kill(parent_pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass  # The process exists, but we cannot signal it.
    return True


def _wait_for_parent_exit(parent_pid, stop_event):
    """Wait until the expected launcher disappears or a local stop is requested.

    Both watchdogs share this polling policy but perform different shutdown
    actions after it returns. A stop event already set on entry also returns
    immediately, allowing the caller to perform its usual shutdown action.
    """
    if stop_event.is_set():
        return
    # Decide once: after reparenting, switching to a PID-existence check could
    # mistake a reused PID for the original launcher and miss its exit.
    direct_parent = os.name == "posix" and os.getppid() == parent_pid
    if os.name == "posix" and not direct_parent:
        logging.getLogger(__name__).warning(
            "Expected parent PID %s differs from direct parent PID %s; monitoring PID existence",
            parent_pid,
            os.getppid(),
        )
    while not stop_event.is_set() and _parent_process_alive(parent_pid, direct_parent):
        # Poll parent loss once per second; setting the event wakes us immediately.
        stop_event.wait(1)


def monitor_parent_process(runner: Runner, parent_pid, stop_event: threading.Event):
    """Request runner shutdown when its launcher exits or a local stop is requested.

    Used by client and server job processes. Parent monitoring follows the same
    policy as simulator workers, but shutdown is delegated to runner.stop();
    this watchdog does not directly kill the process or its process group.
    """
    _wait_for_parent_exit(parent_pid, stop_event)
    runner.stop()


def check_parent_alive(parent_pid, stop_event: threading.Event):
    """Watch the simulator launcher, then forcibly shut down the worker.

    Parent loss and a local stop request both trigger descendant cleanup followed
    by worker termination. Permission failures during cleanup are logged and
    must not prevent the worker itself from terminating.

    Simulator workers normally start in a new session and lead their own process
    group. Signal the whole group only when the worker is its leader; otherwise
    signal the worker alone to preserve unrelated processes in a shared group.
    If inspection is denied, descendants outside a worker-led group may remain
    unreachable, so the cleanup warning records that limitation.
    """
    _wait_for_parent_exit(parent_pid, stop_event)
    pid = os.getpid()
    try:
        kill_child_processes(pid)
    except (PermissionError, psutil.AccessDenied) as exc:
        logging.getLogger(__name__).warning("Cannot clean up all worker descendants during shutdown: %s", exc)
    if os.name == "posix" and os.getpgid(pid) == pid:
        os.killpg(pid, signal.SIGKILL)
    else:
        os.kill(pid, signal.SIGKILL if os.name == "posix" else signal.SIGTERM)


def kill_child_processes(parent_pid):
    """Send kill signals to observable descendants without waiting for their exit.

    A parent disappearing during lookup or enumeration requires no further work.
    Once descendants are enumerated, skip children that have already exited and
    continue after permission failures so one inaccessible child cannot prevent
    attempts on the rest. Re-raise the last permission failure after the loop
    to let the caller report incomplete cleanup or apply its shutdown fallback.

    If enumeration itself is denied, the error propagates immediately because
    no descendant list is available. This helper does not kill the parent itself.
    """
    try:
        children = psutil.Process(parent_pid).children(recursive=True)
    except psutil.NoSuchProcess:
        return
    denied = None
    for process in children:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            continue
        except (PermissionError, psutil.AccessDenied) as exc:
            denied = exc
    if denied is not None:
        raise denied


def create_admin_server(fl_server: FederatedServer, server_conf=None, args=None, enable_hci: bool = True):
    """To create the admin server.

    Args:
        fl_server: fl_server
        server_conf: server config
        args: command args
        enable_hci: whether to enable inbound admin commands and uploads

    Returns:
        A FedAdminServer.
    """
    admin_server = FedAdminServer(
        cell=fl_server.cell,
        fed_admin_interface=fl_server.engine,
        cmd_modules=fl_server.cmd_modules,
        file_upload_dir=os.path.join(args.workspace, server_conf.get("admin_storage", "tmp")),
        file_download_dir=os.path.join(args.workspace, server_conf.get("admin_storage", "tmp")),
        download_job_url=server_conf.get("download_job_url", "http://"),
        timeout=server_conf.get("admin_timeout", 10.0),
        enable_hci=enable_hci,
    )
    return admin_server


def version_check():
    python_version = sys.version_info[:2]
    if python_version > _MAX_PYTHON_VERSION:
        raise RuntimeError(
            f"Python versions {_format_python_version(_LOWEST_UNSUPPORTED_PYTHON_VERSION)} and above "
            f"are not yet supported. "
            f"Please use Python version {_SUPPORTED_PYTHON_VERSION_RANGE}."
        )
    if python_version < _MIN_PYTHON_VERSION:
        raise RuntimeError(
            f"Python versions {_format_python_version(_HIGHEST_UNSUPPORTED_PYTHON_VERSION)} and below "
            f"are not supported. "
            f"Please use Python version {_SUPPORTED_PYTHON_VERSION_RANGE}."
        )


def init_security_content_service(workspace_dir):
    content_folder_path = os.path.join(workspace_dir, WorkspaceConstants.STARTUP_FOLDER_NAME)
    os.makedirs(content_folder_path, exist_ok=True)
    SecurityContentService.initialize(content_folder=content_folder_path)


def component_security_check(fl_ctx: FLContext):
    exceptions = fl_ctx.get_prop(FLContextKey.EXCEPTIONS)
    if exceptions:
        for _, exception in exceptions.items():
            if isinstance(exception, UnsafeComponentError):
                print(f"Unsafe component configured, could not start {fl_ctx.get_identity_name()}!!")
                raise RuntimeError(exception)
