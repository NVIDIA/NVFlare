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

import logging
import math
import os
import subprocess
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Mapping, Sequence
from urllib.parse import urlparse

import psutil

from nvflare.fuel.sec.admin_cert import ADMIN_CERT_PLACEHOLDER_CN
from nvflare.fuel.sec.admin_cert_provider import AdminCertFiles, AdminCertProviderError

DEFAULT_STEP_CA_CERT_TTL = "24h"
DEFAULT_STEP_CA_REQUEST_NAME = ADMIN_CERT_PLACEHOLDER_CN
DEFAULT_STEP_CA_COMMAND_TIMEOUT = 300.0

_STEP_CA_STDOUT_TO_STDERR = ContextVar("step_ca_stdout_to_stderr", default=False)


@contextmanager
def step_ca_stdout_to_stderr():
    """Keep Step's interactive prompts visible while reserving stdout for CLI JSON."""
    token = _STEP_CA_STDOUT_TO_STDERR.set(True)
    try:
        yield
    finally:
        _STEP_CA_STDOUT_TO_STDERR.reset(token)


def obtain_step_ca_admin_cert_files(config: Mapping, root_ca_file: str) -> AdminCertFiles:
    config = validate_step_ca_admin_cert_config(config)
    command_timeout = config["command_timeout"]
    temp_dir = tempfile.TemporaryDirectory(prefix="nvflare-step-ca-admin-")
    cert_path = os.path.join(temp_dir.name, "client.crt")
    key_path = os.path.join(temp_dir.name, "client.key")
    command = _build_step_ca_command(
        config=config,
        root_ca_file=root_ca_file,
        cert_path=cert_path,
        key_path=key_path,
    )
    try:
        _run_step(command, timeout=command_timeout)
    except BaseException:
        temp_dir.cleanup()
        raise

    return AdminCertFiles(
        client_key=key_path,
        client_cert=cert_path,
        temp_dir=temp_dir,
    )


def validate_step_ca_admin_cert_config(config: Mapping) -> dict:
    if not isinstance(config, Mapping):
        raise AdminCertProviderError(f"step_ca provider_config must be a mapping but got {type(config)}")
    result = dict(config)
    ca_url = result.get("ca_url")
    if not ca_url:
        raise AdminCertProviderError("step_ca provider_config.ca_url is required")
    _validate_step_ca_url(str(ca_url))
    if not result.get("provisioner"):
        raise AdminCertProviderError("step_ca provider_config.provisioner is required")
    result["command_timeout"] = _command_timeout(result)
    return result


def _build_step_ca_command(
    config: Mapping,
    root_ca_file: str,
    cert_path: str,
    key_path: str,
) -> Sequence[str]:
    step_bin = str(config.get("step_bin") or "step")
    ca_url = str(config.get("ca_url"))
    provisioner = str(config.get("provisioner"))
    command = [step_bin, "ca", "certificate", "--ca-url", ca_url, "--root", root_ca_file]
    command.extend(["--provisioner", provisioner])
    command.extend(["--not-after", str(config.get("cert_ttl") or DEFAULT_STEP_CA_CERT_TTL)])
    command.extend(["--kty", "RSA", "--size", "2048"])
    command.extend([DEFAULT_STEP_CA_REQUEST_NAME, cert_path, key_path])
    return command


def _command_timeout(config: Mapping) -> float:
    command_timeout_config = config.get("command_timeout")
    if command_timeout_config is None or command_timeout_config == "":
        return DEFAULT_STEP_CA_COMMAND_TIMEOUT
    if isinstance(command_timeout_config, bool):
        raise AdminCertProviderError("step_ca provider_config.command_timeout must be a finite number")
    try:
        command_timeout = float(command_timeout_config)
    except (TypeError, ValueError) as ex:
        raise AdminCertProviderError("step_ca provider_config.command_timeout must be a finite number") from ex
    if not math.isfinite(command_timeout):
        raise AdminCertProviderError("step_ca provider_config.command_timeout must be a finite number")
    if command_timeout <= 0.0:
        raise AdminCertProviderError("step_ca provider_config.command_timeout must be greater than zero")
    return command_timeout


def _run_step(
    command: Sequence[str],
    timeout: float = DEFAULT_STEP_CA_COMMAND_TIMEOUT,
):
    try:
        process = subprocess.Popen(command, stdout=2 if _STEP_CA_STDOUT_TO_STDERR.get() else None)
        try:
            returncode = process.wait(timeout=timeout)
        except BaseException:
            _stop_step(process)
            raise
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)
        return subprocess.CompletedProcess(command, returncode)
    except OSError as ex:
        raise AdminCertProviderError(
            "cannot execute the 'step' CLI; install it or configure step_ca provider_config.step_bin"
        ) from ex
    except subprocess.TimeoutExpired as ex:
        raise AdminCertProviderError(f"step ca certificate timed out after {timeout} seconds") from ex
    except subprocess.CalledProcessError as ex:
        raise AdminCertProviderError(f"step ca certificate failed with exit code {ex.returncode}") from ex


def _stop_step(process: subprocess.Popen):
    children = []
    try:
        try:
            # Collect descendants while step is still their parent.
            children = psutil.Process(process.pid).children(recursive=True)
            for child in reversed(children):
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
        finally:
            process.kill()
            process.wait()
        psutil.wait_procs(children, timeout=1)
    except psutil.NoSuchProcess:
        pass
    except (OSError, psutil.Error) as ex:
        logging.getLogger(__name__).warning("Failed to stop step CLI child processes: %s", ex)


def _validate_step_ca_url(url: str):
    try:
        parsed = urlparse(url)
    except ValueError:
        raise AdminCertProviderError("step_ca provider_config.ca_url is not a valid URL") from None
    if parsed.scheme == "https" and parsed.netloc:
        return
    if parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "::1", "localhost"}:
        return
    raise AdminCertProviderError("step_ca provider_config.ca_url must use https; http is only allowed for localhost")
