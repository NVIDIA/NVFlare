# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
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

import json
import os
import shlex
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path

import grpc
from requests import Response

from nvflare.apis.fl_constant import ConnectionSecurity, SecureTrainConst
from nvflare.fuel.f3.comm_config import get_grpc_config_options, load_site_comm_config, read_tls_verify_hostname
from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.drivers.grpc.utils import (
    get_grpc_client_credentials,
    get_grpc_client_options,
    prepare_grpc_client_tls,
)
from nvflare.fuel.f3.drivers.net_utils import enhance_credential_info, get_ssl_context


class NVFlareConfig:
    SERVER = "fed_server.json"
    CLIENT = "fed_client.json"
    ADMIN = "fed_admin.json"


class NVFlareRole:
    SERVER = "server"
    CLIENT = "client"
    ADMIN = "admin"


def try_write_dir(path: str):
    try:
        created = False
        if not os.path.exists(path):
            created = True
            os.makedirs(path, exist_ok=False)
        fd, name = tempfile.mkstemp(dir=path)
        with os.fdopen(fd, "w") as fp:
            fp.write("dummy")
        os.remove(name)
        if created:
            shutil.rmtree(path)
    except OSError as e:
        return e


def try_bind_address(host: str, port: int):
    """Tries to bind to address."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((host, port))
    except OSError as e:
        return e
    finally:
        sock.close()
    return None


def parse_overseer_agent_args(overseer_agent_conf: dict, required_args: list) -> dict:
    result = {}
    for k in required_args:
        value = overseer_agent_conf.get("args", {}).get(k)
        if value is None:
            raise Exception(f"overseer agent missing arg '{k}'.")
        result[k] = value
    return result


def construct_dummy_overseer_response(overseer_agent_conf: dict, role: str) -> Response:
    overseer_agent_class = overseer_agent_conf.get("path")
    required_args = get_required_args_for_overseer_agent(overseer_agent_class=overseer_agent_class, role=role)
    overseer_agent_args = parse_overseer_agent_args(overseer_agent_conf, required_args)
    psp = {"sp_end_point": overseer_agent_args["sp_end_point"], "primary": True}
    response_content = {"primary_sp": psp, "sp_list": [psp]}
    resp = Response()
    resp.status_code = 200
    resp._content = str.encode(json.dumps(response_content))
    return resp


def get_required_args_for_overseer_agent(overseer_agent_class: str, role: str) -> list:
    """Gets required argument list for a specific overseer agent class."""
    if overseer_agent_class == "nvflare.ha.dummy_overseer_agent.DummyOverseerAgent":
        required_args = ["sp_end_point"]
        return required_args
    else:
        raise Exception(f"overseer agent {overseer_agent_class} is not supported.")


def _prepare_data(args: dict):
    data = dict(role=args["role"], project=args["project"])
    if args["role"] == NVFlareRole.SERVER:
        data["sp_end_point"] = ":".join([args["name"], args["fl_port"], args["admin_port"]])
    return data


def _get_ca_cert_file_name():
    return "rootCA.pem"


def _get_cert_file_name(role: str):
    if role == NVFlareRole.SERVER:
        return "server.crt"
    return "client.crt"


def _get_prv_key_file_name(role: str):
    if role == NVFlareRole.SERVER:
        return "server.key"
    return "client.key"


def split_by_len(item, max_len):
    return [item[ind : ind + max_len] for ind in range(0, len(item), max_len)]


def _client_probe_params(startup: str):
    startup = Path(startup)
    client_config = startup / NVFlareConfig.CLIENT
    if client_config.is_file():
        config = json.loads(client_config.read_text())["client"]
        ca_field, cert_field, key_field = (
            SecureTrainConst.SSL_ROOT_CERT,
            SecureTrainConst.SSL_CERT,
            SecureTrainConst.PRIVATE_KEY,
        )
    else:
        admin_config = startup / NVFlareConfig.ADMIN
        config = json.loads(admin_config.read_text())["admin"] if admin_config.is_file() else {}
        ca_field, cert_field, key_field = DriverParams.CA_CERT, DriverParams.CLIENT_CERT, DriverParams.CLIENT_KEY
    security = config.get("connection_security", ConnectionSecurity.MTLS)
    comm_config = load_site_comm_config(str(startup.parent / "local"))
    params = {
        DriverParams.CONNECTION_SECURITY: security,
        DriverParams.SECURE: security != ConnectionSecurity.CLEAR,
        DriverParams.TLS_VERIFY_HOSTNAME: read_tls_verify_hostname(comm_config, site_only=True),
        DriverParams.GRPC_OPTIONS: get_grpc_config_options(comm_config),
    }
    if not params[DriverParams.SECURE]:
        return params

    credential_fields = [(DriverParams.CA_CERT, ca_field, "rootCA.pem")]
    if security != ConnectionSecurity.TLS:
        credential_fields.extend(
            [
                (DriverParams.CLIENT_CERT, cert_field, "client.crt"),
                (DriverParams.CLIENT_KEY, key_field, "client.key"),
            ]
        )
    for parameter, field, default in credential_fields:
        filename = config.get(field)
        params[parameter] = str(startup / (default if filename is None else filename))

    enhance_credential_info(params)
    return params


def check_grpc_server_running(startup: str, host: str, port: int, token=None) -> bool:
    params = _client_probe_params(startup)
    options = params[DriverParams.GRPC_OPTIONS]
    if params[DriverParams.SECURE]:
        params.update({DriverParams.HOST: host, DriverParams.PORT: port, DriverParams.CONNECT_TIMEOUT: 10.0})
        try:
            peer_cert, cert_name = prepare_grpc_client_tls(params, options)
        except OSError:
            return False
        call_credentials = grpc.metadata_call_credentials(
            lambda context, callback: callback((("x-custom-token", token),), None)
        )
        credentials = get_grpc_client_credentials(params, peer_cert=peer_cert)
        composite_credentials = grpc.composite_channel_credentials(credentials, call_credentials)
        channel = grpc.secure_channel(
            target=f"{host}:{port}",
            credentials=composite_credentials,
            options=get_grpc_client_options(options, cert_name),
        )
    else:
        channel = grpc.insecure_channel(target=f"{host}:{port}", options=options)

    try:
        grpc.channel_ready_future(channel).result(timeout=10)
    except grpc.FutureTimeoutError:
        return False
    finally:
        channel.close()
    return True


def check_socket_server_running(startup: str, host: str, port: int, scheme: str = "https") -> bool:
    """Check if socket-based server is running and accessible.

    This function performs a socket connection test with optional SSL/TLS.
    It's used for HTTP/WebSocket and TCP-based FL servers.

    Args:
        startup: Path to startup directory containing certificates
        host: Server hostname or IP address
        port: Server port number
        scheme: configured transport scheme

    Returns:
        True if server is accessible, False otherwise
    """
    context = None
    try:
        params = _client_probe_params(startup)
        params[DriverParams.SCHEME] = scheme
        if params[DriverParams.SECURE]:
            context = get_ssl_context(params, ssl_server=False)
        with socket.create_connection((host, port), timeout=10) as sock:
            if context:
                with context.wrap_socket(sock, server_hostname=host):
                    pass
        return True
    except OSError:
        return False


def run_command_in_subprocess(command):
    new_env = os.environ.copy()
    process = subprocess.Popen(
        shlex.split(command),
        preexec_fn=os.setsid,
        env=new_env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
    )
    return process


def get_communication_scheme(package_path: str, config_name: str, default_scheme: str = "http") -> str:
    """Read the communication scheme from package configuration files.

    This function checks multiple sources to determine the communication scheme:
    1. For servers: fed_server.json (service.scheme)
    2. For all packages: comm_config.json in local/ or startup/ directories

    Args:
        package_path: Path to the package directory
        config_name: Name of the configuration file (fed_server.json, fed_client.json, fed_admin.json)
        default_scheme: Default scheme to return if no scheme is found

    Returns:
        The communication scheme (e.g., "grpc", "http")
    """
    # First try to read from fed_xxx.json
    startup = os.path.join(package_path, "startup")
    fed_config_file = os.path.join(startup, config_name)
    if os.path.exists(fed_config_file):
        try:
            with open(fed_config_file, "r") as f:
                fed_config = json.load(f)
                server_conf = fed_config.get("servers", [{}])[0]
                service_config = server_conf.get("service", {})
                scheme = service_config.get("scheme")
                if scheme:
                    return scheme.lower()
        except Exception:
            pass

    return default_scheme
