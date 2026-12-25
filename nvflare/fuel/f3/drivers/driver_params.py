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
from enum import Enum


class DriverParams(str, Enum):

    # URL components. Those parameters are part of the URL, no need to be included in query string
    # URL = SCHEME://HOST:PORT/PATH;PARAMS?QUERY#FRAG
    URL = "url"
    SCHEME = "scheme"
    HOST = "host"
    PORT = "port"
    PATH = "path"
    PARAMS = "params"
    FRAG = "frag"
    QUERY = "query"

    # Other parameters
    CA_CERT = "ca_cert"
    SERVER_CERT = "server_cert"
    SERVER_KEY = "server_key"
    CLIENT_CERT = "client_cert"
    CLIENT_KEY = "client_key"
    CONNECTION_SECURITY = "connection_security"
    TLS_VERIFY_HOSTNAME = "tls_verify_hostname"
    GRPC_OPTIONS = "grpc_options"
    CONNECT_TIMEOUT = "connect_timeout"
    QUIET_RECONNECT = "quiet_reconnect"
    CUSTOM_CA_CERT = "custom_ca_cert"
    SECURE = "secure"
    PORTS = "ports"
    LISTEN_HOST = "listen_host"
    SOCKET = "socket"
    LOCAL_ADDR = "local_addr"
    PEER_ADDR = "peer_addr"
    PEER_CN = "peer_cn"
    PEER_CERT = "peer_cert"  # DER of the authenticated peer certificate
    IMPLEMENTED_CONN_SEC = "implemented_conn_sec"


class DriverCap(str, Enum):

    SEND_HEARTBEAT = "send_heartbeat"
    REPORT_RECEIVE_PROGRESS = "report_receive_progress"
    SUPPORT_SSL = "support_ssl"


# GRPC can't handle frame size over 2G. So the limit is set to (2G-2M)
MAX_FRAME_SIZE = 2 * 1024 * 1024 * 1024 - (2 * 1024 * 1024)
MAX_HEADER_SIZE = 1024 * 1024
MAX_PAYLOAD_SIZE = MAX_FRAME_SIZE - 16 - MAX_HEADER_SIZE
