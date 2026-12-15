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
import os
from typing import Optional

from nvflare.fuel.f3.drivers.net_utils import MAX_PAYLOAD_SIZE
from nvflare.fuel.utils.config import Config, ConfigFormat
from nvflare.fuel.utils.config_factory import ConfigFactory
from nvflare.fuel.utils.config_service import ENV_VAR_PREFIX, ConfigService

_COMM_CONFIG_BASENAME = "comm_config"


def load_site_comm_config(site_config_dir: str) -> Optional[dict]:
    """Read the highest-priority configuration file at the root of the selected site's local directory."""
    for extension, config_format in ConfigFormat.config_ext_formats().items():
        path = os.path.join(site_config_dir, f"{_COMM_CONFIG_BASENAME}{extension}")
        if os.path.isfile(path):
            loader = ConfigFactory.get_config_loader(config_format)
            if not loader:
                raise ValueError(f"Configuration loader for {config_format.value} is unavailable: {path}")
            return loader.load_config(file_path=path).to_dict()
    return None


def get_grpc_config_options(config: Optional[dict]):
    return ((config or {}).get("grpc") or {}).get("options")


DEFAULT_MAX_MSG_SIZE = MAX_PAYLOAD_SIZE
DEFAULT_STREAMING_MAX_BLOB_SIZE = 4 * 1024 * 1024 * 1024


class VarName:

    MAX_MESSAGE_SIZE = "max_message_size"
    ALLOW_ADHOC_CONNS = "allow_adhoc_conns"
    ADHOC_CONN_SCHEME = "adhoc_conn_scheme"
    INTERNAL_CONN_SCHEME = "internal_conn_scheme"
    BACKBONE_CONN_GEN = "backbone_conn_gen"
    SUBNET_HEARTBEAT_INTERVAL = "subnet_heartbeat_interval"
    SUBNET_TROUBLE_THRESHOLD = "subnet_trouble_threshold"
    COMM_DRIVER_PATH = "comm_driver_path"
    HEARTBEAT_INTERVAL = "heartbeat_interval"
    USE_AIO_GRPC_VAR_NAME = "use_aio_grpc"
    STREAMING_CHUNK_SIZE = "streaming_chunk_size"
    STREAMING_MAX_BLOB_SIZE = "streaming_max_blob_size"
    STREAMING_ACK_WAIT = "streaming_ack_wait"
    STREAMING_WINDOW_SIZE = "streaming_window_size"
    STREAMING_ACK_INTERVAL = "streaming_ack_interval"
    STREAMING_MAX_OUT_SEQ_CHUNKS = "streaming_max_out_seq_chunks"
    STREAMING_READ_TIMEOUT = "streaming_read_timeout"
    STREAMING_SEND_TIMEOUT = "streaming_send_timeout"
    STREAMING_ACK_PROGRESS_TIMEOUT = "streaming_ack_progress_timeout"
    STREAMING_ACK_PROGRESS_CHECK_INTERVAL = "streaming_ack_progress_check_interval"
    STREAMING_RELIABLE = "streaming_reliable"
    STREAMING_RETRY_WAIT = "streaming_retry_wait"
    STREAMING_RETRY_TIMEOUT = "streaming_retry_timeout"
    STREAMING_RETRY_MAX_PENDING_BYTES = "streaming_retry_max_pending_bytes"
    SFM_SEND_STALL_TIMEOUT = "sfm_send_stall_timeout"
    SFM_CLOSE_STALLED_CONNECTION = "sfm_close_stalled_connection"
    SFM_SEND_STALL_CONSECUTIVE_CHECKS = "sfm_send_stall_consecutive_checks"
    TCP_NO_DELAY = "tcp_no_delay"

    TLS_VERIFY_HOSTNAME = "tls_verify_hostname"


def read_tls_verify_hostname(
    config: Optional[dict], default: Optional[bool] = None, *, site_only: bool = False
) -> Optional[bool]:
    """Resolve the hostname policy, retaining the caller's default when omitted."""
    name = VarName.TLS_VERIFY_HOSTNAME
    if config and name in config and config[name] is None:
        raise ValueError(f"{name} must be a boolean")
    if site_only:
        value = (config or {}).get(name, os.environ.get(f"{ENV_VAR_PREFIX}{name}".upper()))
    else:
        value = ConfigService.get_str_var(name, config, default=None)
    if value is None:
        return default
    return parse_tls_verify_hostname(value)


def parse_tls_verify_hostname(value) -> bool:
    """Apply the same strict boolean parsing to site settings and connector parameters."""
    value = str(value).lower()
    if value in ("true", "t", "yes", "y", "1"):
        return True
    if value in ("false", "f", "no", "n", "0"):
        return False
    raise ValueError(f"{VarName.TLS_VERIFY_HOSTNAME} must be a boolean")


class CommConfigurator:

    _config_loaded = False
    _configuration = None

    def __init__(self):
        # only load once!
        if not CommConfigurator._config_loaded:
            config: Config = ConfigService.load_configuration(file_basename=f"{_COMM_CONFIG_BASENAME}.json")
            CommConfigurator._configuration = None if config is None else config.to_dict()
            CommConfigurator._config_loaded = True
        self.config = CommConfigurator._configuration

    @staticmethod
    def reset():
        """Reset the configurator to allow reloading config files.

        Returns:

        """
        CommConfigurator._config_loaded = False

    def get_config(self):
        return self.config

    def get_max_message_size(self):
        return ConfigService.get_int_var(VarName.MAX_MESSAGE_SIZE, self.config, default=DEFAULT_MAX_MSG_SIZE)

    def allow_adhoc_connections(self, default):
        return ConfigService.get_bool_var(VarName.ALLOW_ADHOC_CONNS, self.config, default=default)

    def get_adhoc_connection_scheme(self, default):
        return ConfigService.get_str_var(VarName.ADHOC_CONN_SCHEME, self.config, default=default)

    def get_internal_connection_scheme(self, default):
        return ConfigService.get_str_var(VarName.INTERNAL_CONN_SCHEME, self.config, default=default)

    def get_backbone_connection_generation(self, default):
        return ConfigService.get_int_var(VarName.BACKBONE_CONN_GEN, self.config, default=default)

    def get_subnet_heartbeat_interval(self, default):
        return ConfigService.get_int_var(VarName.SUBNET_HEARTBEAT_INTERVAL, self.config, default=default)

    def get_subnet_trouble_threshold(self, default):
        return ConfigService.get_int_var(VarName.SUBNET_TROUBLE_THRESHOLD, self.config, default=default)

    def get_comm_driver_path(self, default):
        return ConfigService.get_str_var(VarName.COMM_DRIVER_PATH, self.config, default=default)

    def get_heartbeat_interval(self, default):
        return ConfigService.get_int_var(VarName.HEARTBEAT_INTERVAL, self.config, default=default)

    def use_aio_grpc(self, default):
        return ConfigService.get_bool_var(VarName.USE_AIO_GRPC_VAR_NAME, self.config, default)

    def get_streaming_chunk_size(self, default):
        return ConfigService.get_int_var(VarName.STREAMING_CHUNK_SIZE, self.config, default=default)

    def get_streaming_max_blob_size(self):
        return ConfigService.get_int_var(
            VarName.STREAMING_MAX_BLOB_SIZE, self.config, default=DEFAULT_STREAMING_MAX_BLOB_SIZE
        )

    def get_streaming_ack_wait(self, default):
        return ConfigService.get_int_var(VarName.STREAMING_ACK_WAIT, self.config, default=default)

    def get_streaming_window_size(self, default):
        return ConfigService.get_int_var(VarName.STREAMING_WINDOW_SIZE, self.config, default=default)

    def get_streaming_ack_interval(self, default):
        return ConfigService.get_int_var(VarName.STREAMING_ACK_INTERVAL, self.config, default=default)

    def get_streaming_max_out_seq_chunks(self, default):
        return ConfigService.get_int_var(VarName.STREAMING_MAX_OUT_SEQ_CHUNKS, self.config, default=default)

    def get_streaming_read_timeout(self, default):
        return ConfigService.get_int_var(VarName.STREAMING_READ_TIMEOUT, self.config, default)

    def get_streaming_send_timeout(self, default):
        return ConfigService.get_float_var(VarName.STREAMING_SEND_TIMEOUT, self.config, default=default)

    def get_streaming_ack_progress_timeout(self, default):
        return ConfigService.get_float_var(VarName.STREAMING_ACK_PROGRESS_TIMEOUT, self.config, default=default)

    def get_streaming_ack_progress_check_interval(self, default):
        return ConfigService.get_float_var(VarName.STREAMING_ACK_PROGRESS_CHECK_INTERVAL, self.config, default=default)

    def get_streaming_reliable(self, default):
        return ConfigService.get_bool_var(VarName.STREAMING_RELIABLE, self.config, default=default)

    def get_streaming_retry_wait(self, default):
        return ConfigService.get_float_var(VarName.STREAMING_RETRY_WAIT, self.config, default=default)

    def get_streaming_retry_timeout(self, default):
        return ConfigService.get_float_var(VarName.STREAMING_RETRY_TIMEOUT, self.config, default=default)

    def get_streaming_retry_max_pending_bytes(self, default):
        return ConfigService.get_int_var(VarName.STREAMING_RETRY_MAX_PENDING_BYTES, self.config, default=default)

    def get_sfm_send_stall_timeout(self, default):
        return ConfigService.get_float_var(VarName.SFM_SEND_STALL_TIMEOUT, self.config, default=default)

    def get_sfm_close_stalled_connection(self, default=False):
        return ConfigService.get_bool_var(VarName.SFM_CLOSE_STALLED_CONNECTION, self.config, default=default)

    def get_sfm_send_stall_consecutive_checks(self, default=3):
        return ConfigService.get_int_var(VarName.SFM_SEND_STALL_CONSECUTIVE_CHECKS, self.config, default=default)

    def get_tcp_no_delay(self, default=True):
        return ConfigService.get_bool_var(VarName.TCP_NO_DELAY, self.config, default=default)

    def get_int_var(self, name: str, default=None):
        return ConfigService.get_int_var(name, self.config, default=default)

    def get_float_var(self, name: str, default=None):
        return ConfigService.get_float_var(name, self.config, default=default)

    def get_bool_var(self, name: str, default=None):
        return ConfigService.get_bool_var(name, self.config, default=default)

    def get_str_var(self, name: str, default=None):
        return ConfigService.get_str_var(name, self.config, default=default)

    def get_tls_verify_hostname(self, default=False):
        return read_tls_verify_hostname(self.config, default=default)
