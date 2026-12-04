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

"""Run extracted process/transport scenarios serially in a fresh pytest interpreter.

The coverage job runs every scenario in TESTS, so test moves cannot silently remove
coverage. The OS/Python matrix passes --smoke to run only SMOKE: the transport and
process-lifecycle scenarios whose behavior depends on the OS and interpreter. Other
arguments are forwarded to pytest (for example --cov-append).
"""

import subprocess
import sys
from pathlib import Path

TESTS = (
    "tests/integration_test/fast/admin_download_audit_test.py",
    "tests/integration_test/fast/autofl_process_lifecycle_test.py",
    "tests/integration_test/fast/cell_reconnect_test.py",
    "tests/integration_test/fast/cell_session_mtls_test.py",
    "tests/integration_test/fast/cloud_start_config_test.py",
    "tests/integration_test/fast/concurrent_cleanup_test.py",
    "tests/integration_test/fast/cvm_runtime_process_test.py",
    "tests/integration_test/fast/dashboard_kit_test.py",
    "tests/integration_test/fast/docker_parent_workspace_test.py",
    "tests/integration_test/fast/download_parallel_test.py",
    "tests/integration_test/fast/existing_cluster_launch_test.py",
    "tests/integration_test/fast/f3_rx_cleanup_lifecycle_test.py",
    "tests/integration_test/fast/fedbuff_optional_import_test.py",
    "tests/integration_test/fast/grpc_peer_identity_test.py",
    "tests/integration_test/fast/flower_http_transport_test.py",
    "tests/integration_test/fast/f3_heartbeat_backpressure_test.py",
    "tests/integration_test/fast/hf_distributed_contract_test.py",
    "tests/integration_test/fast/http_frame_size_test.py",
    "tests/integration_test/fast/job_cert_binding_live_test.py",
    "tests/integration_test/fast/job_log_lease_process_test.py",
    "tests/integration_test/fast/lightning_step_sync_ddp_test.py",
    "tests/integration_test/fast/lightning_step_sync_persistent_workers_test.py",
    "tests/integration_test/fast/launch_path_arguments_test.py",
    "tests/integration_test/fast/multicloud_source_test.py",
    "tests/integration_test/fast/openshift_scripts_test.py",
    "tests/integration_test/fast/harness_process_cleanup_test.py",
    "tests/integration_test/fast/peer_admin_authorization_test.py",
    "tests/integration_test/fast/preflight_transport_test.py",
    "tests/integration_test/fast/process_launcher_lifecycle_test.py",
    "tests/integration_test/fast/recipe_log_config_test.py",
    "tests/integration_test/fast/resource_stats_cpu_process_test.py",
    "tests/integration_test/fast/resource_stats_task_process_test.py",
    "tests/integration_test/fast/routed_stream_error_test.py",
    "tests/integration_test/fast/server_transit_e2e_test.py",
    "tests/integration_test/fast/slurm_command_resolution_test.py",
    "tests/integration_test/fast/slurm_task_worker_test.py",
    "tests/integration_test/fast/slurm_task_session_test.py",
    "tests/integration_test/fast/step_ca_admin_cert_process_test.py",
    "tests/integration_test/fast/streaming_pass_through_test.py",
    "tests/integration_test/fast/task_execution_process_test.py",
    "tests/integration_test/fast/task_supervisor_process_test.py",
    "tests/integration_test/fast/task_worker_descendants_test.py",
    "tests/integration_test/fast/tdx_reference_migration_test.py",
    "tests/integration_test/fast/traffic_stats_process_test.py",
    "tests/integration_test/fast/vault_supervisor_test.py",
    "tests/integration_test/fast/worker_process_cleanup_test.py",
    "tests/integration_test/fast/workspace_cleanup_process_test.py",
    "tests/integration_test/fast/workspace_transfer_bootstrap_mtls_test.py",
)

SMOKE = (
    "tests/integration_test/fast/cell_reconnect_test.py",
    "tests/integration_test/fast/cell_session_mtls_test.py",
    "tests/integration_test/fast/f3_rx_cleanup_lifecycle_test.py",
    "tests/integration_test/fast/grpc_peer_identity_test.py",
    "tests/integration_test/fast/harness_process_cleanup_test.py",
    "tests/integration_test/fast/http_frame_size_test.py",
    "tests/integration_test/fast/process_launcher_lifecycle_test.py",
    "tests/integration_test/fast/routed_stream_error_test.py",
    "tests/integration_test/fast/server_transit_e2e_test.py",
    "tests/integration_test/fast/worker_process_cleanup_test.py",
)

assert set(SMOKE) <= set(TESTS), "SMOKE must be a subset of TESTS"


if __name__ == "__main__":
    args = sys.argv[1:]
    tests = SMOKE if "--smoke" in args else TESTS
    raise SystemExit(
        subprocess.call(
            [sys.executable, "-m", "pytest", "-q", "-rs", *(a for a in args if a != "--smoke"), *tests],
            cwd=Path(__file__).resolve().parents[1],
        )
    )
