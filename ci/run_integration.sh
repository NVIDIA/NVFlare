#!/bin/bash
#
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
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
#

# Argument(s):
#   BUILD_TYPE: tests to execute, default = numpy

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_TYPE=numpy
TEST_FOLDER="tests/integration_test"
PYTHON_BIN=(python)
PYTEST_ARGS=(-v -rs --log-cli-level=INFO --capture=no)
PLAYWRIGHT_VERSION=1.64.1
FLOWER_REQUIREMENT="flwr>=1.43"
XGBOOST_REQUIREMENTS_FILE="${REPO_ROOT}/examples/advanced/xgboost/requirements.txt"
XGBOOST_FEDERATED_WHEEL_URL="${XGBOOST_FEDERATED_WHEEL_URL:-}"

# CRITICAL: Set gRPC environment variables before ANY imports that might use gRPC.
# See: https://github.com/grpc/grpc/issues/28557
export GRPC_POLL_STRATEGY="poll"
export GRPC_ENABLE_FORK_SUPPORT="False"

if [[ $# -eq 1 ]]; then
    BUILD_TYPE=$1
elif [[ $# -gt 1 ]]; then
    echo "ERROR: too many parameters are provided"
    exit 1
fi

init_pipenv() {
    echo "initializing pip environment"
    rm -f Pipfile Pipfile.lock
    export PIPENV_INSTALL_TIMEOUT=9999
    export PIPENV_TIMEOUT=9999
    # The environment is disposable and its lockfile is never reused, so skip the expensive lock step.
    export PIPENV_SKIP_LOCK=1
    pipenv install -e ".[dev]"
    export PYTHONPATH=$PWD
}

remove_pipenv() {
    echo "removing pip environment"
    pipenv --rm
    rm -f Pipfile Pipfile.lock
}

integration_test_tf() {
    echo "Run TF integration test..."
    local status
    # since running directly in container, point python to python3.12
    ln -sfn /usr/bin/python3.12 /usr/bin/python
    ln -sfn /usr/bin/python3.12 /usr/bin/python3
    # somehow the base container has blinker which should be removed
    apt remove -y python3-blinker python-blinker-doc || true
    # pipenv does not work with TensorFlow so using pip
    python3.12 -m pip install -e .[dev]
    python3.12 -m pip install tensorflow[and-cuda]
    export PYTHONPATH=$PWD
    PYTHON_BIN=(python3.12)
    clean_up_snapshot_and_job
    pushd ${TEST_FOLDER}
    set +e
    run_pytest_mode tensorflow
    status=$?
    set -e
    popd
    clean_up_snapshot_and_job
    return $status
}

add_dns_entries() {
    echo "adding DNS entries for integration test cases"
    cp /etc/hosts /etc/hosts_bak
    echo "127.0.0.1 localhost0" | tee -a /etc/hosts > /dev/null
}

remove_dns_entries() {
    echo "restoring original /etc/hosts file"
    cp /etc/hosts_bak /etc/hosts
}

clean_up_snapshot_and_job() {
    rm -rf /tmp/nvflare*
}

run_pytest() {
    "${PYTHON_BIN[@]}" -m pytest "${PYTEST_ARGS[@]}" --junitxml=./integration_test.xml "$@"
}

prepare_cifar10_data() {
    local test_mode=$1
    case $test_mode in
        client_api|client_api_qa|pytorch|cifar)
            "${PYTHON_BIN[@]}" tools/prepare_cifar10.py
            ;;
    esac
}

resolve_xgboost_federated_wheel_url() {
    if [[ -n "${XGBOOST_FEDERATED_WHEEL_URL}" ]]; then
        echo "${XGBOOST_FEDERATED_WHEEL_URL}"
        return
    fi

    local wheel_url
    wheel_url=$(grep -E '^https://.*xgboost.*\.whl$' "${XGBOOST_REQUIREMENTS_FILE}" | tail -n 1)
    if [[ -z "${wheel_url}" ]]; then
        echo "ERROR: could not find federated XGBoost wheel URL in ${XGBOOST_REQUIREMENTS_FILE}" >&2
        return 1
    fi
    echo "${wheel_url}"
}

install_xgboost_federated_wheel() {
    local wheel_url
    wheel_url=$(resolve_xgboost_federated_wheel_url) || return $?
    echo "Installing federated XGBoost wheel for XGBoost recipe tests..."
    "${PYTHON_BIN[@]}" -m pip install --force-reinstall "${wheel_url}" || return $?
    "${PYTHON_BIN[@]}" - <<'PY'
import xgboost
import xgboost.federated

print("XGBoost version is " + xgboost.__version__)
print("xgboost.federated import succeeded")
PY
}

install_dashboard_test_dependencies() {
    echo "Installing Playwright Chromium for the Dashboard browser tests..."
    "${PYTHON_BIN[@]}" -m pip install "playwright==${PLAYWRIGHT_VERSION}" || return $?
    "${PYTHON_BIN[@]}" -m playwright install --with-deps chromium || return $?
    if [[ -n "${JENKINS_URL:-}" ]] && ! command -v zip >/dev/null 2>&1; then
        # Chromium dependency setup already refreshed the APT index.
        apt-get install --yes --no-install-recommends --no-remove zip
    fi
}

run_flower_runtime_tests() {
    # Flower pins older FastAPI, Starlette and Uvicorn than the dev extras install, so add it after the main run.
    if ! "${PYTHON_BIN[@]}" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
        echo "Skipping Flower runtime tests: Flower requires Python 3.11 or later."
        return 0
    fi
    echo "Run Flower runtime tests..."
    "${PYTHON_BIN[@]}" -m pip install "${FLOWER_REQUIREMENT}" || return $?
    NVFLARE_REQUIRE_FLOWER_RUNTIME=1 "${PYTHON_BIN[@]}" -m pytest "${PYTEST_ARGS[@]}" \
        --junitxml=./flower_runtime_test.xml fast/flower_runtime_test.py
}

install_monai_test_dependencies() {
    # MONAI uses TorchScript APIs removed from newer PyTorch releases.
    # Keep torch and torchvision paired; use the release's supported CI stack.
    "${PYTHON_BIN[@]}" -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu || return $?
    "${PYTHON_BIN[@]}" -m pip install monai==1.6.2 || return $?
}

run_system_test() {
    local test_mode=$1
    local status
    prepare_cifar10_data "$test_mode" || return $?
    export NVFLARE_TEST_FRAMEWORK=$test_mode
    run_pytest system_test.py
    status=$?
    unset NVFLARE_TEST_FRAMEWORK
    return $status
}

run_tensorflow_test() {
    local status
    "${PYTHON_BIN[@]}" -c "import tensorflow; print('TF version is ' + tensorflow.__version__)"
    status=$?
    if [[ $status -ne 0 ]]; then
        return $status
    fi
    export NVFLARE_TEST_FRAMEWORK=tensorflow
    export TF_FORCE_GPU_ALLOW_GROWTH=true
    run_pytest system_test.py
    status=$?
    unset TF_FORCE_GPU_ALLOW_GROWTH
    unset NVFLARE_TEST_FRAMEWORK
    return $status
}

install_cvm_policy_test_dependencies() {
    # Fast integration collects the engine-backed CVM suite by directory.
    # Keep its compiler out of the unit/premerge dependency set.
    export CVM_POLICY_EVAL_REQUIRED=1
    if [[ -n "${CVM_POLICY_EVAL:-}" ]]; then
        if [[ "${CVM_POLICY_EVAL}" != /* ]]; then
            export CVM_POLICY_EVAL="${1:-$PWD}/${CVM_POLICY_EVAL}"
        fi
        if [[ ! -f "${CVM_POLICY_EVAL}" || ! -x "${CVM_POLICY_EVAL}" ]]; then
            echo "ERROR: CVM_POLICY_EVAL must name an executable file" >&2
            return 1
        fi
        return 0
    fi
    export PATH="${CARGO_HOME:-${HOME}/.cargo}/bin:${PATH}"
    if command -v rustup >/dev/null 2>&1; then
        if ! rustup run 1.100.1 cargo --version >/dev/null 2>&1; then
            rustup toolchain install 1.100.1 --profile minimal || return $?
        fi
    else
        local installer
        installer=$(mktemp) || return $?
        if ! curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs -o "${installer}"; then
            rm -f "${installer}"
            return 1
        fi
        if ! sh "${installer}" -y --profile minimal --default-toolchain 1.100.1 --no-modify-path; then
            rm -f "${installer}"
            return 1
        fi
        rm -f "${installer}"
    fi
    export RUSTUP_TOOLCHAIN=1.100.1
}

run_pytest_mode() {
    local test_mode=$1
    local status policy_setup_status
    case $test_mode in
        fast)
            policy_setup_status=0
            install_cvm_policy_test_dependencies "${REPO_ROOT}" || policy_setup_status=$?
            # The FedCE compatibility suite runs the shipped MONAI training script on synthetic data.
            install_monai_test_dependencies || return $?
            install_dashboard_test_dependencies
            status=$?
            run_pytest fast || status=$?
            run_flower_runtime_tests || status=$?
            if [[ $policy_setup_status -ne 0 ]]; then
                echo "ERROR: CVM policy evaluator setup failed (exit $policy_setup_status)" >&2
                return "$policy_setup_status"
            fi
            return $status
            ;;
        slow)
            install_xgboost_federated_wheel || return $?
            run_pytest slow
            ;;
        auto)
            echo "The legacy auto example discovery mode is currently disabled; no tests to run."
            ;;
        tensorflow)
            run_tensorflow_test
            ;;
        stats)
            install_monai_test_dependencies || return $?
            run_system_test "$test_mode"
            ;;
        numpy|pytorch|auth|cifar|xgboost|client_api|client_api_qa)
            run_system_test "$test_mode"
            ;;
        *)
            echo "ERROR: unknown integration test mode: $test_mode"
            exit 1
            ;;
    esac
}

integration_test() {
    echo "Run integration test mode $1..."
    local status
    init_pipenv
    add_dns_entries
    PYTHON_BIN=(pipenv run python)
    pushd ${TEST_FOLDER}
    set +e
    run_pytest_mode "$1"
    status=$?
    set -e
    popd
    clean_up_snapshot_and_job
    remove_dns_entries
    remove_pipenv
    return $status
}

integration_test_pt() {
    echo "Run PT integration test mode $1..."
    local status
    ln -sfn /usr/bin/python3.12 /usr/bin/python
    ln -sfn /usr/bin/python3.12 /usr/bin/python3
    # somehow the base container has blinker which should be removed
    apt remove -y python3-blinker python-blinker-doc || true
    pip install -e .[dev]
    # CI machine supports CUDA 12.4; pin to known compatible versions
    pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
    export PYTHONPATH=$PWD
    add_dns_entries
    PYTHON_BIN=(python)
    clean_up_snapshot_and_job
    pushd ${TEST_FOLDER}
    set +e
    run_pytest_mode "$1"
    status=$?
    set -e
    popd
    clean_up_snapshot_and_job
    remove_dns_entries
    return $status
}

case $BUILD_TYPE in

    tensorflow)
        echo "Run TF tests..."
        integration_test_tf
        ;;
    client_api|client_api_qa|pytorch|cifar)
        echo "Run PT tests..."
        integration_test_pt "$BUILD_TYPE"
        ;;
    *)
        integration_test "$BUILD_TYPE"
        ;;
esac
