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
