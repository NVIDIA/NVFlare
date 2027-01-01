#!/usr/bin/env bash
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

set -euo pipefail

mode=${1:?Usage: setup.sh sdk|python [package ...]}
shift

case "$mode" in
    sdk)
        sdk_url=${NVFLARE_EVAL_SDK_URL:-}
        if [[ -z "$sdk_url" ]]; then
            source_sha=${NVFLARE_EVAL_SOURCE_SHA:?Set NVFLARE_EVAL_SDK_URL or NVFLARE_EVAL_SOURCE_SHA}
            if [[ ! "$source_sha" =~ ^[0-9a-f]{40}$ ]]; then
                printf '%s\n' 'NVFLARE SDK source must be a full Git commit SHA.' >&2
                exit 1
            fi
            sdk_url="https://github.com/NVIDIA/NVFlare/archive/$source_sha.tar.gz"
            mirror=${NVFLARE_EVAL_SDK_MIRROR_BASE_URL:-}
            if [[ -n "$mirror" ]]; then
                sdk_url="${mirror%/}/$source_sha.tar.gz"
                sdk_sha256=$(curl --proto '=https' -fsSI --connect-timeout 15 --max-time 60 -- "$sdk_url" |
                    awk 'tolower($1) == "x-checksum-sha256:" { sub(/\r$/, "", $2); print tolower($2) }')
                if [[ ! "$sdk_sha256" =~ ^[0-9a-f]{64}$ ]]; then
                    printf '%s\n' 'NVFLARE SDK mirror must provide one SHA-256 checksum.' >&2
                    exit 1
                fi
                sdk_url="$sdk_url#sha256=$sdk_sha256"
                printf 'Using mirrored NVFLARE SDK for %s\n' "$source_sha"
            fi
        fi
        set -- "nvflare @ $sdk_url" "numpy==2.4.6" "$@"
        ;;
    python)
        ;;
    *)
        printf '%s\n' 'Usage: setup.sh sdk|python [package ...]' >&2
        exit 1
        ;;
esac

venv="$HOME/.nvflare-venv"
host_python=${NVFLARE_EVAL_HOST_PYTHON:-}
if [[ -z "$host_python" ]]; then
    # Skip the trial venv and any host pip that cannot install into it.
    while IFS= read -r candidate; do
        [[ "$candidate" != "$venv/bin/python3" ]] || continue
        pip_help=$("$candidate" -m pip --help 2>/dev/null) || continue
        [[ "$pip_help" == *"--python "* ]] || continue
        host_python=$candidate
        break
    done < <(type -aP python3)
fi
host_python=${host_python:?Put a python3 with pip 22.3 or later on PATH or set NVFLARE_EVAL_HOST_PYTHON}
"$host_python" -m venv --without-pip "$venv"
PIP_INDEX_URL="${NVFLARE_EVAL_PIP_INDEX_URL:-https://pypi.org/simple}" NVFL_BASE_VERSION=2.10.0 \
    "$host_python" -m pip --python "$venv/bin/python" install --no-input "$@"

mkdir -p "$HOME/.local/bin"
printf '%s\n' '#!/bin/sh' 'exec "$HOME/.nvflare-venv/bin/python" "$@"' > "$HOME/.local/bin/python"
chmod +x "$HOME/.local/bin/python"
if [[ "$mode" == sdk ]]; then
    ln -sfn "$venv/bin/nvflare" "$HOME/.local/bin/nvflare"
fi

# Login shells can reset the container PATH before loading the user's profile.
profile="$HOME/.profile"
if [[ -f "$HOME/.bash_profile" ]]; then
    profile="$HOME/.bash_profile"
elif [[ -f "$HOME/.bash_login" ]]; then
    profile="$HOME/.bash_login"
fi
path_line='export PATH="$HOME/.nvflare-venv/bin:$PATH"'
grep -qxF "$path_line" "$profile" 2>/dev/null || printf '\n%s\n' "$path_line" >> "$profile"

if [[ "$mode" == sdk ]]; then
    "$venv/bin/nvflare" --version
fi
