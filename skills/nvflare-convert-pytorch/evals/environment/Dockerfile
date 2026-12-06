# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM python:3.12-slim

# Install the evaluation harness agent startup tools (curl, rg, pgrep, git, jq) here
# so startup does not depend on apt access inside the sandbox.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl git jq procps ripgrep \
    && rm -rf /var/lib/apt/lists/*
ARG NVFLARE_EVAL_REVISION=c944fa923da64139811c2159ec8b45e108c100b2

RUN python -m pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu "torch==2.13.0" "torchvision==0.28.0"

# Both evaluation arms use the same NVFLARE revision and dependencies.
RUN NVFL_BASE_VERSION=2.10.0 python -m pip install --no-cache-dir \
    "nvflare @ https://github.com/NVIDIA/NVFlare/archive/${NVFLARE_EVAL_REVISION}.tar.gz"

RUN python -c "import nvflare.client; import torchvision" \
    && nvflare agent inspect source --schema >/dev/null \
    && nvflare recipe show fedavg-pt --format json >/dev/null \
    && nvflare recipe show scaffold-pt --format json >/dev/null

# Preserve regular files when uv installs skills or dependencies from its cache.
ENV UV_LINK_MODE=copy
RUN /bin/bash -elc 'python -m pip check && uv --version && command -v nvflare'
