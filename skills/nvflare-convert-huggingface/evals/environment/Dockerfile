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
    --index-url https://download.pytorch.org/whl/cpu "torch==2.13.0"

# Both evaluation arms build from this NVFLARE revision and task dependency set.
RUN NVFL_BASE_VERSION=2.10.0 python -m pip install --no-cache-dir \
    "nvflare @ https://github.com/NVIDIA/NVFlare/archive/${NVFLARE_EVAL_REVISION}.tar.gz" \
    "accelerate==1.16.0" \
    "datasets==5.2.0" \
    "transformers==5.26.0" \
    "peft==0.22.0" \
    "trl==1.19.0"

RUN python -c "from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe; from transformers import Trainer; from trl import SFTTrainer" \
    && nvflare agent inspect source --schema >/dev/null \
    && nvflare recipe show fedavg-pt --format json >/dev/null

# Install Codex at build time so trial pods can start without NVM or npm downloads.
ARG CODEX_CLI_VERSION=0.174.0
COPY --from=node:22.16.0-bookworm-slim /usr/local/bin/node /usr/local/bin/
COPY --from=node:22.16.0-bookworm-slim /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/npm
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && npm install --global --no-audit --no-fund --fetch-retries=0 --fetch-timeout=60000 "@openai/codex@${CODEX_CLI_VERSION}" \
    && npm cache clean --force

# Preserve regular files when uv installs skills or dependencies from its cache.
ENV UV_LINK_MODE=copy
RUN /bin/bash -elc 'node --version \
    && CODEX_HOME=/root/.codex-image-check codex --version \
    && rm -rf /root/.codex-image-check \
    && python -m pip check \
    && uv --version \
    && command -v nvflare'
