#!/usr/bin/env bash
set -eu
mkdir -p /tmp/nvflare/logs
bash utils/log_memory.sh > /tmp/nvflare/logs/container.txt &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
python job.py --retriever_mode container
