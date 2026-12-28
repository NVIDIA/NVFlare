---
name: nvflare-eval-runtime
description: "Local Harbor evaluation setup. The Docker build installs Python dependencies in a sandbox virtual environment and can install and verify NVFLARE from the configured source commit."
---

The local runner uses `scripts/setup.sh sdk` to install NVFLARE from the configured SDK URL along with NumPy and any extra packages. The `python` mode installs only the packages supplied by the runner for artifact-only report cases. Both modes expose the virtual environment to trial shells before the agent starts.
