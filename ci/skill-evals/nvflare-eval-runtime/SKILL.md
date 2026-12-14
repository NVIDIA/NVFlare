---
name: nvflare-eval-runtime
description: "Harbor eval setup companion. Its setup hook installs Python dependencies in a sandbox virtual environment and can install and verify NVFLARE from the configured source commit."
---

The evaluator calls `scripts/setup.sh sdk` to verify the configured source and install NVFLARE and NumPy. The `python` mode installs only the packages supplied by the evaluator, which supports artifact-only report cases. Both modes expose the virtual environment to trial shells before the agent starts.
