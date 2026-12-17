<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Evaluate the NVFlare development plugin

Run the package check from [PLUGIN.md](../../../PLUGIN.md) at the commit you
want to evaluate. It creates a `candidate/` directory containing the unsigned
plugin, its ZIP, and a sibling `evals/` directory. Both suites use the same
plugin and give the plugin-enabled and baseline attempts the same fixtures.
The launch suite covers five workflows. The regression suite includes the
evaluation cases declared by the member skills at that commit.

The FedStats launch case generates 1,000 synthetic grayscale PNGs in the
trial workspace. Both arms get the same generator. Auto-FL demo cases use
the member's self-contained job and client. The stopped-campaign report
uses the plugin's complete campaign history and matching grading criteria
so the runner can also verify the campaign status.

Each case with files gets its own project directory. The agent sees the project
files and a working directory that gives no indication of the expected skill.
When extracting the artifact, keep hidden directories. In particular, campaign
status and reporting use the supplied `.nvflare/autofl/` history.

You can also download the **nvidia-nvflare-development-package** artifact from
the Plugin Package workflow. Extract its contents into a directory and unzip
the plugin ZIP there so `nvidia-nvflare/` and `evals/` are siblings.

## Preview and run a suite

Configure the Codex and Claude models, inference credentials, and OpenShell
runtime in the evaluator environment. A readiness preview can list every
planned attempt and still report missing model settings or skip runtime
inspection. Check its diagnostics and readiness status before starting a run.
From the directory containing `nvidia-nvflare/` and `evals/`, use:

```bash
nvcarps plugin eval ./nvidia-nvflare --config ./evals/launch-operator.json \
  --runtime openshell --allow-declared-access --harness codex,claude --readiness
```

With one attempt per case, the launch suite selects 20 attempts across both
agents and both arms. Use `./evals/regression-operator.json` for the full member
suite. For a model run, replace `--readiness` with `--output /path/to/new-run`.
Keep its output outside the candidate directory.

## Retain the benchmark with its inputs

The package check writes `evals/launch-inputs.json` before evaluation. Keep
that snapshot and the candidate with the run. After generating the five-case
benchmark from the run, use the following commands from the NVFlare checkout:

```bash
python -m dev_tools.agent.plugin_validation.benchmark_inputs record \
  --candidate /tmp/nvflare-plugin-checks/candidate \
  --benchmark /path/to/run/BENCHMARK.md --record /path/to/run/benchmark-inputs.json
python -m dev_tools.agent.plugin_validation.benchmark_inputs verify \
  --candidate /tmp/nvflare-plugin-checks/candidate \
  --benchmark /path/to/run/BENCHMARK.md --record /path/to/run/benchmark-inputs.json
```

Recording checks the current inputs against the pre-run snapshot. Verification
checks the retained report and inputs by SHA-256. Retain the record with the
reviewed evidence for that run. It documents which package and inputs accompanied
the report. Evaluator evidence and release signatures are reviewed separately.
