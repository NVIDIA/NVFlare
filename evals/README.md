# Evaluate the packaged NVFlare plugin

Use a checkout of the revision containing the plugin under test. The operator
configs in this directory select a repository dataset and bind it to
`plugins/nvidia-nvflare/`. The evaluator stages each case's inputs from the
checkout for both the plugin-enabled attempt and its matched baseline.

| Operator config | Dataset (from repository root) | Cases | Attempts with Codex and Claude |
| --- | --- | ---: | ---: |
| `evals/launch-operator.json` | `evals/evals.json` | 5 | 20 |
| `evals/regression-operator.json` | `regression-evals.json` | 107 | 428 |

Run the readiness check below from the repository root. It previews the selected
suite without calling a model. To preview the full regression suite, replace
`launch-operator.json` with `regression-operator.json`.

```bash
nvcarps plugin eval ./plugins/nvidia-nvflare \
  --config ./evals/launch-operator.json \
  --runtime openshell --allow-declared-access \
  --harness codex,claude --readiness
```

To run the five-case release suite in CI, check out the matching NVFlare
revision with its fixtures and pass the launch operator config. With
NVCARPS 1.3.1437, a bare `plugin eval` looks for a suite inside the plugin and
reports `MISSING_NATIVE_DATASET` for this package. The `--run-skill-evals`
option selects the original member suites, whose case fields this CLI rejects
with `INVALID_NATIVE_EVALS`. Use the launch config for release evidence.

The counts above assume one attempt per case, harness, and arm. Review the
selected cases and runtime settings before running. The packaged
`evals/config.json` declares the sandbox access used by both arms.
For a model run, replace `--readiness` with `--output /path/to/new-run`,
using a new directory outside the plugin.

## Reproducing the release benchmark

The repository records SHA-256 hashes for the published benchmark and its
five-case run in [benchmark-inputs.json](benchmark-inputs.json). The 1.0.3
inputs came from [the evaluated checkout](https://github.com/NVIDIA/NVFlare/commit/0454bea45138e1293901850f6e52c7f77e1aeda9).
The package check verifies the benchmark, launch operator, runtime config,
dataset and every fixture staged for those five cases. It also requires both
the plugin and baseline arms in the launch operator.

Keep the record with its benchmark. When an evaluated input changes, run the
revised suite and review the new benchmark and input hashes before replacing
the record. The NVIDIA signature authenticates the distributed package,
including the benchmark. NVFlare repository review and CI maintain the
association with the external evaluation inputs.
