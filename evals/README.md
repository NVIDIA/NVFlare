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
`launch-operator.json` with `regression-operator.json`. Omitting the operator
config selects cases from the bundled member skills.

```bash
nvcarps plugin eval ./plugins/nvidia-nvflare \
  --config ./evals/launch-operator.json \
  --runtime openshell --allow-declared-access \
  --harness codex,claude --readiness
```

The counts above assume one attempt per case, harness, and arm. Review the
selected cases and runtime settings before running. The packaged
`evals/config.json` declares the sandbox access used by both arms.
For a model run, replace `--readiness` with `--output /path/to/new-run`,
using a new directory outside the plugin.
