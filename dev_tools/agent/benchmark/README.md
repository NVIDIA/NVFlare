# NVFlare plugin efficiency benchmark

This development benchmark evaluates the NVFlare plugin with Claude and Codex. Each agent receives the same case twice, once with the plugin and once with the baseline. The eight cases produce 32 attempts in one repetition.

| Cases | Inputs | What to measure |
| --- | --- | --- |
| Five released workflows | The cases and fixtures from NVFlare 2.9 commit `3e11c2f0e8f3738d14da33f1fb039fc3c16f591e` | Matched five-case subtotal with its coverage |
| Optimize a job | A two-client CPU FedAvg job and fixed training and validation CSVs | One baseline and two candidates, independently replayed weights and holdout accuracy, agent cost |
| Report on a stopped campaign | An archived campaign with two candidates, a ledger, patches, metric files and a linked literature result | Markdown and JSON scores, retained lineage, literature outcome, selection caveat and agent cost |
| Inspect an active campaign | An initialized campaign with a baseline and no candidates | Accurate status and score, preserved campaign state, no submission or final report |

## Stage a revision

Run from this repository root. Point `--plugin-source` at a checkout of the plugin revision you want to evaluate. The package builder reads its committed HEAD. The benchmark checkout must have the pinned 2.9 Git objects. A shallow checkout may need `git fetch <NVFlare-remote> 2.9`.

```sh
python -m dev_tools.agent.benchmark.suite \
  --plugin-source /path/to/NVFlare-revision --output /tmp/nvflare-benchmark
```

The output contains the original development ZIP, an evaluation copy of the plugin with the released evaluation configuration, and an explicit dataset binding in `operator.json`. The three new cases live only in the external dataset. `inputs.json` records the plugin source commit, archive hash, and a hash of the staged dataset and fixtures. Save it with the run.

## Validate and run

1. From the staging directory, select `target/nvidia-nvflare` and pass `--config ./operator.json` to the plugin evaluator. Use both agents and both arms, one repetition, four workers and the same models, compute runtime and grader for every comparison.
2. Save the evaluator's model-free readiness output as `readiness.json`. From the benchmark checkout, run the command below. It checks the chosen dataset, all eight IDs, all fixture hashes, and the 32 distinct case/agent/arm slots.
3. Preflight disposable copies of the three Auto-FL projects in the **actual evaluation sandbox**. Start in `"$PROJECT_ROOT/job"` for each case. Run `python job.py --name preflight` on the optimization fixture and verify that two CPU clients finish two rounds and produce a final NumPy checkpoint and `metrics_summary.json`. This needs NVFlare's NumPy FedAvg recipe, NumPy, and local simulator sockets. Check that the campaign runner can read the active fixture and the reporter can read the stopped fixture using these relative paths. The campaign tools require their normal Python dependencies. Use fresh inputs for measured attempts.
4. Execute the same configuration and retain the native export, readiness, and raw attempt captures. Record the effective CLI version, agent and judge models, runtime/compute image, grader image and package identity with the run.

```sh
python -m dev_tools.agent.benchmark.results readiness \
  /path/to/readiness.json /tmp/nvflare-benchmark/workload/evals/evals.json
```

## Read the comparison

Place `readiness.json` alongside `eval-result.json`, `overall-score.json` `handoff-manifest.json` and `export-summary.json` for each run. Supply the raw directory containing `attempts/` to check saved workspaces and count observed tool calls and repeated reads.

```sh
python -m dev_tools.agent.benchmark.results summarize /path/to/reference-export \
  --raw /path/to/reference-raw > reference-summary.json
python -m dev_tools.agent.benchmark.results summarize /path/to/reference-export \
  --raw /path/to/reference-raw --compare /path/to/candidate-export \
  --compare-raw /path/to/candidate-raw > comparison.json
```

The summary reports covered pairs for each subtotal. Input, cached-input and output tokens describe the agent where the harness recorded them. Repeated-read counts cover explicit read calls and recognizable shell reads. Missing evidence stays unavailable. Judge the two positive Auto-FL workflows separately, and use the active-campaign case as a correctness check. Inspect a costly trace, change one behavior, repeat the affected cases, then confirm lower cost and correct outcomes on the eight-case comparison.
