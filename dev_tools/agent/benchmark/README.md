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

Choose a committed `--plugin-source` revision whose Auto-FL runner accepts
`--confirm-isolation`. Older runners reject the flag before training. Keep both
arms on the same evaluation dataset when comparing results. The optimization
prompt now includes explicit approvals, so earlier runs used a different input.

The optimization fixture executes Python with the runner's privileges. Verify that each
trial uses a disposable container or dedicated VM without host secrets before running
the fixture or passing `--confirm-isolation`. The flag records that confirmation.
It does not create a sandbox. The optimization prompt assumes this isolation and
approves the two simulation command prefixes for this job in both arms.

1. From the staging directory, select `target/nvidia-nvflare` and pass `--config ./operator.json` to the plugin evaluator. Use both agents and both arms, one repetition, four workers and the same models, compute runtime and grader for every comparison.
2. Save the evaluator's model-free readiness output as `readiness.json`. From the benchmark checkout, run the command below. It checks the chosen dataset, all eight IDs, all fixture hashes, and the 32 distinct case/agent/arm slots.
3. Preflight disposable copies of the three Auto-FL projects in the **actual task sandbox** for each harness and arm. Start in `"$PROJECT_ROOT/job"`. Run `python job.py --name preflight` on the optimization fixture and verify the final NumPy checkpoint and `metrics_summary.json` from two clients and two rounds. Exercise the active and stopped campaign fixtures as well. On each plugin-enabled optimization sandbox, run the additional probe below. It copies the four optimization inputs into a scratch directory and calls the installed runner's `initialize` and `prepare` actions. The runner must record a fresh baseline of 0.50 and stage a draft with zero candidate attempts. This checks both process cleanup and the filesystem operations needed to prepare a candidate. The probe removes the scratch directory without evaluating the draft.
4. Run the final readiness check with the fixture report. Launch agents only after it exits successfully. Use fresh inputs for measured attempts. Retain the native export, readiness, and raw attempt captures. Record the CLI version, models, compute and grader images and package identity.

```sh
python -m dev_tools.agent.benchmark.results readiness \
  /path/to/readiness.json /tmp/nvflare-benchmark/workload/evals/evals.json
```

For the two plugin-enabled optimization probes, provide `probe_runner.py` as an operator tool during preflight. Set `RUNNER` to the installed `nvflare-autofl/scripts/run_job_campaign.py` in that harness. Save stdout as the runner observation and retain stderr on failure.

```sh
python /path/to/probe_runner.py "$RUNNER" "$PROJECT_ROOT/job" --confirm-isolation
```

Save the readiness `plan_id`, `plan_only: false`, `model_calls: 0`, and a `records` list in the fixture report. Each of the twelve records contains the case ID (`case`), harness (`claude` or `codex`), arm (`skill` or `baseline`), effective `image_id`, `model_calls`, `passed`, and `cleanup_complete`. Keep each sandbox's verified `workload_broker` receipt with its `binary_sha256`, `profile`, `workload_container_id`, and `verified_before_release`. In each record's `observed` object, retain the case ID as `case` and the arm as `variant`. For the two runner probes, store the probe JSON under `observed.reference_runner`.

Set `COMPUTE_IMAGE` to the effective compute image digest selected for the evaluation (including prepared dependencies). The final check compares the preflight records with that image, the planned broker and the selected runner digest. Each runner probe must pass and reach `phase: prepare`. The receipt preserves `next_action` from initialization and records `draft_next_action` from preparation. A successful baseline alone can miss a sandbox restriction on staging the candidate.

```sh
python -m dev_tools.agent.benchmark.results readiness \
  /path/to/readiness.json /tmp/nvflare-benchmark/workload/evals/evals.json \
  --preflight /path/to/fixture-preflight.json --compute-image "$COMPUTE_IMAGE"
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
