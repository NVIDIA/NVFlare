# Hugging Face Conversion Validation

Use `../../nvflare-shared/references/validation-evidence.md` for compilation,
Recipe construction, export, package inspection, simulation, terminal evidence,
and reporting. Run these Trainer-specific checks only after the shared ladder
reaches the applicable phase, and stop at the first failure.

## Generated Trainer Contract

- Adapt the [Trainer client](../assets/client_with_eval.py),
  [server model](../assets/server_model.py) and [job](../assets/job.py) templates.
  Review the generated differences. Exercise the asset functions directly and
  do not write one-off AST, class-loader, persistor, Recipe-source, or simulator-source probes.
- Confirm the generated client keeps one persistent Trainer, one
  `flare.patch(trainer)` call, no manual model receive/send path, and the
  source-prescribed evaluate/train sequence.
- Keep model, tokenizer/processor, datasets, collator, Trainer arguments, and
  callbacks outside the FL round loop. The generated FL client must always
  reach `flare.init()` and `flare.patch(trainer)`; preserve standalone behavior
  only behind an explicit non-client entry parameter.
- Pass the final generated `train_args` through the client entry's actual
  argument mechanism and actual dataclass types in parse-only mode; reject every
  unused argument. When the generated client uses `HfArgumentParser`, construct
  it with `allow_abbrev=False` and parse with the same project and framework
  dataclass types. When it preserves `argparse` or another parser, use that
  parser instead. Test the exact arguments produced by the generated job helper;
  do not append an argument only in preflight that the recipe will not deliver.
- Run intentional typo and abbreviation rejection cases through the shared
  assertion-wrapper rule. `HfArgumentParser.parse_args_into_dataclasses()` may
  raise `ValueError` for unused arguments rather than `SystemExit`; the wrapper
  must catch that exact `ValueError`, confirm its diagnostic names the rejected
  argument, and treat the rejection as success so the wrapper itself exits zero.
  A wrapper that catches only `SystemExit` is invalid.
- Version-check only fields claimed to belong to a framework
  `TrainingArguments` or `SFTConfig` base class. Preserve a project-defined
  subclass field when its source definition is verified and the actual parser
  accepts it.
- For the default in-process executor, require unquoted whitespace-free
  `train_args` values. Do not assume shell parsing or call internal command
  splitters. If a required value contains whitespace and no documented
  structured argument surface exists, fail closed.
- Only when source inspection found a source-project-relative local file or
  directory argument, change to a fresh working directory outside the project,
  construct the Recipe with that relative source value, and inspect the final
  `train_args`. Require the source argument name to be unchanged and its
  transmitted value to be absolute and equal to the expected location under
  the explicit inspected source-project root before running the full simulation.
  `SOURCE_DIR` is that root only when generated `job.py` is colocated with the
  source; a read-only-source flow must validate against the separate original
  root. Skip this path-specific check when the source has no local path argument.
  Do not pass absolute local paths, per-site paths, Hub identifiers, or URLs
  through the relative-path test; validate their classification using
  `../../nvflare-shared/references/site-data-and-paths.md` instead.

## Hugging Face Artifacts And Compatibility

### Local paths and cached snapshots

Before loading a model, tokenizer, processor or dataset, run
[`../scripts/resolve_model_snapshot.py`](../scripts/resolve_model_snapshot.py)
for each required snapshot. Choose `--source local` or `--source hub` from the source
configuration. A slash in `models/checkpoint` or `org/model` cannot distinguish them.
Use a positional identifier and do not invent a `--model` option.

| Input to the converted NVFLARE Trainer job | Local or cache-only lookup |
| --- | --- |
| Relative path in the original project | `python <skill-dir>/scripts/resolve_model_snapshot.py --source local --source-root <absolute-source-root> <configured-path>` |
| Model for the server and Trainer client | `python <skill-dir>/scripts/resolve_model_snapshot.py --source hub <org/model>` |
| Dataset for the Trainer client | `python <skill-dir>/scripts/resolve_model_snapshot.py --source hub --repo-type dataset <org/dataset>` |

Use the original absolute project root for relative paths. It resolves paths without
restricting access to that directory. Omit `--source-root` for absolute paths.
Keep source-prescribed local datasets local. For a configured Hub revision, pass
the same `--revision` on the cache lookup.

On a cache miss the resolver catches `LocalEntryNotFoundError`, emits a structured
`missing` result and exits zero. Keep the job as a draft and report full-model validation blocked. Never
substitute another checkpoint, clear offline flags or retry online automatically.
A cache-only error can mention `huggingface.co` but that URL alone is not evidence
that a network request was attempted. Check offline flags, `local_files_only`
and the exception or result type.

### Optional Hub network access

- Stay cache-only when `HF_HUB_OFFLINE` or `TRANSFORMERS_OFFLINE` is enabled.
  Before any Hub request, disclose the endpoint, model or dataset ID, repository type
  and revision. Requests are anonymous and can include library and Python versions.
  Local paths and Hub tokens stay on the host.
- For a specified revision, require its full SHA and add `--revision <full-commit-sha>`
  to the matching command. If no revision was specified, explain that a metadata
  request to `HfApi().model_info(...).sha` or
  `HfApi().dataset_info(...).sha` will select the current commit. The resolver validates
  the full immutable 40-character commit SHA before passing it to `snapshot_download`.
- Record explicit user approval in the session for the specific public Hub artifact,
  revision or metadata lookup, and download. Only then rerun its resolver once with the matching
  canonical invocation. Approval for a model does not cover a dataset.

| Approved artifact | Network-enabled lookup for this artifact only |
| --- | --- |
| Model | `python <skill-dir>/scripts/resolve_model_snapshot.py --source hub --allow-download <org/model>` |
| Dataset | `python <skill-dir>/scripts/resolve_model_snapshot.py --source hub --repo-type dataset --allow-download <org/dataset>` |

Do not run a separate `snapshot_download(..., local_files_only=True)` probe, copy
resolver logic into generated `job.py`, or download without authorization.

### Use resolved paths in the templates

- Before loading inputs or simulating, require `status="available"` and an existing
  local `resolved_path` for each required snapshot. If `download_authorized` is true,
  match the repository type, ID and pinned commit to the user's recorded approval
  or approved lookup. Stop on missing evidence or mismatch. Report `repo_type`,
  `identifier`, `revision` and `download_authorized` for Hub inputs. The flag only
  records whether the caller enabled network access.
- In the job adapted from `assets/job.py`, pass the same resolved local model path
  and cache configuration to `server_model.ServerModel` and every client. Use the
  pinned snapshot's `resolved_path` as `model_name_or_path`. Never export a job
  that depends on an unverified online lookup.
- In the client adapted from `assets/client_with_eval.py`, have `trainer_factory` pass `resolved_path` only
  to a source-compatible local dataset loader. If the source cannot read the
  snapshot layout, ask or fail closed rather than inventing a loader.

### Trainer preflight

- Do not call `flare.init()`, `flare.patch()`, `flare.is_running()`, or patched
  Trainer methods in a standalone preflight; they require the Client API context
  created by the recipe or simulator launcher. Construct the Trainer without
  patching, inspect the generated patch call and supported public signature
  statically, and let the first bounded simulation validate runtime patch
  acceptance. Stop and report unsupported DeepSpeed, FSDP, best-model-at-end,
  save-only-model, prebuilt optimizer/scheduler, and checkpoint/restore
  combinations identified in `huggingface-state-and-distributed.md`.

## Parameter Checks

- Instantiate the adapted `server_model.ServerModel` and the source Trainer
  model through the same importable factory path and with the same local
  constructor arguments. Do not inspect NVFLARE persistors or class loaders.
- For adapter exchange (including `params_scope="auto"` on a PEFT model), first
  verify that `default` is the only active and trainable adapter using the checks
  in `huggingface-state-and-distributed.md`. Stop on a mismatch or unknown state
  even if the initial weights match.
- Compare state-dict key sets, shapes, and dtypes without training.
  Limit these checks and the value checks below to the exchanged state.
  Require exact full-model key agreement only for full-model exchange.
  For adapter exchange, use the state from
  `get_peft_model_state_dict(model)` on the Trainer's unwrapped PEFT model.
  Prepend any configured `server_key_prefix` to every Trainer key before
  comparing with the server's unchanged exported keys.
  Stop and report any key, shape or dtype mismatch.
- Before comparing values, classify checkpoint-loaded versus missing or newly
  initialized parameters from source evidence and the available model load
  report/loading information. Loading the same fixed checkpoint proves value
  determinism only for parameters actually loaded from it; a checkpoint that
  omits a task head or other exchanged parameters does not prove deterministic
  construction of the complete model.
- For checkpoint-loaded parameters, or when the factory explicitly resets all
  initialization seeds/state on every call, require exact per-tensor equality
  or an equivalent stable state hash between independently constructed source
  and server models. A single coincidentally equal run is not proof. For keys
  reported as missing/newly initialized without a deterministic reset, require
  matching keys, shapes, and dtypes, record their names and provenance, and do
  not require their independently initialized values to match. If per-key
  provenance is unavailable, treat the factory as nondeterministic rather than
  assuming the entire fixed-checkpoint construction is deterministic.
- Determine this comparison policy before asserting values. Do not first run an
  unconditional full-state equality assertion and then recover by excluding
  newly initialized keys after it fails.
- Confirm tensor-native exchange only when selected by the capability profile.

## Standard Execution Checks

- Follow the shared compile, construction, export, package-inspection, and one
  final foreground simulation path. Do not add separate Recipe-method,
  argument-transport, simulator-process, or export-dispatch probes when the
  maintained job asset compiles and the public validation rungs pass.
- Require terminal completion evidence and the configured model outputs. For
  training, verify positive per-round training step counts and confirm the
  requested budget appears once.
- For jobs expected to emit evaluation metrics, require finite source-backed
  values for each scheduled evaluation round, even when model selection is
  disabled. If best-model selection is enabled, verify the selected metric in
  the recipe's required evidence (server artifacts for FedAvg).
- For an explicitly metrics-free train-only job, verify that the client skips
  evaluation and no model selector is active. Skip metric-file checks and
  report metrics as not applicable.

## Conditional Execution Checks

- When the real model may exceed host capacity, estimate server and concurrent
  client memory before simulation. Capability-check optional diagnostics such
  as `free` or `nvidia-smi`, run them separately from correctness checks, and
  make absence an exit-zero result; missing diagnostics mean capacity evidence
  is unavailable, not conversion failure. Use a reduced one-round topology
  smoke only when the real model cannot fit, keep the generated default
  unchanged, and report full-model validation blocked.
- After partial aggregation, unexplained disconnect, or exit `-9`, inspect logs
  and either reduce workload with a changed causal factor or report a resource
  blocker. Do not retry the same payload with guessed concurrency settings, and
  make at most one expensive real-model retry.
- For non-default checkpoint/restore behavior, PEFT, auxiliary trainable
  models, or DDP, load `huggingface-state-and-distributed.md` and run only its
  applicable checks.
- Do not report DDP validated from a single-process or rank-zero-only
  simulation. A DDP validation claim requires a two-process `torchrun` case in
  which each process records its launcher rank and product-resolved Client API
  rank, and the observed ranks are exactly `{0, 1}`.

## Report

Report commands, exit codes, terminal status, applicable metric keys and values,
parameter scope, checkpoint mode, process/rank count, exact workspace/export/result
paths, and unresolved validation blockers with concrete reasons.
