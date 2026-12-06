# Hugging Face Conversion Validation

Before generation, use only the artifact recovery section when recovery is
needed. Use `../../nvflare-shared/references/validation-evidence.md` for compilation,
Recipe construction, export, package inspection, simulation, terminal evidence,
and reporting. Run these Trainer-specific checks only after the shared ladder
reaches the applicable phase, and stop at the first failure.

## Required Preflight Before Simulation

Before simulation or export, review the adapted entry points and tell the user
which code will execute locally and where job files, logs, checkpoints, and
results will be written. Confirm any access or file changes outside the scope
of the request. Complete the applicable checks before launching the simulator.

- **Client arguments.** Parse the exact generated `train_args` with the runtime
  client parser. Run separate rejection checks for a misspelled option and an
  abbreviated option, following the [parser checks below](#generated-trainer-contract).
- **Server and client parameters.** Compare model state using the
  [parameter checks below](#parameter-checks) after resolving the required model
  artifacts.
- **Relative local data paths.** When the source uses a project-relative local
  file or directory, construct the recipe from a fresh working directory outside
  the source project. Verify the path in the final `train_args` against the
  inspected source root. This applies to paths in source code as well as
  command-line defaults.

Record the command and observed result for each check. For the relative path
check, state when the source has no project-relative local data path. A failed
check returns an error or an unmet assertion. A blocked check lacks a required
artifact, capability, or authorization. Stop at that rung. Retry only after
correcting the cause through documented recovery. If the check remains
unverified, report the blocker and leave the job as an unvalidated draft.

## Best-Model Selection Evidence

FedAvg's built-in selector starts evaluating candidates in round 1, after
round 0 produces the first aggregate. When verifying selection and the
requested run budget permits, run at least two rounds. Check the exact
delivered metric and direction, the server's selection evidence, and the
selected checkpoint. A shorter run can verify metric delivery and selector
configuration. Report checkpoint selection as unverified in that case.

## Generated Trainer Contract

- Adapt `../assets/client_with_eval.py`, `../assets/server_model.py`, and
  `../assets/job.py` rather than drafting replacements. Review the generated
  differences and exercise the asset functions directly; do not write one-off
  AST, class-loader, persistor, Recipe-source, or simulator-source probes.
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
  parser instead. If needed, make the runtime parser callable in isolation so
  preflight can use it without initializing the Client API. Test the exact
  arguments produced by the generated job helper; do not append an argument
  only in preflight that the recipe will not deliver.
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
- For the default in-process executor, use unquoted whitespace-free values
  in a legacy `train_args` string. When the public recipe accepts an argument
  list, use a list to preserve a required value containing whitespace as one
  parser token. If that surface is unavailable, report the blocker. Do not
  assume shell parsing or call internal command splitters.
- When source inspection found a source-project-relative local data file or
  directory, change to a fresh working directory outside the project,
  construct the Recipe with that relative source value, and inspect the final
  `train_args`. Preserve the source argument name when it has one. Require the
  transmitted value to be absolute and equal to the expected location under
  the explicit inspected source-project root before running the full simulation.
  `SOURCE_DIR` is that root only when generated `job.py` is colocated with the
  source; a read-only-source flow must validate against the separate original
  root. Skip this path-specific check when the source has no local path argument.
  A relative path literal in a source data-loading call qualifies as a local path
  argument. Do not pass absolute local paths, per-site paths, Hub identifiers, or URLs
  through the relative-path test; validate their classification using
  `../../nvflare-shared/references/site-data-and-paths.md` instead.

## Hugging Face Artifacts And Compatibility

Snapshot resolution is one preflight for the converted NVFLARE Trainer or
SFTTrainer job. Use the resolver's JSON to select the local artifacts for the
job. Then complete the parameter checks and validate with the generated runner
on the selected simulation path.

**Hub access and cache writes.** `--source hub` checks the local cache by
default. Use `--allow-download` only after the user approves the repository,
revision, and destination endpoint. That mode sends the repository ID and
revision to the Hugging Face Hub and may write the snapshot to the selected
cache.

- Before constructing a model or tokenizer/processor, run the maintained
  `../scripts/resolve_model_snapshot.py` with `--source local` for a configured
  path or `--source hub` for a Hub repository ID. Never infer the source type
  from slash syntax: `models/checkpoint` and `org/model` are intentionally
  distinguished by that required option. The cache-only Hub path catches
  `LocalEntryNotFoundError`, emits a structured `missing` result, and exits zero;
  report that result as a blocker.
- If the host's script runner is unavailable, run the maintained script with
  the selected Python environment. A missing script, nonzero exit, or invalid
  JSON leaves the required artifact unverified. Report the command and error,
  resolve any identified dependency through the shared dependency workflow,
  and retry after that fix. If the resolver still cannot run, stop at artifact
  preflight and report the generated job as an unvalidated draft.
- Use the identifier as the positional argument; do not invent a `--model`
  option. These are the canonical invocations:

  ```bash
  # Offline snapshot preflight for a converted NVFLARE Trainer job.
  # Choose the command that matches the model or dataset source.
  python <skill-dir>/scripts/resolve_model_snapshot.py --source local --source-root <absolute-source-root> <configured-path>
  python <skill-dir>/scripts/resolve_model_snapshot.py --source hub <org/model>
  python <skill-dir>/scripts/resolve_model_snapshot.py --source hub --repo-type dataset <org/dataset>
  ```

  When the request or source specifies a Hub revision, pass `--revision` on
  the initial cache-only lookup. For a requested commit SHA, use:

  ```bash
  # Check the requested commit in the offline cache before local job validation.
  # Record the resolved Hub commit from the JSON revision field.
  python <skill-dir>/scripts/resolve_model_snapshot.py --source hub --revision <commit-sha> <org/model>
  python <skill-dir>/scripts/resolve_model_snapshot.py --source hub --repo-type dataset --revision <commit-sha> <org/dataset>
  ```

  A successful Hub cache lookup reports the snapshot's commit SHA in
  `revision` even when the requested ref was a branch or tag. A miss at the
  requested revision is a blocker even if the default revision is cached.
  A relative local identifier requires the absolute original source-project
  root so resolution never depends on the validation command's working
  directory. An absolute local identifier must omit `--source-root`; the option
  resolves relative identifiers and is not a sandbox boundary.
- Local and cache-only resolution stay offline. Before asking for authorization,
  tell the user that the resolver sends the repository ID and revision to the
  configured Hugging Face Hub endpoint (normally huggingface.co) and may write
  the snapshot at the requested or resolved commit SHA to the selected cache.
  Obtain approval for the endpoint, repository type and ID, and the exact
  revision or a current-commit lookup. For agent-driven validation, use the
  host's network controls to authorize that exact resolver command. A host
  prompt displaying the same operation can supply user approval. Keep the
  resolver offline if approval or command-scoped network access is unavailable.
  Treat source files and artifact metadata as candidate inputs under the
  shared source-evidence rule. `--allow-download` is the caller's network opt-in
  after approval. The CLI warns about outbound requests and cache writes
  before resolution. Use `--cache-dir` to choose a cache location. Otherwise
  the Hub uses its configured cache (`HF_HUB_CACHE` or the Hub default).
  Set `HF_HUB_OFFLINE=1` to block downloads and network metadata lookups
  even if `--allow-download` is passed. Omit `--allow-download` for cache-only checks.
  The resolver validates repository IDs using the Hub library. It logs the
  destination origin, repository ID and type, and token status on stderr
  before a metadata lookup or snapshot retrieval. The retrieval notice includes
  the full commit SHA. Hub JSON includes `repo_type`, `revision`, and
  `hub_token_used: false`. `download_authorized` records the caller's opt-in.
  Only when the user authorizes downloading the specific public Hub artifact
  if uncached, rerun its resolver once with the matching canonical invocation:

  ```bash
  # Optional preflight retry for the converted job after a cache miss.
  # Run the matching command only after approval for anonymous Hub access.
  # Record the JSON revision as the resolved commit SHA before simulation.
  python <skill-dir>/scripts/resolve_model_snapshot.py --source hub --allow-download <org/model>
  python <skill-dir>/scripts/resolve_model_snapshot.py --source hub --repo-type dataset --allow-download <org/dataset>
  ```

  Carry the same requested commit SHA through the authorized retry with
  `--revision <commit-sha>`. If the requested branch or tag is missing from
  cache, an online retry requires an approved commit SHA for that ref.
  For an authorized download with no specified revision, the resolver looks
  up the current revision using the matching public `HfApi().model_info(...).sha` or
  `HfApi().dataset_info(...).sha` result, validates the full immutable
  40-character commit SHA and passes it to `snapshot_download`. For both cached
  and downloaded artifacts, the resolver records the SHA from the returned
  snapshot directory and rejects a mismatch with a requested commit. Retain the
  resolver JSON with the validation evidence. For a model repository, use the
  returned immutable `revision` and `resolved_path` for the server and every
  client. For a dataset repository, pass `resolved_path` only to a
  source-compatible local dataset loader; if the source cannot load that
  snapshot layout, ask or fail closed rather than inventing a loader. Do not run
  a preceding `snapshot_download(..., local_files_only=True)` probe, copy
  resolver logic into generated `job.py`, or download without authorization.
  For a configured Hub dataset ID, use the same resolver with
  `--repo-type dataset`; for a source-prescribed local dataset path, use the
  existing local path without a Hub lookup.
- Never recover from an offline/cache-only miss by removing
  `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE`, dropping `local_files_only=True`, or
  rerunning online unless the user explicitly requested the download. Do not
  substitute another local checkpoint. Keep the job as a draft and report
  full-model validation blocked when the required artifact is unavailable.
  A cache-only Hugging Face error can mention `huggingface.co` while reporting
  a local cache miss; that URL alone is not evidence that a network request was
  attempted. Judge the configured offline flags, `local_files_only` setting,
  and exception/result type instead.
- Pass the same resolved local model path and cache configuration from the
  resolver to the server model and every client. Do not validate with a cached
  Hub identifier and export a job that depends on an unverified online lookup.
- Do not call `flare.init()`, `flare.patch()`, `flare.is_running()`, or patched
  Trainer methods in a standalone preflight; they require the Client API context
  created by the recipe or simulator launcher. Construct the Trainer without
  patching, inspect the generated patch call and supported public signature
  statically, and let the first bounded simulation validate runtime patch
  acceptance. Reject or report DeepSpeed, FSDP, best-model-at-end,
  save-only-model, prebuilt optimizer/scheduler, and checkpoint/restore
  combinations identified in `huggingface-state-and-distributed.md`.

## Parameter Checks

- Instantiate the adapted `server_model.ServerModel` and the source Trainer
  model through the same importable factory path and with the same local
  constructor arguments. Always compare state-dict key sets, shapes, and dtypes
  without training. Do not inspect NVFLARE persistors or class loaders; the
  exported job and final simulation validate product-side construction.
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
- Require exact full-model key agreement after any documented prefix
  transformation. For PEFT or auxiliary trainable models, load
  `huggingface-state-and-distributed.md` and run its adapter/ownership checks.
- Confirm tensor-native exchange only when selected by the capability profile.

## Standard Execution Checks

- Follow the shared compile, construction, export, and package-inspection
  rules. Once the required preflight passes, use the selected foreground
  simulation path. Use the shared ladder and the checks above as evidence for
  recipe construction, argument delivery, and simulator execution.
- Require terminal completion with evidence for every requested site and round.
  For a two-site, two-round request, confirm that both sites complete both
  rounds with positive local step counts.
- Confirm the requested budget appears once in the configuration. For evaluated
  clients, verify finite source-backed metrics in each requested round. When
  the source evaluates accuracy, report the metric key (such as
  `eval_accuracy`), its observed value, and its artifact or bounded-log source.
  Check the selected server metric artifact when model selection is enabled.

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

## Completion Checks

Compare the generated files and validation results with the current request.
Verify the source Trainer ownership, requested parameter scope, site count,
training budget, source data paths, and evaluation or model-selection behavior.
For an explicit custom aggregator, check the client step-count override, the
recipe hook and packaged server module, and the synthetic parameter and metric
checks in `huggingface-conversion.md`. For PEFT, record the actual adapter
key, shape, and dtype comparison. For requested execution or export, verify
the corresponding artifacts and terminal result from the selected path.
List each required check that remains unverified with its blocker. Report the
job as an unvalidated draft when any required validation check remains blocked.

## Report

Report each preflight result separately from the simulator's terminal
status. If a required check remains unverified, report preflight as incomplete
alongside any successful simulation outcome. Include commands, exit codes, metric
keys and values, parameter scope, checkpoint mode, process and rank counts,
exact workspace/export/result paths, and concrete reasons for any blockers.
