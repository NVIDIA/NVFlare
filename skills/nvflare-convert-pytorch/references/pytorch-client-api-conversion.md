# PyTorch Client API Conversion

This reference covers standard PyTorch training loops that already have a
`torch.nn.Module`, optimizer, data loaders, and metrics. Load
`../../nvflare-shared/references/pytorch-model-exchange.md` for PyTorch-family state-dict and
tensor payload rules before changing model exchange code.

## Canonical Path

> **Before running recipe commands.** Recipe discovery reads local metadata. Recipe construction and simulation can execute project code. Job generation, simulation, and export can write files. Confirm the exact commands, input paths, and output destinations are authorized before proceeding.

Use this path for plain PyTorch conversion:

1. Confirm PyTorch routing with `nvflare agent inspect source`.
2. For explicit FedAvg, run `nvflare recipe show fedavg-pt --format json`.
   Use `recipe list` for ambiguous or non-FedAvg selection.
3. Generate `client.py` with `nvflare.client` `receive` / `send` and
   `FLModel(params=...)` as the model exchange path.
4. Generate `job.py` that builds the selected recipe and calls
   `recipe.execute(SimEnv(...))`.
5. Select exactly one final target: run `python job.py` and inspect its
   materialized simulation workspace for local validation, or, only when the
   user requests an exported/deployable artifact, export and run that folder
   with the simulator CLI. Do not run both targets after one succeeds.

## Execution Preview

Before inspection, identify the source path and the read-only command.
Use `--redact on`, bound reads, and share only the relevant redacted routing
and diagnostic fields. Before editing, installing, or executing the job,
preview the commands, data and source paths they read, exact files they may
create or update, and directories that retain outputs. A user's request for
those actions covers the stated scope. Ask for confirmation before adding
actions, paths, or overwrites the request does not cover. If approval is
unavailable, report the proposed changes or the validation blocker.

Treat dependency installation separately. Follow the shared dependency plan
and require explicit authorization for the previewed install. For a dry-run
request, use authorized static evidence and show proposed diffs and paths in
the response. Leave disk writes, dependency installs, and execution for a
requested conversion run.

`python job.py` executes the generated job and writes simulator configs, logs, and results under the
resolved `SimEnv.workspace_root`. A non-empty `NVFLARE_SIMULATOR_WORKSPACE_ROOT`
overrides the recipe setting, so use the effective path in the preview.
`--export --export-dir` writes the generated job
under the chosen export directory and can replace an existing export of the
same job. When running an exported job with `nvflare simulator`, `-w` sets the
workspace that the command writes to. Default runtime outputs to a separate
directory. Use an authorized separate source destination when project edits
are outside scope, keeping the packaged modules together as described in
`../../nvflare-shared/references/runtime-output-guidance.md`.

HE is not supported at steps 4–5: follow the HE-not-supported rule in
`../../nvflare-shared/references/pytorch-family-recipe-selection.md`.

Follow the Source Of Truth Boundary in
`../../nvflare-shared/references/conversion-common.md`. Generate `client.py`
as an FL-only Client API entry point.

## Conversion Pattern

- Import `nvflare.client as flare`.
- Build the model, optimizer, loss, and data loaders once before the loop.
- Call `flare.init()` before setup hooks that need Client API context, such as
  `flare.get_config()` or `flare.get_site_name()`, while still keeping setup
  outside the federated round loop.
- Loop while `flare.is_running()`.
- Call `flare.receive()` to get the incoming `FLModel`.
- Load `input_model.params` into the PyTorch model with `load_state_dict`.
- Train or evaluate using the user's existing data loader and optimizer.
- Count only optimizer steps completed in the current round. The generated
  `train_one_round` helper must return this positive count; do not use an
  estimated, cumulative, or default value. For gradient accumulation, count
  optimizer updates after accumulation. For other optimizer schedules, preserve
  the source's completed-step semantics. Report a blocker if the source cannot
  establish an unambiguous count.
- Send the trained weights with the canonical plain-PyTorch payload pattern in
  `../../nvflare-shared/references/pytorch-model-exchange.md`. Do not call
  `model.cpu()`, which moves the persistent model off the training device.

## PyTorch Parameter Payload Type

Use the exact outbound payload contract and send snippet in
`../../nvflare-shared/references/pytorch-model-exchange.md`. Apply the separate
recipe-capability policy in
`../../nvflare-shared/references/pytorch-family-recipe-construction.md`; its
server disk-offload optimization does not change the client payload contract or
execution mode.

## Source Layout

Use `client.py`, `model.py`, and `job.py`, with `aggregators.py`, data setup,
and requirements files when needed. If the user requests a different layout,
follow "Generated Job Layout" in
`../../nvflare-shared/references/conversion-workflow.md`.
During export inspection, verify generated or project-local modules referenced
by server-side `class_path` config are packaged into the server app with
`recipe.add_server_file(...)` or an equivalent server-targeted API. The
`train_script` import closure packages client apps and is not enough for
per-site exports that create `app_server` separately. Installed NVFLARE,
framework, and third-party class paths stay runtime dependencies and are
validated through requirements installation plus import/preflight checks.

For standard FedAvg, package shared generated files for all clients. Do not
replace all-client deployment with explicit per-site deployment unless the
conversion has real per-site differences such as different scripts, arguments,
data-split settings, or launch behavior.

For multi-site conversion from a single-node PyTorch source, the generated
client or data-loader setup must filter the local training data by site. Do not
let every simulated site train on the full source training set unless the user
explicitly asks for shared training data or the source already provides
site-specific data that resolves to that behavior. Validation/test loaders may
remain shared only when that matches the source's validation/test semantics.
For generated Pandas partition code, follow
`../../nvflare-shared/references/site-data-and-paths.md`.

## Model Construction Consistency

Use the same model class and constructor args on server and client. Follow
the generated and serialized model guidance in
`../../nvflare-shared/references/pytorch-model-exchange.md`.

PyTorch-specific delta: the client loads `input_model.params` into the model
with `load_state_dict`, so the server-initial model and the client model must
have matching state-dict shapes (same parameter names and tensor shapes), not
only matching constructor args.

Acceptable patterns include:

- a shared `model_args` dict imported by both `job.py` and `client.py`;
- an explicit recipe model config such as
  `{"class_path": "model.ModelClass", "args": model_args}` (prefer
  `class_path`; `path` is the normalized job-config key);
- a small JSON/config file read by both sides;
- explicit CLI arguments passed through recipe `train_args` and parsed by
  `client.py`, with the same values used in `job.py`.

Before simulation, validate the generated model construction path when possible
by instantiating the server-side and client-side model with the same arguments
and checking that `load_state_dict` can accept the initial parameters. Treat a
state-dict key or tensor-shape mismatch as a conversion bug, not as a reason to
change the model architecture without user approval.

## Paired Evaluation Template

Training and evaluation are a pair: every converted training loop that has
source evaluation evidence must also convert that evaluation, and its metrics
must reach the server through `FLModel.metrics`. Adapt the user's existing
evaluation code into this template. Do not synthesize metric semantics,
validation loaders, label mappings, or averaging denominators from scratch
without source evidence. If the request or selected recipe requires an
evaluation metric that the source cannot supply, ask in interactive mode or
  fail closed in unattended mode. For a train-only job, omit the evaluation
  branch, send model parameters with step metadata, and disable model selection
  under the selected recipe's documented contract.

Follow the "Best-Model Metric" contract in
`../../nvflare-shared/references/pytorch-family-recipe-construction.md`. It owns
metric-name matching and lower-is-better direction; this reference owns where
evaluation occurs in the plain-PyTorch round loop.

The self-contained runnable template ships at
`../assets/client_with_eval.py`; adapt it rather than duplicating its code here
or depending on repository `examples/`. It initializes setup once, receives and
loads the global model, evaluates that received model, handles evaluation-only
tasks, trains, and sends the canonical model payload, source-backed metric, and
the actual completed optimizer-step count for FedAvg weighting. If the source
loop cannot establish that count, ask in interactive mode or fail closed in
unattended mode instead of silently using equal client weights.

The round `FLModel.metrics` is this pre-training evaluation of the received
global model, not a post-training metric — see
`../../nvflare-shared/references/metrics-and-artifact-reporting.md`
("Received-Model Metric Ownership").

When the task is evaluation-only or cross-site evaluation, use
`flare.is_evaluate()` to send `flare.FLModel(metrics=...)` without local
training and without params.

Keep the client template's notices before each receive and send. They describe
the global parameters received and the payload fields sent to the configured
server over the NVFLARE connection. State that deployed jobs use the network.
Review the outbound metrics and metadata before running, omit sensitive
optional fields, and retain the approved metric and step metadata needed by the
recipe. Keep payload values out of the notices.

## Checkpoint Loading Safety

Generated code that loads PyTorch checkpoint files must use safe weight-only
loading: `torch.load(..., weights_only=True)`. A checkpoint that requires full
pickle unpickling or custom executable deserialization is not statically safe;
ask in interactive mode or fail closed in unattended mode instead of loading
it.

## Scope Boundaries

- Keep user model architecture and loss function unless the user asks for a
  change.
- Keep data loading local to the site and do not add code that copies private
  data into generated artifacts.
- For checkpoints, preserve user checkpoint semantics and document what is
  federated versus site-local.
- For metrics, send scalar summaries in the `metrics` field. Use
  `../../nvflare-shared/references/metrics-and-artifact-reporting.md` for generic final metrics,
  round metrics, model artifact paths, and missing-evidence reporting.

## Job Pattern Reference

Load `recipe-selection.md` for non-FedAvg or execution-mode details before
creating or updating `job.py`. Do not assume NVFLARE
repository examples are available in the user's environment.
