# PyTorch Client API Conversion

This reference covers standard PyTorch training loops that already have a
`torch.nn.Module`, optimizer, data loaders, and metrics. Load
`../../nvflare-shared/references/pytorch-model-exchange.md` for PyTorch-family state-dict and
tensor payload rules before changing model exchange code.

## Canonical Path

Use this path for plain PyTorch conversion:

1. Confirm PyTorch routing from the existing `nvflare agent inspect source` result.
2. Select a PyTorch-family recipe under the converter's recipe-selection step:
   use `nvflare recipe show fedavg-pt --format json` directly for explicit
   FedAvg; reserve recipe listing for ambiguous or non-FedAvg intent.
3. Generate `client.py` with `nvflare.client` `receive` / `send` and
   `FLModel(params=...)` as the model exchange path.
4. Generate `job.py` that builds the selected recipe and calls
   `recipe.execute(SimEnv(...))`.
5. Select exactly one final target: run `python job.py` and inspect its
   materialized simulation workspace for local validation, or, only when the
   user requests an exported/deployable artifact, export and run that folder
   with the simulator CLI. Do not run both targets after one succeeds.

HE is not supported at steps 4–5: follow the HE-not-supported rule in
`../../nvflare-shared/references/pytorch-family-recipe-selection.md`.

Follow the Source Of Truth Boundary in
`../../nvflare-shared/references/conversion-common.md`: `client.py` is an
FL-only Client API entry point, not a standalone/FL auto-detecting launcher.

## Conversion Pattern

- Import `nvflare.client as flare`.
- Call `flare.init()` before model or training factories and before context
  access such as `flare.get_config()` or `flare.get_site_name()`.
- Build the model, optimizer, loss, and data loaders once before the loop, not
  inside it. Reuse that state across rounds instead of reconstructing it.
- Loop while `flare.is_running()`.
- Call `flare.receive()` to get the incoming `FLModel`.
- Load `input_model.params` into the PyTorch model with `load_state_dict`.
- Train or evaluate using the user's existing data loader and optimizer.
- Return the current round's completed optimizer steps from `train_one_round`
  using the counting rules below.
- Send the trained weights with the canonical plain-PyTorch payload pattern in
  `../../nvflare-shared/references/pytorch-model-exchange.md`. Do not call
  `model.cpu()`, which moves the persistent model off the training device.

## Count Optimizer Steps Per Round

When the source calls `optimizer.step()` once per batch and completes every
batch of a loader with an exact length in every local epoch, return
`epochs * len(train_loader)` after training succeeds.

If training accumulates gradients, ends early, or can skip updates, reset a
counter at the start of each round and increment it after each completed
optimizer update. Reuse a reliable source counter when available. For a
cumulative counter, subtract its value at the start of the round. Batch counts
and configured step budgets alone cannot establish completed updates in these
loops.

Send the positive count as `MetaKey.NUM_STEPS_CURRENT_ROUND`. A round with zero
completed updates fails before it sends a training result. If the source and
its counters cannot establish the count, follow the skill's ask-or-stop rule.

## SCAFFOLD Round Loop

When the user selects `scaffold-pt` for standalone PyTorch code, keep the
normal Client API loop and add the following control-variate exchange.

1. Import `PTScaffoldHelper` from `nvflare.app_opt.pt.scaffold`. Create
   `helper = PTScaffoldHelper()` and call `helper.init(model)` once after
   placing the model on the training device, before the round loop.
2. Load the received parameters and retain a copy of the received model for
   `terms_update`. Load the controls from
   `input_model.meta[AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL]` with
   `helper.load_global_controls(weights=...)`, converting NumPy values to
   tensors as needed. Get the round controls with
   `c_global, c_local = helper.get_params()`.
3. Use a single learning rate shared across optimizer parameter groups. After
   each completed optimizer step, call
   `helper.model_update(model, lr, c_global, c_local)` with the step's learning
   rate. After local training, call
   `helper.terms_update(model, mean_lr, c_global, c_local, model_global)` using
   the retained global model and the mean learning rate of the completed
   steps. Use the fixed rate when it is constant. The sum of the completed
   learning rates must be positive.
4. Send `helper.get_delta_controls()` under
   `AlgorithmConstants.SCAFFOLD_CTRL_DIFF` in `FLModel.meta`, alongside the
   completed local step count. Import `AlgorithmConstants` from
   `nvflare.app_common.app_constant`.

Evaluate the received model before local training as in the paired evaluation
template. When the source metric is validation accuracy, send that scalar as
`accuracy` for the recipe's default selector and retain the source metric name
in reporting.

## PyTorch Parameter Payload Type

Use the exact outbound payload contract and send snippet in
`../../nvflare-shared/references/pytorch-model-exchange.md`. Apply the separate
recipe-capability policy in
`../../nvflare-shared/references/pytorch-family-recipe-construction.md`; its
server disk-offload optimization does not change the client payload contract or
execution mode.

## Source Layout

Use the standard FLARE source layout:
`client.py`, `model.py`, `job.py`, and the optional `aggregators.py`, data-setup,
and requirements files. Avoid ad hoc entry-point names such as `fl_train.py`
unless the user explicitly requests that naming. Follow
`../../nvflare-shared/references/conversion-common.md` for source and runtime locations.
Load `../../nvflare-shared/references/runtime-output-guidance.md` for the triggers in
`conversion-common.md`. If an unrelated `job.py` already exists, leave it untouched
and use a separate generated directory. Verify that imports and data paths still
resolve from the new location.

During job construction, add generated or project-local modules referenced
by server-side `class_path` config to the server app with
`recipe.add_server_file(...)` or an equivalent server-targeted API before any
local `recipe.execute(SimEnv(...))` or export. Include their project-local
import dependencies. The
`train_script` import closure packages client apps and is not enough for
per-site jobs that create `app_server` separately, including local simulations.
Inspect the materialized local workspace or requested export afterward to
verify the files reached the server app. Installed NVFLARE,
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

Follow "Model Constructor Serialization" in
`../../nvflare-shared/references/conversion-common.md`:
same class and constructor args on server and client, explicit config whenever
reconstruction needs a constructor value, and derive-or-ask/fail-closed for it.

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
validation loaders, label mappings, or averaging denominators from scratch.
When the user asks for global-model evaluation or metric-based selection, or
the selected workflow requires evaluation, identify any missing evaluation
inputs. Ask for missing inputs in interactive mode. For an unattended run
missing required inputs, stop before generating or running the job and report
which evaluation inputs are missing.

Train-only conversion requires all three: the source has no evaluation, the
user requests neither evaluation nor best-model selection, and the selected
recipe supports metrics-free training with model selection disabled. Otherwise
collect the required evaluation inputs or report the unsupported recipe path;
do not invent evaluation or silently disable requested selection.
For train-only conversion, adapt the initialization, receive, train, and send path.
Send updated parameters with the completed optimizer-step count. Use the disabled
model-selection state when the recipe supports it.

Follow the "Best-Model Metric" contract in
`../../nvflare-shared/references/pytorch-family-recipe-construction.md`. It owns
metric-name matching and lower-is-better direction; this reference owns where
evaluation occurs in the plain-PyTorch round loop.

The self-contained runnable template ships at
`../assets/client_with_eval.py`; adapt it rather than duplicating its code here
or depending on repository `examples/`. It initializes setup once, receives and
loads the global model, evaluates that received model, handles evaluation-only
tasks, trains, and sends the canonical model payload, source-backed metric, and
the completed optimizer-step count for FedAvg weighting.

The round `FLModel.metrics` reports this pre-training evaluation of the received
global model. Keep post-training metrics separate.

For final global evaluation, keep the `while flare.is_running()` loop active
after the last training round. On `flare.is_evaluate()`, evaluate the received
model on the site's own loader, send only `flare.FLModel(metrics=...)` and
`continue` before training. This handles evaluation tasks scheduled by `job.py`.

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
- For metrics, send scalar summaries in the `metrics` field. Follow the
  converter's reporting step for final and round metrics and model artifact paths.

## Job Pattern Reference

Follow the recipe-selection step in `../SKILL.md` before writing `job.py`.
Load `recipe-selection.md` only for non-FedAvg or execution-mode details not
provided by `recipe show` and the shared construction reference. Do not assume NVFLARE
repository examples are available in the user's environment.
