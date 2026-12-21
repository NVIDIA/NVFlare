# PyTorch Recipe Selection

PyTorch identifies the training framework; it does not determine the federated
workflow. Choose the recipe from the user's FL intent and aggregation,
state-exchange, privacy, and site-role requirements.

## Recipe Discovery, Algorithms, And Selection

Recipe discovery, the algorithm guide (FedAvg, FedProx, FedOpt, SCAFFOLD,
Cyclic, Swarm, FedEval), catalog-based selection rules, the HE-not-supported
rule, and non-FedAvg recipe rules are shared across the PyTorch recipe family.
For ambiguous or non-FedAvg intent, follow
`../../nvflare-shared/references/pytorch-family-recipe-selection.md` before
constructing `job.py`. For explicit FedAvg, use the fast path below without
loading that algorithm-selection guide. This file covers only the plain-PyTorch
`job.py` construction details.

## Standard FedAvg Fast Path

Run `nvflare recipe show fedavg-pt --format json` and follow
`../../nvflare-shared/references/pytorch-family-recipe-construction.md`.
Use the [Client API conversion workflow](pytorch-client-api-conversion.md) to
adapt [the client template](../assets/client_with_eval.py) into `client.py`.
Reuse the source model and data loaders. Call the source training and any
evaluation functions inside the template's model-exchange loop.

This executable `job.py` excerpt packages the adapted `client.py` and project
modules. For a local simulation, `recipe.execute(SimEnv(...))` trains clients
and writes logs, models, and results to the simulation workspace. Run it only
for that validation target. Match `model_args` to the client's model constructor
and add optional keywords and decomposers only as supported by the recipe.

```python
# Executable local-simulation example: packages the adapted client and runs training.
# recipe.execute writes simulation logs/models/results; detection belongs to SKILL.md.
# job.py packages client.py, adapted from assets/client_with_eval.py.
# The client reuses the source training loop between flare.receive() and flare.send().
from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.recipe.sim_env import SimEnv

model_args = {"input_size": input_size, "num_classes": num_classes}
recipe_model = {"class_path": "model.ModelClass", "args": model_args}

recipe_kwargs = dict(
    name=job_name,
    min_clients=num_clients,
    num_rounds=num_rounds,
    model=recipe_model,
    train_script="client.py",  # Package the adapted Client API entry point.
    train_args=train_args,
)
# Add only capability-gated keywords confirmed by recipe show, including
# key_metric when the selected execution path delivers that metric to the server.
recipe = FedAvgRecipe(**recipe_kwargs)
# Apply per-site configuration, then capability-gated decomposers, if required.
recipe.add_server_file("model.py")  # Project-local server model, for local runs and exports.
# Add any other project-local imports needed by the server model as server files.

# Insert final global evaluation here if the clients should score the last aggregate.
env = SimEnv(num_clients=num_clients, workspace_root=workspace_root)
run = recipe.execute(env)
```

Continue with this `run` as shown in [Local Simulation Results](../../nvflare-shared/references/pytorch-family-recipe-construction.md#local-simulation-results).

For client-side evaluation of the final global model, insert these lines once
at the marked point in `job.py`, after recipe setup and before execution or export.

```python
from nvflare.recipe import add_final_global_evaluation

add_final_global_evaluation(recipe)
```

The helper sends the persisted model to all connected clients after the last
aggregation. Set `participating_clients` only for a requested subset. The
helper needs a server model persistor and rejects `enable_disk_aggregation=True`.
If cross-site evaluation is already configured, verify that it covers the
final model and requested sites instead of adding a second workflow.

Prefer `class_path` at recipe construction time; `path` is the normalized key
used in exported job config, and recipes accept it as an alias.

The maintained `hello-pt` example uses the in-process recipe defaults. The
conversion profile may intentionally differ by selecting tensor-native
transport and, independently, enabling the server-side disk-offload
optimization when the selected recipe exposes those capabilities. The shared
construction reference is the single source of truth for their prerequisites,
ordering, and decomposer-registration rules.

The server-side recipe model and the client-side training model must construct
the same architecture. If the model constructor needs dimensions, class counts,
dropout settings, embedding sizes, or other architecture arguments, pass the
same values on both sides. Prefer a small shared constant, JSON/config file, or
explicit `train_args` values over hard-coded divergent defaults.

Follow the shared construction reference for `key_metric` capability, exact
client-metric matching, and lower-is-better metric direction.

Use the public Job API imports below when writing a custom PyTorch job.

| Public import | Role in the converted job |
| --- | --- |
| `from nvflare.job_config.api import FedJob` | Define the job and configure its server and clients. |
| `from nvflare.job_config.script_runner import ScriptRunner` | Package and run the converted Client API training script on each client. |
| `from nvflare.recipe.sim_env import SimEnv` | Configure the local simulation used to validate the job. |

Do not inspect large NVFLARE modules to recover these imports unless validation
shows that the installed version differs.

Do not infer that `per_site_config` is required only because recipe metadata
mentions it. For standard FedAvg with the same `client.py`, `model.py`, and
training arguments on all clients, leave `per_site_config` unset and let the
recipe deploy the executor to all clients. Use `per_site_config` only when at
least one site needs a different `train_script`, `train_args`, command,
external-process setting, framework/exchange setting, or launch behavior.

For non-FedAvg workflows, use the matching recipe from the catalog (see the
shared reference above) and keep the PyTorch Client API exchange aligned with
that recipe's expected task names, metadata, and parameter format.

## Recipe Capabilities And Execution Mode

Follow
`../../nvflare-shared/references/pytorch-family-recipe-construction.md` for
every selected recipe. It owns the capability checks for tensor settings,
decomposer registration, best-model naming, and process-based execution mode;
do not copy the FedAvg constructor above to a non-FedAvg recipe.

## Export Behavior

For a requested job export, run the generated `job.py` with the Recipe CLI's
`--export` and `--export-dir` options as described in the
[validation workflow](../../nvflare-shared/references/validation-evidence.md).
Follow "SimEnv Execution" in
`../../nvflare-shared/references/conversion-common.md` for parser behavior.
