---
name: nvflare-convert-pytorch
description: "Convert plain PyTorch training to NVFLARE when the user or nvflare-orient identifies a manual PyTorch loop. Guides Client API adaptation and supplies a client template and FedAvg job-construction example. The example packages project modules and executes local training through recipe.execute(SimEnv(...)); validation runs user-derived Python code and writes simulation logs, models, and result artifacts. Supports requested job export. Templates and snippets implement individual conversion or validation steps, not framework detection. Excludes Lightning, Hugging Face Trainer, general failed-job diagnosis, and deployment provisioning."
license: Apache-2.0
metadata:
  version: "0.1.0"
  author: "NVIDIA FLARE Team <federatedlearning@nvidia.com>"
  min-flare-version: "2.9.0"
  blast-radius: runs_simulator
  category: Conversion
  tags: "nvflare, federated-learning, pytorch, conversion"
  languages: "python"
  frameworks: "pytorch, nvflare"
  domain: ml
---

# NVFLARE Convert PyTorch

## Use When

Use when converting an existing plain PyTorch training script, `torch.nn.Module`,
manual training loop, `state_dict` workflow, data loader, checkpoint, or metric loop
into an NVFLARE federated training job. For horizontal FL, the workflow guides
source inspection, adaptation of `assets/client_with_eval.py` for model exchange
with `FLModel`, and configuration of requested recipe `aggregator=` hooks.
Validate by local simulation or job export as requested.

## Do Not Use When

Do not use for PyTorch Lightning (route to `nvflare-convert-lightning`), Hugging Face Trainer (route to `nvflare-convert-huggingface`), TensorFlow, XGBoost,
scikit-learn, failed jobs (route to
`nvflare-diagnose-job`), federated statistics without training (route to
`nvflare-fed-stats`), or generic PyTorch debugging without FLARE intent. Out of
scope: production deployment, Kubernetes, POC lifecycle, privacy/security policy design,
controller/workflow rewrites outside recipe or Job APIs, experiment search, and
data distribution experiments beyond minimal validation setup. Privacy-protection
requests — HE/encrypted aggregation, differential privacy, and privacy filters — need provisioning/deployment
policy; route onward rather than substituting an unprotected recipe or adding only a disclaimer.
If a request combines federated statistics and model-training conversion,
treat it as two independent jobs and workflows: do not merge or automatically
chain them, do not route the combination to `nvflare-orient`, and ask which
workflow to run first before generating or running either job. Recommend
`nvflare-fed-stats` first only when the user's purpose is to understand data
distribution; handle conversion later as a separate request.

## Workflow

Read only what the current step needs. Return one full file per tool response.
Parallel commands share the output limit. Batch only short excerpts.
If truncated, fetch the gap with one line of overlap at each end.

1. Load `../nvflare-shared/references/conversion-common.md` and apply it throughout.
   Load `../nvflare-shared/references/conversion-workflow.md` only for a non-standard
   rerun, authorization, or missing-semantics case, since it no longer holds the
   data-location or partitioning contracts. Use `conversion-common.md` for those
   rules and `../nvflare-shared/references/site-data-and-paths.md` for generated
   partitions, relative paths, or per-site data locations.
2. Inspect before editing. Reuse Orient's inspection for the same unchanged
   target if complete. Otherwise run `nvflare agent inspect source <path> --format json`.
   Read the relevant source sections directly. Do not import or execute
   user training modules to discover fields. Extract: training entrypoint,
   model class path and constructor args, checkpoint behavior, train/eval
   functions, data loading, metric names and denominators, local epochs/steps,
   requested client and round counts, source data split or partition evidence,
   tracking evidence, DDP evidence, and any custom aggregation intent.
3. Apply the dependency-install ordering rule in `../nvflare-shared/references/conversion-common.md` before
   any Python command imports user, PyTorch, NVFLARE, or declared dependency
   modules.
4. Select the recipe from the requested FL workflow, not from PyTorch alone. For
   the standard case — the user explicitly requests FedAvg and inspection
   identifies PyTorch — run `nvflare recipe show fedavg-pt --format json`
   directly and construct it; do not add per-site recipe config unless sites
   actually differ. Load
   `../nvflare-shared/references/pytorch-family-recipe-selection.md` (discovery,
   algorithm guide, catalog-based selection, HE-not-supported rule) only for
   ambiguous or non-FedAvg algorithms, reserving `nvflare recipe list` for those
   cases. Use the module, class, and parameters returned by `recipe show` for
   standard `job.py` construction; for `fedavg-pt`, import `FedAvgRecipe` from
   `nvflare.app_opt.pt.recipes.fedavg`, never from `nvflare.recipe`. After every
   `recipe show`, load
   `../nvflare-shared/references/pytorch-family-recipe-construction.md` and
   derive the recipe's construction capabilities.
5. Follow `references/pytorch-client-api-conversion.md`, then
   `../nvflare-shared/references/pytorch-model-exchange.md`. Convert training
   and any source evaluation. Initialize FLARE, receive an
   `FLModel`, load `params`, run any required evaluation before training, and
   send updated `params`, available `metrics`, and the actual completed local
   optimizer-step count in `NUM_STEPS_CURRENT_ROUND`. Adapt the user's
   evaluation code into the packaged template. If the source has no evaluation
   and neither the user nor the selected recipe requires evaluation or best-model
   selection, preserve the train-only loop only when the recipe supports
   metrics-free training with model selection disabled. If required
   evaluation inputs are missing, ask for them in interactive mode. For an
   unattended run missing those inputs, stop before generating or running the
   job and report which inputs are missing. Apply the step-1 data-location
   rules to the generated client's data argument.
6. Add or update `job.py` using the recipe selected in step 4.

   - **For `fedavg-pt` only**, follow the [FedAvg example](references/recipe-selection.md#standard-fedavg-fast-path).
     `FedAvgRecipe` requires `min_clients` even when drafting without shell access.
     Set it to the minimum participants per round. For both sites in every
     round of a two-site simulation, pass `min_clients=2` to `FedAvgRecipe`
     and set `SimEnv(num_clients=2)` separately.
   - **For other algorithms**, follow `references/recipe-selection.md` and
     use the selected recipe's class and parameters from `recipe show`.
     Do not copy the FedAvg constructor or its example values.

   **Final global evaluation.** Apply these checks only when the request or
   source calls for client scores on the saved final model. Keep validation
   data on each client.

   - If cross-site evaluation is already configured, verify that it covers
     the final model and requested sites. Never add a second workflow.
   - Skip the helper for SCAFFOLD, Cyclic or `enable_disk_aggregation=True`.
     If the requested evaluation is unsupported or unverified, report the
     limitation and stop before simulation or export. Preserve the requested
     algorithm and never substitute last-round or best-model scores.
   - Standard PyTorch FedAvg, FedProx and FedOpt support the helper with a
     server model locator or persistor. For other recipes, require documented
     support. When compatible and no evaluation workflow exists, call it
     once after recipe setup and before `recipe.execute(env)`.

   ```python
   from nvflare.recipe import add_final_global_evaluation

   add_final_global_evaluation(recipe)
   ```

   Reuse "Local Simulation Results" in the shared construction guide for
   status and artifact paths. Limit these lookups to
   this skill and `nvflare-shared`. For model construction,
   use explicit `class_path` (or documented `path` alias) plus complete `args`
   whenever reconstruction needs values. Add requested `aggregator=` wiring,
   metric, tensor-transport, server offload, and execution settings derived
   from the shared PyTorch-family construction profile.
   Before simulation or export, package project-local server model modules and
   their local import dependencies with `recipe.add_server_file(...)` or the
   recipe's equivalent server-targeted API; client packaging alone is insufficient.
7. Once the client and job exist, read the [Shared validation steps](../nvflare-shared/references/validation-evidence.md)
   followed by the [PyTorch checks](references/job-validation.md).
   Compile, check recipe construction and run one final validation path,
   with export and package inspection only for
   the selected exported-artifact path. For a local target, inspect the materialized
   configs and packaging evidence after that run. Stop at the first failed
   check and record the product error. Follow the PyTorch guide's scoped
   recovery rule before rerunning that check and dependent checks on the
   same final target. Use the environment and permission mechanisms supplied
   by the agent host. Do not inspect or enforce its security boundary.
8. Report the recipe, changed files, validation status, metrics, and exact
   artifact paths. Load
   `../nvflare-shared/references/metrics-and-artifact-reporting.md` only when
   expected metric artifacts are missing or inconsistent.

## Requirements

- Must audit model constructor arguments before writing `job.py` by statically
  reading the model class's `__init__` source and the selected recipe's `model` parameter from
  `nvflare recipe show <recipe-name> --format json`, not by reading NVFLARE
  library source. Emit the selected recipe's documented `class_path` or `path`
  key plus complete `args` for every required or overridden constructor value;
  a direct `torch.nn.Module` is allowed only when
  unchanged zero-argument defaults reconstruct it. Values must be statically
  clear from literal source, configuration, or supplied metadata. Otherwise ask
  one semantic question when an answer channel exists or fail closed.
  Do not import the source module or instantiate the model to discover values;
  construction checks run later, after the dependency workflow, during validation.
- Must apply
  `../nvflare-shared/references/pytorch-family-recipe-construction.md` after
  `recipe show`; it is the canonical policy for optional recipe parameters,
  model selection, tensor transport, server disk offload, and execution mode.
  Never patch a framework-neutral runtime module or register FOBS handlers in
  `client.py`.
- Must convert source evaluation alongside training and return metrics through
  `FLModel.metrics`; must not synthesize metric semantics without source
  evidence.
- Must send the positive count of completed local optimizer steps for each
  training round as `MetaKey.NUM_STEPS_CURRENT_ROUND` for FedAvg weighting.
  Use `epochs * len(train_loader)` only when the loader length is exact, every
  local epoch completes, and each batch produces exactly one optimizer update.
  Otherwise, reset a counter each round and increment it after each completed
  update, or use the round's increase in a reliable cumulative step counter.
  Exclude skipped updates and gradient accumulation microsteps. Never substitute
  sample counts. If the loop exposes no way to count updates, pause before
  generating the client. Ask for the training helper or a reliable counter
  when interactive. In unattended mode, report the missing evidence and stop.
- Must load checkpoints with `torch.load(..., weights_only=True)`; a
  checkpoint that needs full unpickling is ask/fail, per
  `references/pytorch-client-api-conversion.md`.
- Must not make non-PyTorch-family skills load
  `../nvflare-shared/references/pytorch-model-exchange.md`; that reference is
  for plain PyTorch, PyTorch Lightning, and Hugging Face Trainer model/state-dict
  exchange only.
- Site partitioning, custom aggregation, the Source Of Truth Boundary, and user
  input/authorization follow `../nvflare-shared/references/conversion-common.md`.

Load `../nvflare-shared/references/dependency-install.md` only when an install
is needed and `../nvflare-shared/references/runtime-output-guidance.md` for
the triggers in `conversion-common.md`, including filename collisions requiring
a separate directory. Do not depend on NVFLARE repository examples.
