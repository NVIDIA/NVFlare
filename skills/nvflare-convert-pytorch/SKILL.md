---
name: nvflare-convert-pytorch
description: "Guide conversion of plain PyTorch training to NVFLARE with a Client API training and evaluation template and local simulation steps. Excludes Lightning, Hugging Face Trainer, other frameworks, deployment, and experiments."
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

## Purpose

Convert existing plain PyTorch training to NVFLARE. Supports horizontal FL,
Client API model exchange with `FLModel`, recipe aggregator hooks, validation, and export.

## Triggers

Select for a request to convert training to NVFLARE or to train collaboratively across sites with site-local data, when either the request names plain PyTorch or preliminary source inspection identifies one plain-PyTorch owner.
Requests like “Convert my plain PyTorch training loop to NVFLARE” and “Build an NVFLARE FedAvg job from `train.py`” qualify when plain PyTorch owns training.

## Examples

```text
Convert ./train.py to a two-site NVFLARE FedAvg job. Keep its evaluation metric and validate two rounds locally.
```

- “Debug my PyTorch training loop” stays in the user's existing PyTorch workflow.
- “Convert my PyTorch Lightning trainer to NVFLARE” routes to `nvflare-convert-lightning`.
- “How does FedAvg work in NVFLARE?” asks for an explanation.

## Limitations

Route Lightning conversion to `nvflare-convert-lightning`, Hugging Face Trainer conversion to `nvflare-convert-huggingface`, failed jobs to `nvflare-diagnose-job`, and statistics without training to `nvflare-fed-stats`.
The scope excludes standalone debugging, TensorFlow, XGBoost, scikit-learn, production deployment, Kubernetes, POC lifecycle, privacy/security policy design,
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

## Inputs

- The **required inputs** are an existing plain PyTorch entry point or project and a request for NVFLARE federated training.
- **Optional inputs** include site and round counts, local training budget, per-site data paths, and output location.
  Use explicit user settings for the job and inspect source and configuration to preserve model, training, and evaluation behavior.

## Execution Scope

> **Before running recipe commands.** Recipe discovery reads local metadata. Recipe construction and simulation can execute project code. Job generation, simulation, and export can write files. Confirm the exact commands, input paths, and output destinations are authorized before proceeding.

Show the planned commands, input paths, exact files to create or update, and output locations. Ask before going beyond the user's request and use the host's permission controls.
Use a separate runtime output directory by default and follow the shared authorization rules for dependency installs.
For a dry run, use authorized static reads and return proposed diffs and paths in the response without writing files or running installs or validation.

## Instructions

Use the NVFLARE CLI and Python environment supplied by the host. If the CLI
is missing or incompatible, apply the shared dependency-install ordering
rule before inspection or report the environment blocker.

1. Load `../nvflare-shared/references/conversion-common.md` and apply it for the
   whole conversion; this SKILL.md states only the framework-specific deltas.
   Load the specific section of `../nvflare-shared/references/conversion-workflow.md`
   when a required cross-reference needs it or for non-standard reruns,
   authorization, or missing semantics. Use the common reference for
   data-location and partitioning contracts. Load
   `../nvflare-shared/references/site-data-and-paths.md` for generated partitions,
   relative paths, or per-site data locations.
2. Before inspection, tell the user that the command reads Python source and
   emits paths, ownership evidence, and findings as JSON to stdout, which the
   agent host may capture in tool logs. Inspect before editing with
   `nvflare agent inspect source <path> --format json --redact on` plus direct
   reading. Use the smallest authorized file or directory scope that establishes
   ownership. The inspector skips symlinks and recognized private key files and
   bounds reads with `--max-files` and `--max-file-bytes`. Keep any saved JSON
   local and summarize only redacted source facts in reports. Fact extraction
   is static. Do not import or execute user training modules to discover fields.
   Honor an objection to the inspection scope or output capture. Use a narrower
   authorized scope if it can establish ownership, or report the blocker.
   Extract the training entrypoint,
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
   directly and construct it. Keep one shared client config when the same
   script, arguments, and launch settings apply to every site. Use per-site
   config only for differences evidenced by the request or source, such as
   distinct data paths or launch arguments. Load
   `../nvflare-shared/references/pytorch-family-recipe-selection.md` (discovery,
   algorithm guide, catalog-based selection, HE-not-supported rule) only for
   ambiguous or non-FedAvg algorithms, reserving `nvflare recipe list` for those
   cases. Use the module, class, and parameters returned by `recipe show` for
   standard `job.py` construction; for `fedavg-pt`, import `FedAvgRecipe` from
   `nvflare.app_opt.pt.recipes.fedavg`, never from `nvflare.recipe`. After every
   `recipe show`, load
   `../nvflare-shared/references/pytorch-family-recipe-construction.md` and
   derive the recipe's construction capabilities. Load
   `references/recipe-selection.md` only when non-FedAvg or execution-mode
   details are needed.
5. Convert training and evaluation as a pair using
   `references/pytorch-client-api-conversion.md`: initialize FLARE, receive an
   `FLModel`, load `params`, evaluate the received global model, train, and
   send an `FLModel` with updated `params`, `metrics`, and the actual completed
   local optimizer-step count in `NUM_STEPS_CURRENT_ROUND`. Adapt the user's
   evaluation code into the packaged evaluation template. Evaluation is
   required when the user requests it or best-model selection, or when the
   selected recipe requires an evaluation metric. If that needs missing data
   or metric semantics, ask for them when interactive or report the blocker.
   For a train-only request with no evaluation requirement, preserve training
   only and disable model selection. Apply the step-1 data-location
   rules to the generated client's data argument.
6. Add or update `job.py` under the shared constructor-serialization rule:
   use explicit `class_path` (or documented `path` alias) plus complete `args`
   whenever reconstruction needs values. Add requested `aggregator=` wiring,
   metric, tensor-transport, server offload, and execution settings derived
   from the shared PyTorch-family construction profile.
7. Validate in a ladder per `../nvflare-shared/references/validation-evidence.md`:
   compile checks, recipe construction, one final full-run path chosen by the
   artifact being validated, with export and package inspection only for the selected exported-artifact path.
   Use that path when the user asks for a packaged job folder. For a local target, inspect the materialized
   configs and packaging evidence after that run. Stop at the first failed
   rung. Load `references/job-validation.md` at this phase. Follow
   Troubleshooting for recovery and blocker reporting. Use the environment and
   permission mechanisms supplied by the agent host; do not inspect or enforce
   its security boundary.
8. Report the recipe, changed files, validation status, metrics, and exact
   artifact paths. Use
   `../nvflare-shared/references/metrics-and-artifact-reporting.md` to report
   simulation metrics and to handle absent or inconsistent metric evidence.

## Troubleshooting

- If model weights fail to load, check that the server and client construct the same model with matching arguments.
- If best-model selection reports a missing metric, check that the configured `key_metric` appears in `FLModel.metrics`.
- For other failures, report the failed command, error, and last completed
  check. Fix an identified generated-code or configuration error and repeat
  the failed check plus any earlier checks it affects. If a required input,
  capability, or permission is unavailable, retain the draft and report the
  blocker instead of advancing the ladder.

## Requirements

- Must audit model constructor arguments before writing `job.py` by reading the
  model module's `__init__` and the selected recipe's `model` parameter from
  `nvflare recipe show <recipe-name> --format json`, not by reading NVFLARE
  library source. Emit the selected recipe's documented `class_path` or `path`
  key plus complete `args` for every required or overridden constructor value;
  a direct `torch.nn.Module` is allowed only when
  unchanged zero-argument defaults reconstruct it. Values must be statically
  clear from literal source, configuration, or supplied metadata. Ask one targeted question if the user
  can respond during the run. Report a blocker if unattended or a required value remains unclear.
- Must follow `../nvflare-shared/references/pytorch-model-exchange.md` and
  `references/pytorch-client-api-conversion.md` for the canonical plain-PyTorch
  payload and round-loop pattern.
- Must apply
  `../nvflare-shared/references/pytorch-family-recipe-construction.md` after
  `recipe show`; it is the canonical policy for optional recipe parameters,
  model selection, tensor transport, server disk offload, and execution mode.
  Never patch a framework-neutral runtime module or register FOBS handlers in
  `client.py`.
- Must convert source evaluation alongside training and return metrics through
  `FLModel.metrics`; must not synthesize metric semantics without source
  evidence.
- Must count completed local optimizer steps in each generated training round
  and send that positive value as `MetaKey.NUM_STEPS_CURRENT_ROUND`. This is the
  FedAvg aggregation weight; do not omit it, reuse a cumulative count, or
  invent a value when the source loop cannot establish it.
- Must load checkpoints with `torch.load(..., weights_only=True)`; a
  checkpoint that needs full unpickling is ask/fail, per
  `references/pytorch-client-api-conversion.md`.
- Must not make non-PyTorch-family skills load
  `../nvflare-shared/references/pytorch-model-exchange.md`; that reference is
  for plain PyTorch, PyTorch Lightning, and Hugging Face Trainer model/state-dict
  exchange only.
- Site partitioning, custom aggregation, the Source Of Truth Boundary, and user
  input/authorization follow `../nvflare-shared/references/conversion-common.md`.

Load each reference at the decision it supports. Determine source, dependency,
and site-layout triggers before generating files. Load the validation notes
before running checks and the reporting reference when interpreting their output.
Do not depend on NVFLARE repository examples.
