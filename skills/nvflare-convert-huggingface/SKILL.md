---
name: nvflare-convert-huggingface
description: "Select when converting Hugging Face Trainer or TRL SFTTrainer to NVFLARE. Includes templates, local simulation, snapshot checks, and approved Hub downloads. Excludes manual PyTorch, Lightning, inference, deployment, failed-job diagnosis, and experiments."
license: Apache-2.0
metadata:
  version: "0.1.0"
  author: "NVIDIA FLARE Team <federatedlearning@nvidia.com>"
  min-flare-version: "2.9.0"
  blast-radius: runs_simulator
  category: Conversion
  tags: "nvflare, federated-learning, huggingface, transformers, trl, peft, conversion"
  languages: "python"
  frameworks: "huggingface, transformers, trl, pytorch, nvflare"
  domain: ml
---

# NVFLARE Convert Hugging Face

## Purpose

Use for requests such as "Convert my Transformers Trainer to NVFLARE" or
"Federate my TRL SFTTrainer training across three sites." Cover `Seq2SeqTrainer`
and other Trainer subclasses, full-model and PEFT/LoRA fine-tuning,
datasets/tokenizers, callbacks and metrics, checkpoint continuity, and replicated `torch.distributed` training.

## Inputs

- Provide a Trainer or SFTTrainer source project or entrypoint and a request for NVFLARE conversion.
- Optional settings include site and round counts, training budget, data paths or partitioning, metrics, and output location.
- Use the current user request first, then user-selected state, then inspected source and documented defaults.

## Limitations

Do not use for an `AutoModel` driven by a manual PyTorch loop without a
Hugging Face Trainer (route to `nvflare-convert-pytorch`), PyTorch Lightning
(route to `nvflare-convert-lightning`, including Lightning modules that contain
Transformers models), inference-only pipelines, model serving, failed jobs
(route to `nvflare-diagnose-job`), or federated statistics without training
(route to `nvflare-fed-stats`). Route a project with active Lightning and
Hugging Face Trainer entrypoints to `nvflare-orient` to select one training-loop
owner or separate jobs. Route unresolved Trainer ownership, such as a Trainer
factory without a bound owner call, to `nvflare-orient`; do not patch either Trainer.
Out of scope: DeepSpeed, FSDP, production/POC deployment, controller rewrites,
experiment search, and privacy-protection requests such as HE, encrypted
aggregation, differential privacy, or privacy filters; never substitute an
unprotected recipe or present a disclaimer as implementation.
If a request combines federated statistics and model-training conversion, treat it as two independent jobs and
workflows: do not merge or automatically chain them, do not route the combination to `nvflare-orient`, and ask which
workflow to run first before generating or running either job. Recommend `nvflare-fed-stats` first only when the
user's purpose is to understand data distribution; handle conversion later as a separate request.

## Available Scripts

| Script | Purpose | Arguments |
| --- | --- | --- |
| `scripts/resolve_model_snapshot.py` | Standalone snapshot preflight for the converted job. Check local paths or cache, fetch approved public Hub artifacts by commit SHA, and emit JSON evidence. | Identifier; required `--source`; optional source-root, download, revision, cache, and repository-type flags. |

**Tool scope.** Use host-authorized file and local execution tools for the requested source, data, and output paths.
Run the resolver offline during the preflight in `references/huggingface-validation.md`, using the host's `run_script()` when available or Python in the selected environment.
For `--allow-download`, require explicit approval for the exact Hub operation and host-enforced network access scoped to that resolver invocation.

## Examples

- Check a local model path with `run_script("scripts/resolve_model_snapshot.py", ["--source", "local", "--source-root", "<absolute-source-root>", "<configured-path>"])`.
- Check the offline Hub cache with `run_script("scripts/resolve_model_snapshot.py", ["--source", "hub", "<org/model>"])`.

## Instructions

1. Load `../nvflare-shared/references/conversion-common.md` and apply it for the
   whole conversion; this SKILL.md states only the framework-specific deltas.
   Load `../nvflare-shared/references/conversion-workflow.md` only for a non-standard
   rerun, authorization, or missing-semantics case; it no longer holds the
   data-location or partitioning contracts in the common reference above. Load `../nvflare-shared/references/site-data-and-paths.md` for generated
   partitions, relative paths, or per-site data locations.
2. Inspect before editing with `nvflare agent inspect source <path> --format json`
   plus direct source reading using `references/huggingface-detection.md`.
   Before editing a new conversion, require `routing.recommended_skill` to be `nvflare-convert-huggingface`,
   `routing.reason` to be `clear_owner`, and a Trainer-bound `train()` call in the selected entrypoint.
   Extract the facts listed in the detection reference through static source reading.
3. Apply the dependency-install ordering rule in `../nvflare-shared/references/conversion-common.md` before any Python command imports user, framework, NVFLARE, or declared dependencies. Keep dependency inventory single-purpose: check NVFLARE separately, inventory non-product packages separately, and do not append Hugging Face cache or filesystem discovery.
   Defer model and dataset availability checks to the maintained resolver during validation. If an optional path must be inspected, run it separately and report a missing directory with exit code zero.
4. Select the recipe from FL intent. For explicit FedAvg, run `nvflare recipe
   show fedavg-pt --format json`, then immediately load
   `../nvflare-shared/references/pytorch-family-recipe-construction.md` and use
   the returned module, class, and parameters with the required construction
   and execution shape in `assets/job.py`. Import `FedAvgRecipe` from
   `nvflare.app_opt.pt.recipes.fedavg`, never from `nvflare.recipe`. Treat
   `class_path` as the public recipe key and `path` as its normalized exported
   representation; do not inspect Recipe source or signatures to reconcile
   them. Do not guess adjacent symbols or add per-site recipe config unless
   sites genuinely differ. Load
   `../nvflare-shared/references/pytorch-family-recipe-selection.md` only for
   ambiguous, evaluation-only, or non-FedAvg requests.
5. Convert with `references/huggingface-conversion.md` and adapt
   `assets/client_with_eval.py` rather than drafting a new round loop. Preserve
   model, tokenizer/processor, datasets, collator, Trainer arguments,
   callbacks, and metrics. Apply the step-1 data-location rules to the client's
   data argument. Import the Client API as `import nvflare.client.hf as flare`,
   so `flare.init()`,
   `flare.patch()`, and `flare.is_running()` resolve to `nvflare.client.hf`. Keep
   `flare.patch(trainer)` simple with inferred `params_scope="auto"` and encode
   one per-round budget in
   Trainer arguments: requested steps use `max_steps`, requested epochs use
   `num_train_epochs`, and a silent prompt uses the reported default
   `max_steps=10` unless source-budget preservation was requested. Do not
   duplicate the budget in patch `local_steps`/`local_epochs`. When the client
   uses `HfArgumentParser`, construct it with `allow_abbrev=False`.
6. Adapt `assets/server_model.py` and `assets/job.py` for model setup, packaging, export, and `SimEnv` wiring.
   In local validation, `job.py` calls `recipe.execute()` and writes artifacts to a retained workspace (a private temp directory by default).
   Keep generated and packaged modules together in a writable source directory. Follow
   `../nvflare-shared/references/runtime-output-guidance.md` for destination conflicts. Keep `..` out of
   `train_script`, `add_server_file()`, and `add_client_file()`. Use resolved absolute paths for modules kept elsewhere.
   Keep the server and Trainer model factory and exchange keyspace identical. Use the
   recipe's documented `class_path` or `path` key plus complete `args` for
   required or overridden values; a direct zero-argument instance must not use
   `from_pretrained()`, downloads, or checkpoint loading during job construction. Apply only options confirmed by
   the construction reference. Preserve the job asset's recipe-before-parser
   ordering, `ArgumentParser(allow_abbrev=False)`, and strict `parse_args()`; do
   not use `parse_known_args()`.
7. Only after generated files exist, load `../nvflare-shared/references/validation-evidence.md`
   and `references/huggingface-validation.md`. Follow the shared compile,
   construction, simulation, and terminal-evidence ladder. Complete the required
   Hugging Face preflight before simulation and stop at the first failed or blocked
   rung. Inspect export/package evidence only for an exported final target.
   Exercise the maintained assets directly without inspecting NVFLARE implementation
   source, improvising Recipe API probes, or writing one-off AST programs. Use
   `references/huggingface-state-and-distributed.md`
   only when inspection found PEFT, DDP, checkpoint/restore overrides,
   auxiliary trainable models, or another non-default patch setting.
8. Report the recipe and validation results using the output format below.

## Requirements

- Must use `flare.patch(trainer)` as the sole model-exchange owner. `receive()`
  inside a patched loop may inspect task metadata only; it must not load a
  second copy of the global model.
- Keep the generated client rankless and follow the Client API initialization and rank contract in
  `../nvflare-shared/references/conversion-common.md`. The Client API resolves and validates the rank.
- Preserve source evaluation. For per-round global-model evaluation, call `trainer.evaluate()` before `trainer.train()`
  on every rank. Use source-backed `compute_metrics`, label mappings, averaging denominators, and metric direction.
- Must follow the Best-Model Metric policy in
  `../nvflare-shared/references/pytorch-family-recipe-construction.md`; the
  Hugging Face delta is only how the delivered key is named and produced. Must
  preserve source metric names when practical: if the generated
  `trainer.evaluate()` emits `accuracy`, set `key_metric="accuracy"`; if Trainer
  emits a prefixed key such as `eval_accuracy`, set the server to that exact key
  and report the source-to-server mapping. When best-model selection is
  requested, every lower-is-better metric, including Trainer-generated
  `eval_loss`, is delivered as an explicitly negated companion and selected by
  that key — never as raw loss. When selection is not requested, use
  `key_metric=""`; do not omit it and accidentally activate the recipe default.
- Preserve PEFT configuration and verify adapter key compatibility between the server model and patched Trainer.
  Do not infer LoRA target modules, silently switch adapter/full-model scope, or use non-strict loading to fix mismatches.
- Verify that `trainer.model` owns all federated trainable state when the Trainer uses reference, reward, value-head,
  or other auxiliary models. Ask or fail closed when `params_scope="auto"` would omit required trainable state.
- Preserve shared model constructor values per the State-Dict Compatibility rules in
  `../nvflare-shared/references/pytorch-model-exchange.md`. Ask one semantic question or fail closed if values are missing.
- Must patch only one Trainer per Python process. Preserve a single Trainer
  lifecycle across rounds when `restore_state=True`.
- Must use a positive `TrainingArguments.max_steps` budget for a length-less
  iterable training dataset and let `flare.patch(trainer)` infer it.
- Must reject or report DeepSpeed, FSDP, `save_only_model=True` with
  `restore_state=True`, `load_best_model_at_end=True`, prebuilt
  optimizer/scheduler instances with `restore_state=False`, and checkpoint paths
  not visible to every distributed rank. Do not rewrite these settings silently.
  `launch_once` is a framework-neutral recipe parameter owned by
  `../nvflare-shared/references/pytorch-family-recipe-construction.md`; the
  Hugging Face delta is only that the product rejects explicit
  `launch_once=False` together with `restore_state=True`.
- Must initialize `torch.distributed` before patching when rank environment
  variables declare multiple ranks. All ranks must call patched Trainer methods
  in identical order.
- Must use the maintained HF validation resolver with an explicit local/Hub
  source. For authorized downloads it obtains or validates a full commit-SHA
  revision before downloading. Must not copy it into
  generated job code, set `trust_remote_code=True`, download model/data
  artifacts unless requested, or recover from a cache-only miss by going
  online. Cache misses, remote identifiers, and validation requests do not
  authorize online retries; see `../nvflare-shared/references/conversion-common.md`.
- Site partitioning, custom aggregation, the Source Of Truth Boundary, and user
  input/authorization follow `../nvflare-shared/references/conversion-common.md`.

## Output Format

- **Conversion.** Report the recipe, source facts, parameter scope, data partition, and changed files.
- **Validation.** Report the preflight results, missing evidence, simulation status, and exact artifact paths.
- **Metrics.** If produced, use `../nvflare-shared/references/metrics-and-artifact-reporting.md` and report each observed primary scalar with its metric name, numeric value, and artifact or bounded-log source.
- Preserve resolver JSON as preflight evidence, including `status`, `resolved_path`, and the Hub `revision` when present.

## Troubleshooting

- **Cache miss.** Report the missing artifact and apply the offline or approved retry workflow in `references/huggingface-validation.md`.
- **State-dict mismatch.** Compare the source and server model constructors, argument values, and adapter configuration.
- **Client parser rejects an argument.** Check generated `train_args` against the runtime client's accepted fields and launcher format.

Always read this converter SKILL.md together with `../nvflare-shared/references/conversion-common.md`. Complete each workflow phase before loading the next phase's reference.
Do not preload validation, state/DDP, broad workflow, dependency, or reporting references. The standard FedAvg path loads, in order:
`../nvflare-shared/references/conversion-common.md`, `references/huggingface-detection.md`, and `../nvflare-shared/references/site-data-and-paths.md` only for its stated triggers;
`../nvflare-shared/references/pytorch-family-recipe-construction.md`, `references/huggingface-conversion.md`, and `../nvflare-shared/references/pytorch-model-exchange.md`;
then `../nvflare-shared/references/validation-evidence.md` and `references/huggingface-validation.md`; load `references/huggingface-state-and-distributed.md` and other shared references only under the triggers above. Do not depend on repository examples.
