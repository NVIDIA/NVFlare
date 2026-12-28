# Hugging Face Trainer Detection

Use static evidence to decide whether this converter owns the request.

## Host CLI and Blocked Validation

Use `nvflare` from the host-selected environment. If its launcher is absent from
`PATH`, run `python -m nvflare.cli --version` with that environment's interpreter
from a trusted directory outside the project. If it succeeds, use the same
`python -m nvflare.cli` prefix and trusted directory for every NVFLARE command,
including inspection and recipe discovery. Pass absolute input paths and use
the same environment for validation.
Include NVFLARE in the dependency review only when the interpreter reports that
the package itself is missing. Report an installed CLI's launch or capability
error and continue with direct static source reading if inspection is blocked.

If required dependencies are missing and installation is blocked, generate the
source changes that can be determined from static evidence as an unvalidated
draft. Use the public recipe catalog if available and leave wiring that needs
unconfirmed recipe capabilities pending. Report the dependency blocker and
which import checks, construction, export, or simulation could not run.

## Positive Evidence

Strong evidence includes:

- construction or subclassing of `transformers.Trainer`,
  `transformers.Seq2SeqTrainer`, TRL `SFTTrainer`, or another documented
  `Trainer` subclass;
- `TrainingArguments`, `Seq2SeqTrainingArguments`, or `SFTConfig` passed to that
  Trainer;
- a statically bound Trainer-owned `train()` call;
- Trainer-owned `evaluate()` and `predict()` calls as supporting lifecycle
  evidence, not proof that the entry point trains;
- Trainer callbacks, `compute_metrics`, datasets, processors/tokenizers, data
  collators, or a PEFT config connected to that Trainer;
- an existing `nvflare.client.hf.patch(trainer)` call.

Imports alone are supporting evidence. Do not classify an inference pipeline,
tokenizer utility, dataset preparation script, or isolated `AutoModel` import
as Trainer-style training without examining its entrypoint.

## Routing Boundaries

- Route `AutoModel` plus a manual optimizer/backward loop to
  `nvflare-convert-pytorch`.
- Route `LightningModule` or Lightning `Trainer` ownership to
  `nvflare-convert-lightning`, even when the module contains a Transformers
  model.
- Route an inspected project that actively contains both Lightning and Hugging
  Face Trainer entrypoints to `nvflare-orient`; that skill owns the decision to
  select one training-loop owner or separate the jobs. Do not patch either
  Trainer in this skill.
- Keep pure preprocessing, model download, inference, evaluation reporting,
  serving, and deployment outside this conversion skill.
- Treat Accelerate-only custom loops as manual PyTorch unless a supported
  Hugging Face `Trainer` still owns training.
- Route a Trainer/configuration factory that static inspection cannot resolve
  to `nvflare-orient` rather than guessing Trainer ownership.
- When reading source, use Python's lexical scoping rules to trace a module-level
  or closure-captured Trainer from its construction to the active `train()` call.
  If `nvflare agent inspect source` recommends `nvflare-orient`, hand off before editing.
- For an attribute-held Trainer, trace construction and `train()` in the same
  lexical scope. Treat cross-method, cross-file, and dynamically assigned
  ownership as unresolved.

## Facts To Extract

Record exact locations in source, configuration files, or launcher arguments
for the facts below. Preserve a callable reference, such as a collator factory
or `compute_metrics`, when the conversion can reuse it without evaluating it.

- training entrypoint, Trainer class, and construction;
- model class/checkpoint and constructor keyword arguments;
- tokenizer, processor, data collator, formatting function, and dataset fields;
- `TrainingArguments`/`SFTConfig`, especially epochs, steps, output directory,
  saving, evaluation, precision, DeepSpeed, FSDP, and reporting;
- `compute_metrics` output keys and whether higher or lower is better;
- PEFT model/config, active and trainable adapter names, any adapter switches,
  adapter type, target modules, rank, alpha, dropout, bias, task type, and modules-to-save;
- distributed initialization and launcher command;
- source data paths, site partitioning, and validation split;
- callbacks, trackers, checkpoint resume, and prebuilt optimizer/scheduler;
- aggregation intent, site and round counts, and per-round training budget from
  the request or configuration.

A literal constructor argument or LoRA setting in source can be resolved
directly. If the launcher can override a setting such as DeepSpeed, FSDP, or
precision, check the available launcher arguments and configuration before
treating a source default as effective. Mark required values that remain
unresolved and follow the user-input rule in workflow Step 2. Never import or
execute the training module to discover them.
