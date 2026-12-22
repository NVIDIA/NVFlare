# Orientation Routing Reference

Use the existing inspection result to resolve ambiguous NVFLARE requests.
For conversion, pass the result to the selected converter so it can reuse
the evidence without repeating the scan.

## Evidence Sources

- `nvflare agent inspect source <path> --format json` for ownership,
  integration, scan findings, and source routing.
- `nvflare agent inspect data <path> --format json` for dataset and data
  routing.
- User-provided target files, job folders, logs, or stated deployment context.

## Routing Rules

Use `ownership.evidence` from source inspection to identify Trainer owners. A
`direct_owner` entry means the inspector resolved a call to the Trainer that
owns it: `train()` for Hugging Face or `fit()`, `validate()`, or `test()` for
Lightning. Use the inspector's unresolved-owner result when it cannot bind
the call to a Trainer.

- Existing PyTorch training loop needing FLARE conversion:
  `nvflare-convert-pytorch`.
- Hugging Face `Trainer`, `Seq2SeqTrainer`, or TRL `SFTTrainer` owning
  training: `nvflare-convert-huggingface`.
- Lightning `Trainer` owning training: `nvflare-convert-lightning`.
- Both Hugging Face and Lightning have `direct_owner` evidence in the inspected project:
  ask the user to select one training-loop owner or split them into separate
  entrypoints/jobs. Name `nvflare-convert-huggingface` and
  `nvflare-convert-lightning` as conditional handoffs; choose neither until
  the owner is selected.
- Hugging Face Trainer/configuration evidence whose `train()` ownership cannot
  be resolved statically: ask the user to name the training entrypoint or
  identify the Trainer construction that owns the call, then route to the
  matching converter.
- Statistics, data summaries, histograms, or quantiles across sites:
  `nvflare-fed-stats`.
- With no stated training conversion or optimization intent, an inspect result
  with `dataset.modality` `tabular`/`image` on a data-only target also supports
  `nvflare-fed-stats`. A dataset alongside training code does not override the
  user's requested conversion or optimization workflow. If both statistics
  and training conversion are requested, use the FedStats skill's separate,
  user-ordered workflow rule rather than choosing from modality alone.
- Generic "help me use FLARE here" with no clear workflow: inspect first, then
  recommend the narrowest skill.
- Existing FLARE job that fails or produces suspicious logs:
  `nvflare-diagnose-job`, not conversion.
- Existing FLARE job or project to optimize or improve — low accuracy, an
  underperforming metric, or hyperparameter/algorithm exploration:
  `nvflare-autofl`, not diagnosis.
- POC startup, production submission, Kubernetes deployment, or identity setup:
  route to the corresponding operations or deployment skill when available.
- Non-FLARE Python, web, data science, or generic ML questions: no FLARE skill.

## Output Shape

Summaries should name:

- target path inspected;
- strongest evidence found;
- recommended next skill, no-skill decision, or blocked routing decision;
- unresolved semantic prerequisites and the validation expected in the next
  workflow.

Use the inspection validity and failure handling in the main workflow. Missing
capabilities, inaccessible targets, and invalid output block routing; they do
not prove that no FLARE skill applies.

Do not turn routing into implementation. Once the next skill is clear, hand off
instead of continuing with broad advice.
