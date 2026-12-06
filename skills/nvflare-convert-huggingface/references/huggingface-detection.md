# Hugging Face Trainer Detection

Select this converter when the request asks for NVFLARE federated training
or asks multiple sites to train collaboratively with their own local data.
Confirm a supported Hugging Face Trainer owns the supplied entrypoint's
`train()` call with `nvflare agent inspect source <path> --format json --redact on` and
static source reading before editing. A Trainer name or import alone does
not establish federated intent or identify the training owner.

Before running local commands or generating the job, disclose the source paths
to inspect, the files to change, and where simulation will retain logs and
results. Confirm the commands and paths fit the authorized request. The source
inspection emits ownership evidence and paths as JSON, which the host may
capture. Keep reads bounded and summarize redacted facts.

## Request Examples

| Request | Route |
| --- | --- |
| Convert my Transformers Trainer entrypoint to a two-site NVFLARE FedAvg job. | Hugging Face conversion after confirming Trainer ownership. |
| Adapt my TRL SFTTrainer so three sites collaborate while training on their own local datasets. | Hugging Face conversion after confirming SFTTrainer ownership. |
| Move my Trainer to a new single-machine training setup. | Single-machine training workflow. |
| Convert my Hugging Face model to ONNX. | Model format conversion. |
| Convert my trainer. | Clarify the requested target and training framework if the supplied context does not identify them. |
| Serve my Hugging Face model for inference. | Inference serving. |
| Download a Hugging Face model or dataset. | Standalone artifact retrieval. |
| Convert my manual PyTorch optimizer loop that uses `AutoModel` to NVFLARE. | Plain PyTorch conversion when inspection confirms the manual loop. |

## Positive Evidence

A Trainer owns the entrypoint when static inspection can bind its `train()`
call to a supported Trainer instance. Find `ownership.evidence` entries with
`kind` equal to `direct_owner` and `framework` equal to `huggingface`. Require
the Hugging Face converter route with reason `clear_owner` for a new conversion.
That result identifies a framework. If several entrypoints use it, use the
entrypoint specified by the user or ask which one to convert.

Use the following evidence to identify the Trainer and preserve its behavior:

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
- Module-global and closure-captured Trainer instances are statically
  resolvable when normal Python lexical lookup reaches their construction.
- Attribute-held Trainers are resolvable only when construction and `train()`
  occur in the same lexical scope. Cross-method, cross-file, and dynamically
  assigned ownership remains unresolved.

## Facts To Extract

Record exact source locations for:

- Trainer class and construction;
- model class/checkpoint and constructor keyword arguments;
- tokenizer, processor, data collator, formatting function, and dataset fields;
- `TrainingArguments`/`SFTConfig`, especially epochs, steps, output directory,
  saving, evaluation, precision, DeepSpeed, FSDP, and reporting;
- `compute_metrics` output keys and whether higher or lower is better;
- PEFT model/config, adapter type, target modules, rank, alpha, dropout, bias,
  task type, and modules-to-save;
- distributed initialization and launcher command;
- source data paths, site partitioning, and validation split;
- callbacks, trackers, checkpoint resume, and prebuilt optimizer/scheduler.

Never import or execute the training module to discover these facts.
