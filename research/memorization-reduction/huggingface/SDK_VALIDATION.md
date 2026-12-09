# GPU validation and operating limits

The [Hugging Face walkthrough](README.md#run) was exercised on one H100 NVL on
December 8, 2026. It prepares a public reference, trains two federated clients,
checks scheduled audits, exports the job and evaluates validation-selected global
checkpoints. The [results](README.md#measured-h100-comparison) cover weights
0, 0.5, 1, 2 and 4 on the same seed, initialization, reference and cohorts.

## Tested scope

| Weights | Tested source | Focused tests | CUDA skips | Completed client audits | Intentional schedule skips | Final global audits | Evidence rejection checks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0, 4 | [`86070b69a`](https://github.com/holgerroth/NVFlare/commit/86070b69af21ed04a99062caabcf275c12bd512d) | 75 | 0 | 8 | 22 | 2 | 8 |
| 0.5, 1, 2 | [`e1506caf4`](https://github.com/holgerroth/NVFlare/commit/e1506caf4720e872dd3fc4b778c6c0cac08ed5f7) | 79 | 0 | 18 | 52 | 3 | 24 |

The default 0/4 settings were fixed before execution. The additional weights were
chosen after inspecting that pair and used the same test cohorts. These are
exploratory single-seed results, not independent confirmation or a general optimum.
Every outcome is retained, including increased leakage at weight 0.5. Checkpoints
were selected by public validation CE; final audits never selected checkpoints.
The reference selected epoch 6 and completed 9 epochs. Target selection and stopping
are reported for every weight in the results table and CSV.

Both batches used the same immutable assets and dependency environment. The
training, data, reference, audit, selection and evaluation modules match across
batches; `client.py` and `job.py` differ only in allowed CLI weights. The comparison
accepts explicit variants while preserving its source/configuration checks. The
shared `nvflare/` tree is identical. Independent verification checked compatibility
before combining results; normal `compare.py` still requires one source revision
within a fresh comparison.

The [validation summary](figures/validation.json) records tested revisions,
acceptance hashes, asset/reference identities, verification counts, numerical
limits, resources and figure hashes. The [31-row CSV](figures/audit-example.csv)
includes source, checkpoint and report identities for each aggregate row.
Documentation and plotting changes do not imply another GPU validation run.

Subsequent example fixes disable the unused client-metric selector, restore the
standard persistor checkpoint alongside `selected.pt`, and keep raw membership
evidence in each site's workspace with report-relative paths. Focused local tests
cover those behaviors, report/evidence relocation and test-import isolation.
These fixes have not been rerun on H100; the GPU results and timings above describe
the listed revisions. The optimizer, zero-start warmup and fixed 40-epoch schedule
are unchanged. Older reports retain their original absolute evidence paths and
must be verified with their tested revision; current comparisons require relative
paths.

The onboarding runner and arbitrary-weight CLI use these same training stages.
Local tests check command ordering and failure propagation with the subprocess
boundary mocked, custom-weight export/plot labeling, and inherited GPU visibility
configuration. They do not establish a new end-to-end GPU run or efficacy at
unmeasured weights. The published figure and its source CSV are unchanged.

## Training protocol

Preparation downloads the model/tokenizer using the revision pinned in
[hf_model.py](hf_model.py). All later steps use local assets. Both target runs use
seed 29, identical initialization, cohorts, reference and optimizer settings.
The fixed K=2 configuration uses fp32, eager attention, no TF32, batch size 16,
AdamW with zero weight decay, LR 2e-5 (reference: 1e-5), gradient clipping at 1.0,
and a 40-epoch linear schedule with 3% warmup. The first optimizer step has LR 0:
it initializes AdamW moments without changing weights, then the LR ramps up.
This zero-start warmup is part of the fixed benchmark configuration. TRAP uses
threshold 0. Reference scoring stays enabled in the CE-only run to isolate the
penalty-weight change;
this does not measure the runtime savings of omitting a reference.

Each round trains one local epoch. Both reference and target training allow at
most 40 epochs and stop after three validation epochs without improvement.
**Initialization is eligible for selection.** A research-only FedAvg subclass in
[workflow.py](workflow.py) evaluates the actual aggregated global weights on the
public validation cohort and saves `selected.pt` alongside the configured persistor's
standard `FL_global_model.pt`. Both contain the validation-selected weights.
The client-metric selector is disabled because clients send weights only.
The workflow never selects a checkpoint using a final audit or a client's pre-training
metrics. The SDK remains unchanged.
The exported job gives client task-status probes a
bounded 60-second timeout to accommodate full-state transfers and global validation.
With `run.py --epochs 2`, the same data and 40-epoch learning-rate schedule are used, but
reference and target execution stop after two epochs. The individual scripts'
`--epochs` and `--rounds` limit execution; neither rescales the schedule.

## Numerical and workflow checks

- Reference scores, TRAP loss and all **76 parameter gradients** passed independent
  calculations: reference atol 1e-5/rtol 1e-6; loss 1e-6/1e-6; gradients 1e-6/1e-4;
  audit aggregates atol 1e-6. Maximum reference/loss/gradient errors were
  0 / 1.19e-7 / 0. The real reference activates zero penalty tokens in the diagnostic
  initialization batch; a separate positive-gap fixture exercises every valid token
  and all gradients without affecting training or evaluation.
- Full/difference reconstruction, real ClientRunner baseline pairing, RNG isolation,
  report persistence, the two-epoch smoke and all five job exports passed.
  Exported jobs contain both filters at frequency five, the nested auditor, global
  CE selection and a bounded 60-second client task-status timeout.
- Scheduled report identities/counts reconcile exactly, with no missing, duplicate
  or failed reports. All **15 measured server/client error logs** are empty.
- CPU verification checked inputs, source/import locations, initial baselines,
  reference fingerprints, persistent optimizer steps and selected checkpoint tensors.
  It independently recomputed membership AUROC/nAUC and generated field/record
  accuracy from retained evidence. **CE/token summaries are bound to their reports;
  per-token evidence was not retained for independent CE recomputation.**
- Rejection checks cover missing/duplicate reports, failed tasks with unknown round
  identities, altered aggregates/evidence, missing counts/baselines and substituted
  final-evaluation assets. A second evidence read matched the combined CSV.
- Every coordinate in the global line plot matches the accepted CSV. Global and
  client-trajectory figures were inspected in both PNG and rendered PDF formats.

## Environment and resource budget

Validation used a fresh Python 3.12 venv with the exact source installed editable:
PyTorch 2.15.0, Transformers 5.12.1, NumPy 2.5.5 and Matplotlib 3.11.2. The pinned
container image identity is in the validation summary. This validates the source
workflow; requirements-only installation from PyPI was not tested.

One H100 NVL hosted both clients with **8 CPUs, 64 GiB host RAM and 4 GiB shared
memory**. Sampled whole-device memory peaked at **30,464 MiB**. Budget for the live
trainer/reference/evaluation models, snapshots, updates, optimizer state,
activations, logits and temporary copies. This measured setup is not a minimum
hardware guarantee or a capacity estimate for other models or client concurrency.

| Successful workflow | Measured time | Complete successful attempt |
| --- | ---: | ---: |
| Reference preparation, parity, 0/4 training and final evaluation | 6.8 min | 11.5 min |
| Additional 0.5/1/2 training and final evaluation using prepared assets | 9.9 min | 11.7 min |

Complete attempts include setup and validation overhead; the 0/4 attempt also
includes the two-epoch smoke. A fresh five-weight reproduction prepares its own
reference and trains all five models. These times cover the accepted workflows,
not total development compute. The owned containers exited successfully and
released the GPU.

Synchronized phase timings, process-lifetime host RSS and CUDA allocated/reserved
peak ranges are retained in the validation summary. Allocator peaks include other
live tensors and are not incremental phase costs. Sampling can miss short device
peaks. Reference scoring and auditing remain enabled for every weight.

## Coverage and deployment acceptance

Use the [integration contract](README.md#integrating-the-audit-tools) when adapting
this example:

1. Supply complete model state, including buffers, and the matching reference,
   tokenizer and task cohorts. Adapter-only updates need application-specific
   reconstruction with the correct base model.
2. Derive expected identities from the task schedule. Alert on missing, failed,
   unsupported, duplicate or incomplete reports and reporter errors; distinguish
   intentional schedule skips. Check final global-checkpoint coverage separately.
3. Monitor memory and elapsed time alongside coverage. Completed-only analytics
   cannot reveal absent reports. Apply access and retention policies to reports.
4. Deadlines are cooperative and do not interrupt an in-flight CUDA call. Use an
   external supervisor for hard bounds. Audits are report-only; a separate
   enforcement mechanism must authorize transmission when release approval is required.

These checks demonstrate the bounded workflow. They do not establish production
qualification, general privacy efficacy or a differential-privacy guarantee.
