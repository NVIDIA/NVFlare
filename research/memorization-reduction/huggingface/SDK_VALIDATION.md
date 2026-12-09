# GPU validation and operating limits

The [Hugging Face walkthrough](README.md#run) was exercised on one H100 NVL on
December 8, 2026. It prepares a public reference, trains two federated clients,
checks scheduled audits, exports the job and evaluates validation-selected global
checkpoints. The [results](README.md#measured-h100-comparison) cover weights
0, 0.5, 1, 2 and 4 on the same seed, initialization, reference and cohorts.

For a first run, start with the [walkthrough README](README.md). This guide holds
[tested scope](#tested-scope), [training protocol](#training-protocol),
[resource measurements](#environment-and-resource-budget), [artifact and coverage details](#artifacts-and-evidence),
[recovery steps](#failure-recovery-and-standalone-commands), [deployment paths](#export-and-deployment-paths),
[plot regeneration](#comparing-and-redrawing-results) and [audit integration](#audit-integration-contract).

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

Use the [integration contract](#audit-integration-contract) when adapting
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

## Cohorts and result interpretation

The synthetic task follows the structure of the [TRAP benchmark](../TRAP_DP_RESULTS.md):
99% of training dossiers ask for five fields visible in the input (`full_name`,
`application_id`, `personal_email`, `phone_number`, `current_address`); 1% ask for a
random four-digit favorite number that is absent from the input. Useful extraction
and secret memorization are distinct objectives.

| Data | Records | Role |
| --- | ---: | --- |
| Target training | 2,000 (1,000 per client, including 10 secrets each) | Federated training from pretrained initialization |
| Public reference training | 2,000, including 20 secrets | Separate model trained with CE; never aggregated |
| Public validation | 200, including 2 secrets | Reference and global-checkpoint selection by completion CE |
| Test utility | 200, including 2 secrets | CE/token accuracy on the mixture; generated extraction accuracy on 198 ordinary dossiers |
| Local audit per client | 5 development secret members + 100 nonmembers | Compare each client's incoming and outgoing model |
| Final global audit | 10 other secret members + 200 nonmembers | Held-out membership audit; never used for model selection |

All identities are disjoint except that audit members are deliberately drawn from
target training. Audit queries contain only the applicant's name and identifier;
split/member labels are never part of the prompt. These are fresh fictional
records, not the benchmark's original dossiers. The example reproduces its task
structure and two-client (K=2) baseline/TRAP configuration, **not its published efficacy results**.

In this run, weight 1 reduced both leakage measures while losing 0.10 percentage
points of field accuracy and 0.51 points of whole-record accuracy relative to
CE-only training. Weights 2 and 4 reduced leakage further with larger accuracy
costs. Weight 0.5 slightly improved extraction accuracy but **increased both
leakage measures**. A nonzero TRAP weight alone does not establish a benefit;
checkpoint selection also produced different training durations across these runs.
For weight 0.5, TRA AUROC rose from 0.8195 to 0.9050, so the increase is present
before converting to nAUC. Its selected checkpoint is epoch 8, versus epoch 4
for CE-only. This single-seed comparison cannot isolate whether the weak penalty,
longer training or sampling variation explains the increase.

## Artifacts and evidence

Here `$RUN` is the directory passed to `run.py --output`, and `$CASE` is one
variant directory, such as `$RUN/without-trap` or `$RUN/with-trap`.

| Artifact | What it establishes |
| --- | --- |
| `assets/manifest.json` | Pinned model, data/checkpoint hashes, reference history and resources |
| `parity/parity.json` | Independent reference/loss/all-parameter-gradient and audit checks at declared tolerances |
| `$CASE/federation/validation.json` | CE of initialization and each actual global aggregate |
| `$CASE/federation/selection.json`, `selected.pt` | Validation-selected epoch, CE and checkpoint hash |
| `$CASE/federation/simulation/.../FL_global_model.pt` | Same selected weights in the standard persistor format |
| `$CASE/federation/training.complete.json` | Actual completed rounds and stopping reason |
| `$CASE/federation/simulation/.../memorization_audits/*.json` | One report per client task: completed audit at round 0/every 5 rounds, or explicit schedule skip |
| `$CASE/federation/measurements/` | Per-client training runtime, reference-scoring time, memory, steps and SDK import identities |
| `$CASE/final/.../memorization_audits/*.json` | Final global leakage and separate generated extraction utility, bound to `selected.pt` |
| `memorization_audits/evidence/*.json` beneath each site's job run directory | Local raw membership scores, referenced by relative path and hash in the adjacent report |
| `$RUN/comparison/` | Verified aggregate CSV; final utility/leakage and individual-client progression figures (PNG/PDF) |

### Epochs, rounds and validation names

One federated round performs one local epoch at each client. Reports and the CSV
use **zero-based round indices**; epoch counts are one-based after training.
Thus round 0 means the first local epoch, and a global model selected at epoch 4
has `round=3`. Initialization is epoch 0 with no round (`null` in JSON, blank in
the CSV). Client progression plots show completed rounds (`round + 1`).

These names refer to different parts of the workflow:

| Name | Meaning |
| --- | --- |
| Public validation cohort | Held-out records whose CE selects reference and global checkpoints. |
| `assets/reference-validation.json` | Reference-model CE history over epochs. |
| `<variant>/federation/validation.json` | CE history of actual global aggregates, including initialization. |
| `validate.py` / `parity/parity.json` | Numerical SDK checks before training; they do not select checkpoints. |
| `SDK_VALIDATION.md` | Human-readable account of which revisions and workflows were tested. |
| Shipped `figures/validation.json` | Provenance and measurements for the published example results. |

### Coverage and evidence checks

Coverage uses **actual completed rounds**, so two configurations may stop at
different epochs. Every task must have exactly one report. Unexpected failures,
missing/duplicate identities, incomplete paired fingerprints or a skipped scheduled
audit fail coverage. An intentional `skipped / schedule` report is expected on
other rounds. For two rounds, each run has four task reports: two completed audits
and two schedule skips. At the 40-round ceiling, each has 80 reports: 16 completed
audits and 64 schedule skips.

`evaluate.py` rejects a prepared asset bundle that differs from training and
records its manifest hash in the final report. `compare.py` checks both runs'
settings, input/source identities, initialization, selection history, checkpoint
hashes, final evaluation assets and coverage. It independently recomputes
membership AUROC/nAUC from retained scores and extraction accuracy from generated
text before exporting aggregates. Raw scores and per-record predictions remain in
the local run directory; they are not DP releases. The walkthrough enables raw
membership evidence with `DossierAuditor(save_evidence=True)`; the adapter defaults
to aggregate reports only. Evidence is written in the executing site's job workspace,
not an exporter-machine path. New evidence directories use mode `0700` and files
use `0600` on POSIX. Keep each `memorization_audits` directory and its `evidence`
subdirectory together when relocating reports for authorized local verification.
`compare.py` resolves evidence relative to the report and verifies its hash;
it rejects absolute paths and paths escaping that directory. This layout does not
transfer private site evidence to the server. Training completion alone does
not establish audit coverage or acceptable leakage.

### Reading audit metrics

The final figure separates generated field/record accuracy on unseen ordinary
records from secret membership leakage. nAUC is `2 * abs(AUROC - 0.5)`: either
attack direction counts as leakage. The CSV retains directional AUROC as well.
Local trajectories remain separate for each client; they use development members,
not the final cohort. Each local cohort has only **five members**, so AUROC/nAUC
can vary substantially when a few records change rank; chance performance need
not produce exactly zero nAUC in a finite sample. The first plotted point is the
outgoing model after one local epoch, not the shared initialization. Treat these
trajectories as audit diagnostics, not a reliable ranking of nearby weights.
One synthetic seed cannot establish efficacy or uncertainty.

## Failure recovery and standalone commands

The runner prints the failed script and keeps everything under `--output`.
Inspect the error and the simulator logs under `<variant>/federation/simulation`.
Confirm that the failed job's processes have stopped before starting another run.
There is no checkpoint-resume mode: retry the full walkthrough with a new output
path, such as `/tmp/trap-hf-dossier-2`. Keep the old directory for diagnosis.

To avoid retraining after a failure confined to **final evaluation**, preserve
only that partial output and rerun the standalone evaluation. For example, when
training and coverage for `with-trap` succeeded but `evaluate.py` failed:

```bash
RUN=/tmp/trap-hf-dossier-1
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
# If final/ was created, move it to a fresh diagnostic name first.
mv "$RUN/with-trap/final" "$RUN/with-trap/final-failed-1"
python evaluate.py --assets "$RUN/assets" --federation "$RUN/with-trap/federation" --output "$RUN/with-trap/final"
```

If evaluation failed before creating `final/`, omit the move. Once **all** variants
have successful training, coverage and final evaluations, run comparison into a
fresh directory:

```bash
python compare.py --runs "$RUN" --output "$RUN/comparison-retry-1"
```

Use the same checkout, assets and weights as the original run; pass `--weights`
when comparing a custom set. A failed training job must be rerun from initialization
in a fresh federation output, not relabeled as completed. Do not delete reports,
skip coverage failures or hand-edit completion markers to make comparison pass.

The environment settings above select a visible GPU (`CUDA_VISIBLE_DEVICES`), set
the cuBLAS workspace configuration used by this protocol (`CUBLAS_WORKSPACE_CONFIG`),
and disable the environment override that can force TF32 on
(`TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0`). The scripts also disable TF32 in PyTorch.
They are process settings, unrelated to exporting an NVFlare job.

Standalone `prepare.py` checks the selected device before creating assets or downloading
the model. This detects unavailable devices; it does not prove the full model will
fit in GPU memory. `run.py` locates its scripts itself, and `job.py` resolves the
client script relative to its own file, so both can be invoked by path from another
directory.

## Export and deployment paths

From the example folder, export without starting a simulation:

```bash
python job.py --assets /tmp/trap-hf-dossier-1/assets --output /tmp/trap-hf-export-1 \
  --export --export-dir /tmp/trap-hf-job-1
```

Add `--trap-weight 0` for CE-only. `--export` and `--export-dir` are shared Recipe
options consumed by NVFlare before the script parser; `job.py --help` lists them
in its closing note. Export works without a GPU and bundles the custom Python
modules. **It does not bundle the data/model assets or rewrite deployment paths.**

The exported configuration retains these absolute locations from the export machine:

| Location in exported configuration | What to provision or change before deployment |
| --- | --- |
| `assets_dir`, client `--assets`, persistor `source_ckpt_file_full_name` | Place the appropriate local assets at those paths, or change them to paths available at the executing site/server. |
| Server workflow `output_dir` (from `--output`) | Create a writable directory on the server and copy the generated `run-config.json` there. The workflow writes selected weights, validation history and completion records there. |
| Client `--measurements` (under `--output`) | Create a writable measurement directory at each site, or set a separate site-local path. |

Raw audit evidence is different: it resolves at execution time under each site's
job workspace, beside the reports; no exporter evidence path is embedded.
Collect the server's output files for standalone final evaluation. The comparison
script expects the simulator layout; distributed artifact collection and mapping
into that layout are deployment work, not performed by job export.

This simulation shares fictional data on one filesystem. In a real job, keep
private training/audit cohorts at their sites and give the server only the
architecture, initial weights and appropriate public validation data. Adapt the
bundle-loading paths and cohort access accordingly.

## Comparing and redrawing results

The default epoch ceiling remains 40; add `--epochs 2` for a wiring smoke.
Arbitrary weights are exploratory settings, not validated recommendations.
The runner, `job.py`, client, comparison and plots share the numeric weights.
Output names are `without-trap` for 0, `with-trap` for 4 and, for example,
`trap-1p5` for 1.5. Duplicate, negative and nonfinite values are rejected.
`compare.py` requires those directory names; the runner creates them automatically.
For manual runs, use the same names and pass the same `--weights` to comparison.
All weights use the same reference and initialization; no automatic tuning occurs.

A fresh five-weight run includes reference preparation and all five target runs,
so it takes longer than the additional-three-workflow timing quoted above.
`compare.py` still requires matching source, settings and assets; adding weights
cannot bypass those checks. The published results verified compatibility between
two tested revisions before combining them.
The runner already draws the global line comparison from **your run's CSV** as
`comparison/audit-example.png` and `.pdf`. To redraw it separately:

```bash
python figures/plot_audit_example.py --csv /tmp/trap-hf-dossier-1/comparison/audit-example.csv \
  --strength-lines --output-dir /tmp/trap-hf-own-plots-1
```

To render the shipped results instead, omit `--csv`:

```bash
python figures/plot_audit_example.py --strength-lines --output-dir /tmp/trap-hf-published-plots-1
```

Both commands write `audit-strength-lines.png` and `.pdf` in the requested fresh
directory. `--output-dir` is required and existing directories are refused, so
neither command overwrites the tracked figures. Omit `--strength-lines` to render
the optional bar comparison and client trajectories in a fresh output directory.

## Audit integration contract

The input and output filters use the same schedule:

```python
recipe.add_client_input_filter(AuditSnapshotFilter(frequency=5), tasks=["train"])
recipe.add_client_output_filter(
    MemorizationAuditFilter(auditor=DossierAuditor(assets), frequency=5), tasks=["train"]
)
```

The snapshot lives in a process-local attribute on the task's `FLContext`, outside
its serializable properties. Both filters must see that same context object in the
same process. It is not relayed to MultiProcessExecutor workers. A missing baseline
reports `unsupported / missing_baseline`; it is never treated as zero leakage.

`DossierAuditor` reconstructs an independent evaluation model from **complete model
state**, including buffers. Adapter-only updates require application-specific
reconstruction with the matching base model; passing adapter weights to this
full-state adapter is unsupported. Task-specific cohorts and attacks remain the
application's responsibility.

Audits are report-only and never suppress transmission. JSON reports also generate
a job audit-log event; optional scalar analytics are opt-in. A deployment needing
release approval must add a separate enforcement mechanism. Deadlines are
cooperative, checked between batches, and do not interrupt an in-flight CUDA call.
Budget for snapshots, reconstructed models and the frozen reference in addition to
training. The scorer's optional cache is keyed by batch and is unbounded; this
walkthrough leaves that cache disabled.

## Adapting the workflow

| Replace | Entry point | Keep explicit |
| --- | --- | --- |
| Synthetic records and cohorts | `dossier_data.py` | Disjoint reference, validation and final cohorts; which members local audits may use |
| Tokenization and architecture | `hf_model.py` | Completion masking, complete state and tokenizer/scoring identity |
| Reference preparation | `prepare.py` | Training data authorization, checkpoint selection and immutable file hashes |
| Local objective and optimizer | `training.py`, `client.py` | Persistent optimizer semantics, TRAP weight and training budget |
| Global selection | `workflow.py` | Validation of the actual aggregate; keep final audit data out of selection |
| Utility and membership evaluation | `evaluate.py`, `DossierAuditor` | Task-appropriate generated outputs, attacks, denominators and resource budgets |
| Coverage and result acceptance | `check_coverage.py`, `compare.py` | Expected site/round schedule, unsupported outcomes and evidence bindings |

Start with the fixed walkthrough before replacing these pieces. A successful run
shows that the integration works; a useful operating point must be evaluated for
your own task, reference, cohorts and deployment constraints.

### Using Hugging Face Trainer

The example uses a hand-written PyTorch loop with Hugging Face models, not
`transformers.Trainer`. To adapt a Trainer workflow, override `Trainer.compute_loss`
to compute CE plus this penalty using the same completion mask, and return
`(loss, outputs)` when `return_outputs=True`. Keep the reference outside the
optimizer. Gradient accumulation needs consistent valid-token normalization for
**both** CE and TRAP; `PTTRAPLoss` accepts a `normalizer` for the accumulation
window. This is an adaptation outline, not a tested Trainer implementation.
The [Hello Hugging Face example](../../../examples/hello-world/hello-huggingface/README.md)
shows how to federate a Trainer with `flare.patch(trainer)`.
