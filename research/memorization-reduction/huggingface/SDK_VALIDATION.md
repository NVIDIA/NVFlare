# GPU validation and operating limits

The [Hugging Face walkthrough](README.md#run) was exercised on one H100 NVL on
December 9, 2026. It prepares a public reference, trains two federated clients,
checks scheduled audits, exports the job and evaluates validation-selected global
checkpoints. The [results](README.md#measured-h100-comparison) cover weights
0, 0.5, 1, 2 and 4 on the same seed, initialization, reference and cohorts.

For a first run, start with the [walkthrough README](README.md). This guide holds
[tested scope](#tested-scope), [training protocol](#training-protocol),
[resource measurements](#environment-and-resource-budget), [artifact and coverage details](#artifacts-and-evidence),
[recovery steps](#failure-recovery-and-standalone-commands), [deployment paths](#export-and-deployment-paths),
[plot regeneration](#comparing-and-redrawing-results) and [audit integration](#audit-integration-contract).

## Tested scope

The standard-component workflow passed at pre-merge revision
`f3ff7d3aabfa32b29735baa3bbe9146784b0b51b` in
[NVIDIA/NVFlare#5987](https://github.com/NVIDIA/NVFlare/pull/5987).
The checked-in [validation summary](figures/validation.json) preserves that exact
tested SHA and its acceptance hashes across a squash merge.
All **87 focused tests passed with zero CUDA skips**, including the native
checkpoint-loader regression. Both workflows below prepared a fresh reference;
the five measured variants shared their workflow's reference and initialization.

| Workflow | Fixed target rounds | Completed client audits | Schedule skips | Final global audits | Aggregate CSV rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Smoke: weights 0 and 4 | 2 | 4 | 4 | 2 | 6 |
| Measured: weights 0, 0.5, 1, 2 and 4 | 10 | 20 | 80 | 5 | 25 |

All five job exports passed. CPU verification passed **42 actual-evidence rejection
checks** and reread the evidence before acceptance. A second minimized read bound
the exported receipt to its source, evidence hashes and terminal records. Raw
records, scores, predictions and logs remain on the validation host.

All five weights were fixed before this rerun. They came from the earlier
exploration on these same synthetic cohorts; this is a workflow validation,
not independent confirmation of efficacy or an optimum. Checkpoints are selected
by public validation CE; final audits never select checkpoints. The measured
reference selected epoch 6 and completed 9 epochs within its ten-epoch budget.

The [validation summary](figures/validation.json) records the exact tested revision,
acceptance and asset hashes, verification counts, numerical limits, resources and
figure hashes. The [aggregate CSV](figures/audit-example.csv) binds each row to its
checkpoint and audit report. The [original 525-fit benchmark](../TRAP_DP_RESULTS.md)
and [24-workflow GB300 SDK validation](../SDK_VALIDATION_GB300.md) are documented
separately from this December 9 H100 run.

## Training protocol

Preparation downloads the model/tokenizer using the revision pinned in
[hf_model.py](hf_model.py). All later steps use local assets. All target runs use
seed 29, identical initialization, cohorts, reference and optimizer settings.
The fixed K=2 configuration uses fp32, eager attention, no TF32, batch size 16,
AdamW with zero weight decay, LR 2e-5 (reference: 1e-5), gradient clipping at 1.0,
and a 40-epoch linear schedule with 3% warmup. The first optimizer step has LR 0:
it initializes AdamW moments without changing weights, then the LR ramps up.
This zero-start warmup is part of the fixed benchmark configuration. TRAP uses
threshold 0. Reference scoring stays enabled in the CE-only run to isolate the
penalty-weight change; this does not measure the runtime savings of omitting a reference.
The ten-round target run executes only the first quarter of the 40-epoch schedule;
its learning rate is still about 77% of the peak after round 10. This is a truncated
schedule, not a complete warmup-and-decay cycle rescaled to ten rounds.

Each target round trains one local epoch. The default is ten fixed rounds, with
no target early stopping. Both clients evaluate the same incoming global model on
the same public validation cohort before local training and report CE. The standard
`IntimeModelSelector` minimizes that CE and the standard persistor saves
`best_FL_global_model.pt`; `FL_global_model.pt` holds the last aggregate.

The selector skips initialization at round zero. Incoming-model validation at
round r scores the model trained for r epochs. Thus a ten-round run selects among
epochs 1 through 9; the epoch-10 aggregate is saved separately but is not a selector
candidate. Final audit data never select checkpoints. At least two rounds are
required; `--epochs 2` runs the wiring smoke without rescaling the learning-rate
schedule. Reference preparation retains validation-CE selection and patience three
within the requested epoch budget (ten by default through the runner).

The simulator uses a bounded 60-second client task-status timeout. A small local
receipt records successful execution and binds the standard checkpoints and metrics;
no custom controller or duplicate checkpoint is needed.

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
  identities, altered aggregates/evidence and substituted final-evaluation assets.
  A second evidence read matched each workflow's CSV.
- Every coordinate in the global line plot matches the accepted CSV. Global and
  client-trajectory figures were inspected in both PNG and rendered PDF formats.

## Environment and resource budget

Validation used a fresh Python 3.12 venv with the exact source installed editable:
PyTorch 2.15.0, Transformers 5.12.1, NumPy 2.5.5 and Matplotlib 3.11.2. The pinned
container image identity is in the validation summary. This validates the source
workflow; requirements-only installation from PyPI was not tested.

One H100 NVL hosted both clients with **8 CPUs, 64 GiB host RAM and 4 GiB shared
memory**. Sampled whole-device memory peaked at **13,520 MiB**. Budget for the live
trainer/reference/evaluation models, snapshots, updates, optimizer state,
activations, logits and temporary copies. This measured setup is not a minimum
hardware guarantee or a capacity estimate for other models or client concurrency.

| Measured scope | Time |
| --- | ---: |
| Two-round 0/4 smoke, including fresh reference and final evaluation | 2.9 min |
| Fresh reference, parity, all five ten-round variants and final evaluations | 16.9 min |
| Container execution including setup, tests, both workflows and exports | 21.1 min |
| Separate CPU-only evidence verification | 19.5 s |

The final verifier in the workflow container initially compared CLI float weights
(`0.0`) with integers (`0`) in its own CSV reconstruction. That check failed after
all scientific stages and exports had exited successfully. Corrected CPU-only
verification used the original source/results read-only, retained exact comparisons
and all scientific assertions, and passed. Its terminal result is separate from
the original container's exit code 1; both are recorded in the validation summary.
No training or inference was repeated for that verification correction.

An earlier 2.8-minute attempt found that the example's utility loader did not
unwrap the standard persistor checkpoint envelope. That bug and its regression
were fixed before the tested revision above. The failed attempt is preserved;
its measured five-weight stage never began. Total container execution across the
failed smoke attempt, measured attempt and CPU verifier was **24.2 minutes**.
All owned containers were removed and the GPU was released. These durations do
not include idle time between attempts or total historical development compute.

Synchronized client **incoming validation plus training** took 3.11–6.61 seconds
per task; reference scoring within that interval took 0.65–1.50 seconds. Paired
client audits took 2.64–2.92 seconds. These phase times exclude simulator startup,
transport and other workflow overhead. Process-lifetime host RSS and CUDA
allocated/reserved peak ranges are in the validation summary. Allocator peaks
include other live tensors and are not incremental phase costs; sampling can miss
short device peaks. Reference scoring remains enabled even at weight zero.

## Coverage and deployment acceptance

Use the [integration contract](#audit-integration-contract) when adapting
this example:

1. Supply complete model state, including buffers, and the matching reference,
   tokenizer and task cohorts. Adapter-only updates need application-specific
   reconstruction with the correct base model.
2. Derive expected identities from the task schedule. Alert on missing, failed,
   unsupported, duplicate or incomplete reports and reporter errors; distinguish
   intentional schedule skips. Check validation-selected global-checkpoint coverage separately.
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

Weights 1, 2 and 4 had lower observed membership scores than CE-only training,
with extraction-accuracy costs. Weight 1 lost 0.61 percentage points of field
accuracy and 3.03 points of whole-record accuracy. Weight 4 lost 1.11 and 3.03
points respectively. Whole-record accuracy was slightly higher at weight 4 than
at 2, so the utility cost is not monotonic in weight. Test-mixture CE was 1.35×,
3.21× and 3.98× CE-only at weights 1, 2 and 4; this cost is separate from generated
field/record accuracy.

Weight 0.5 slightly improved extraction accuracy but had higher observed membership
scores. Its TRA AUROC rose from 0.8195 to 0.9050, so the increase exists before
conversion to nAUC. All targets trained for ten rounds; validation selected epoch
8 for weight 0.5 versus epoch 4 for CE-only. This single-seed comparison cannot
isolate the effects of penalty strength, selected training duration and sampling
variation. The walkthrough's fixed rounds and native selector differ from the
historical benchmark's early-stopping protocol; these results do not reproduce
that benchmark.

**Weights 2 and 4 selected epoch 9, the last eligible checkpoint.** Two of five
variants reached that selection limit, while CE-only selected epoch 4. Their best
eligible validation CE occurred at the boundary, so these runs do not establish
convergence or a plateau. Additional training could improve or worsen utility and
leakage; it has not been measured here. Equal ten-round execution budgets therefore
do not make this a comparison of checkpoints trained for the same number of epochs.

## Artifacts and evidence

Here `$RUN` is the directory passed to `run.py --output`, and `$CASE` is one
variant directory, such as `$RUN/without-trap` or `$RUN/with-trap`.

| Artifact | What it establishes |
| --- | --- |
| `assets/manifest.json` | Pinned model, data/checkpoint hashes, reference history and resources |
| `parity/parity.json` | Independent reference/loss/all-parameter-gradient and audit checks at declared tolerances |
| `simulation/.../metrics/round_metrics.jsonl` | Pre-training client validation CE for each incoming global model |
| `simulation/.../metrics/metrics_summary.json` | Standard selector round and best CE |
| `simulation/.../app_server/best_FL_global_model.pt` | Standard selected global checkpoint |
| `$CASE/federation/simulation/.../FL_global_model.pt` | Final aggregate, distinct from the selected checkpoint |
| `$CASE/federation/training.complete.json` | Successful simulator completion, fixed rounds and hashes of standard result artifacts |
| `$CASE/federation/simulation/.../memorization_audits/*.json` | One report per client task: completed audit at round 0/every 5 rounds, or explicit schedule skip |
| `$CASE/federation/measurements/` | Per-client incoming validation plus training runtime, reference-scoring time, memory, steps and SDK import identities |
| `$CASE/final/.../memorization_audits/*.json` | Final global leakage and separate generated extraction utility, bound to the standard best checkpoint |
| `memorization_audits/evidence/*.json` beneath each site's job run directory | Local raw membership scores, referenced by relative path and hash in the adjacent report |
| `$RUN/comparison/` | Verified aggregate CSV; final utility/leakage and individual-client progression figures (PNG/PDF) |

### Epochs, rounds and validation names

One federated round performs one local epoch at each client. Audit reports and
the CSV identify **outgoing models with zero-based round indices**: round 0
follows the first local epoch. A global checkpoint trained for four epochs has
`selected_epoch=4` and audit `round=3`. Client progression plots show completed
rounds (`round + 1`).

The standard metrics writer instead labels the **incoming model's validation**
by the task round: metrics round 4 evaluates the global model already trained for
four epochs. Its `best_round=4` therefore maps to `selected_epoch=4` and audit
`round=3`. The completion receipt makes that mapping explicit. Initialization is
excluded by the selector, so selected global reports never use a null round.

These names refer to different parts of the workflow:

| Name | Meaning |
| --- | --- |
| Public validation cohort | Held-out records whose CE selects reference and global checkpoints. |
| `assets/reference-validation.json` | Reference-model CE history over epochs. |
| `metrics/round_metrics.jsonl` | CE of incoming global models before local training. |
| `validate.py` / `parity/parity.json` | Numerical SDK checks before training; they do not select checkpoints. |
| `SDK_VALIDATION.md` | Human-readable account of which revisions and workflows were tested. |
| Shipped `figures/validation.json` | Provenance and measurements for the published example results. |

### Coverage and evidence checks

Coverage requires all **configured fixed rounds** to complete. Every task must
have exactly one report. Unexpected failures,
missing/duplicate identities, incomplete paired fingerprints or a skipped scheduled
audit fail coverage. An intentional `skipped / schedule` report is expected on
other rounds. For two rounds, each run has four task reports: two completed audits
and two schedule skips. At the default ten rounds, each has 20 reports: four completed
audits and 16 schedule skips. At 40 rounds, each has 80 reports: 16 completed audits
and 64 schedule skips.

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

The absolute value in nAUC introduces a positive finite-sample null expectation.
For the final cohort's 10 members and 200 nonmembers, the exact random-rank null
(exchangeable scores with no ties) has mean **0.15039** and 95th percentile
**0.366**. These are single-attack reference values, not confidence intervals for
the measured models or a universal leakage threshold; ties, cohort differences
and taking the maximum across attacks change their interpretation. Both attacks
for weights 2 and 4 lie inside this band, as does weight 1's TRA nAUC (0.352);
weight 1's likelihood nAUC (0.513) lies outside it. These observations cannot
establish a leakage ranking between weights 2 and 4 or prove absence of leakage.
The README rounds nAUC to two decimals; the CSV retains full precision.

The [preprint](https://arxiv.org/abs/2609.32293), Appendix E.1 (Figure 33), reports
untrained worst-case nAUC 0.13 for its 70M dossier experiment, with 20 members and
200 nonmembers. That value is the maximum across four scores, unlike the separate
likelihood and TRA values here. Section 3 and Appendix E.4 discuss finite-sample
chance behavior; the paper's empirical floor is not interchangeable with the
single-attack random-rank null above. This walkthrough has no final-cohort
untrained-model measurement.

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

There are only two observations per client: completed rounds 1 and 6. They cannot
establish how leakage evolved between those rounds or during rounds 7–10. A future
run intended to study audit dynamics could audit every two or three rounds, with
matching filter, coverage-checker and comparison settings. That would require new
measurements and updated runtime accounting; the current evidence uses frequency
five throughout.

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
| Standard server job workspace | The persistor and metrics writer write checkpoints and selection metrics here; no custom server output path is configured. |
| Client `--measurements` (under `--output`) | Create a writable measurement directory at each site, or set a separate site-local path. |

Raw audit evidence is different: it resolves at execution time under each site's
job workspace, beside the reports; no exporter evidence path is embedded.
Collect the server's output files for standalone final evaluation. The comparison
script expects the simulator layout; distributed artifact collection and mapping
into that layout are deployment work, not performed by job export.

This simulation shares fictional data on one filesystem. In a real job, keep
private training/audit cohorts at their sites. The server needs the architecture
and initial weights; clients need the appropriate public validation data. Adapt the
bundle-loading paths and cohort access accordingly.

## Comparing and redrawing results

The default target budget is ten fixed rounds; add `--epochs 2` for a wiring smoke.
Arbitrary weights are exploratory settings, not validated recommendations.
The runner, `job.py`, client, comparison and plots share the numeric weights.
Output names are `without-trap` for 0, `with-trap` for 4 and, for example,
`trap-1p5` for 1.5. Duplicate, negative and nonfinite values are rejected.
`compare.py` requires those directory names; the runner creates them automatically.
For manual runs, use the same names and pass the same `--weights` to comparison.
All weights use the same reference and initialization; no automatic tuning occurs.

A fresh five-weight run includes reference preparation and all five target runs.
`compare.py` requires matching source, settings and assets; adding weights cannot
bypass those checks.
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

The loss, scorer, filters, `PTMemorizationAuditor` and `MemorizationAuditReporter`
are experimental SDK components. The [programming guide](../../../docs/programming_guide/memorization_reduction.rst)
describes their contracts. `DossierAuditor` in [hf_model.py](hf_model.py) subclasses
`PTMemorizationAuditor`: `build_model()` supplies the evaluation architecture and
`evaluate()` supplies task-specific member/nonmember scores. The base adapter
handles full/difference reconstruction, RNG isolation and aggregate audit metrics.
`MemorizationAuditFilter` constructs a `MemorizationAuditReporter` internally to
persist local JSON and call the job audit service; [evaluate.py](evaluate.py) uses
the same reporter directly for selected global-model audits. See the README for
[scorer construction](README.md#how-trap-enters-the-training-loop) and
[filter wiring](README.md#integrating-the-audit-tools).

The input and output filters use the same schedule:

```python
recipe.add_client_input_filter(AuditSnapshotFilter(frequency=5), tasks=["train"])
recipe.add_client_output_filter(
    MemorizationAuditFilter(auditor=DossierAuditor(assets, save_evidence=True), frequency=5), tasks=["train"]
)
```

`save_evidence=True` retains the per-record evidence required by `compare.py`;
aggregate JSON reports alone are insufficient for that verification.

The snapshot lives in a process-local attribute on the task's `FLContext`, outside
its serializable properties. Both filters must see that same context object in the
same process. `get_serializable_data`, the FOBS context decomposer and
`FLContext.clone()` omit the snapshot attribute. A missing baseline reports
`unsupported / missing_baseline`; it is never treated as zero leakage.

`DossierAuditor` reconstructs an independent evaluation model from **complete model
state**, including buffers. Adapter-only updates require application-specific
reconstruction with the matching base model; passing adapter weights to this
full-state adapter is unsupported. Task-specific cohorts and attacks remain the
application's responsibility.

Audits are report-only and never suppress transmission. The reporter also calls
the job audit service. Persistence depends on its configured auditor: the
simulator installs a no-op auditor, so no job audit-log events are recorded in
this walkthrough. Optional scalar analytics are opt-in. A deployment needing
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
| Global selection | `job.py`, `client.py` | Standard CE-min selector; validate received global weights before training; keep final audit data out of selection |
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
