# Hugging Face TRAP and audit workflow

**TRAP (Target Reference Advantage Penalty)** adds a training penalty when a model
predicts a token more confidently than a frozen reference model. Its purpose is
to reduce memorization while retaining useful task learning. This walkthrough
trains Pythia-70M with two federated clients, compares ordinary cross-entropy (CE)
training against TRAP weight 4, and audits the selected global models.
TRAP has no differential-privacy guarantee. See the
[TRAP preprint](https://arxiv.org/abs/2609.32293) and [research overview](../README.md).

## Before you start

- **Hardware and time:** this walkthrough requires CUDA and uses one visible GPU
  for both clients. The measured H100 NVL 0/4 workflow took **6.8 minutes** and the
  five-weight validation peaked at **30,464 MiB of whole-device memory** (about
  30 GiB). Allow extra time for installation/downloads and memory headroom; these
  are observations, not a minimum GPU specification or a runtime promise.
  [Measurement scope](SDK_VALIDATION.md#environment-and-resource-budget).
- **Environment:** Python 3.12. Scripts use logical `cuda:0`; set
  `CUDA_VISIBLE_DEVICES` before launching to select a physical GPU. The complete
  walkthrough has no CPU mode. The SDK components support CPU too; the
  [tiny CPU example](../README.md#minimal-smoke-example) is an alternative wiring check.
- **Reference data:** the example generates fictional data for you. For a real
  task, you need authorized, task-matched public data **disjoint from private
  target training and evaluation cohorts** to train the reference. Start reference
  and target from compatible model/tokenizer states; do not train the reference
  on private target records or use final audit data to select it.
- **Model state:** this example fine-tunes and exchanges the full model. Its audit
  adapter does **not** support adapter-only LoRA/PEFT updates. Those need an
  adapter that reconstructs complete state with the matching base model.

## Run

From the repository root, install the example in a fresh environment:

```bash
cd research/memorization-reduction/huggingface
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Then run the default 0/4 comparison in a **new output directory**:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --output /tmp/trap-hf-dossier-1
```

For a first wiring check instead, use a two-epoch smoke:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --output /tmp/trap-hf-smoke-1 --epochs 2
```

[run.py](run.py) prepares a reference, checks numerical parity, trains and audits
each variant, checks coverage, evaluates selected global checkpoints, and produces
comparison figures. It uses your current Python environment and sets the fp32
CUDA environment flags for each step. A failing step stops the runner and preserves
its files; your interactive shell and venv stay open. It never overwrites or
silently resumes an existing output directory.
Standalone `prepare.py` also checks the selected device before creating assets or
downloading the model. This detects unavailable devices; it does not prove the
full model will fit in GPU memory.

## What success looks like

For a two-epoch smoke, each variant's coverage check should print these values:

```json
{"complete": true, "expected": 4, "reports": 4, "problems": []}
```

Each variant has two completed client audits at round zero, two intentional
schedule skips at round one, and one final global audit. At the end, `compare.py`
prints JSON containing `"accepted": true` and the final results, followed by:

```text
Walkthrough complete. Results: /tmp/trap-hf-smoke-1/comparison
```

Open `comparison/audit-example.png` (selected global accuracy and leakage) and
`comparison/audit-progress.png` (individual client audits); PDF versions and
`audit-example.csv` are beside them. A smoke proves the workflow is connected,
**not that TRAP improved privacy or accuracy**. Use the default 40-epoch ceiling
for the measured protocol. The published table is an observed single-seed result,
not an exact-output test: hardware, dependency and source differences can change
numbers. Success means complete checks and evidence, not matching the table or
forcing every nonzero weight to outperform CE-only.

## If a step fails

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

## How TRAP enters the training loop

For each valid completion token, TRAP adds a positive-advantage penalty:

```text
loss = CE + weight × mean_valid(max(0, log p_target(token) - log p_reference(token) - threshold))
```

The reference is frozen and receives no gradients. Weight 0 gives CE-only training;
larger weights penalize positive advantage more strongly. The walkthrough uses
threshold 0, masks prompt/padding tokens, and keeps the reference separate from
the incoming model used for paired audits.

This condensed version of [TrainingSession.epoch](training.py) shows the SDK calls;
`module`, `reference` and the tokenized batch `tokens` are already prepared:

```python
import torch
from nvflare.app_opt.pt.trap_loss import PTTRAPLoss, causal_token_log_probs

penalty = PTTRAPLoss(weight=4.0, threshold=0.0)
ref, ref_mask = reference.score(
    tokens["input_ids"], tokens["labels"],
    attention_mask=tokens["attention_mask"], use_cache=False,
)
output = module(
    input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"], use_cache=False,
)
target, mask = causal_token_log_probs(output.logits, tokens["labels"])
assert torch.equal(mask, ref_mask)
loss = -target[mask].mean() + penalty(target, ref, mask)
loss.backward()
```

The example uses a hand-written PyTorch loop with Hugging Face models, not
`transformers.Trainer`. To adapt a Trainer workflow, override `Trainer.compute_loss`
to compute CE plus this penalty using the same completion mask, and return
`(loss, outputs)` when `return_outputs=True`. Keep the reference outside the
optimizer. Gradient accumulation needs consistent valid-token normalization for
**both** CE and TRAP; `PTTRAPLoss` accepts a `normalizer` for the accumulation
window. This is an adaptation outline, not a tested Trainer implementation.
The [Hello Hugging Face example](../../../examples/hello-world/hello-huggingface/README.md)
shows how to federate a Trainer with `flare.patch(trainer)`.

## Task and model roles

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
Membership attacks try to distinguish training records (members) from records the
model did not train on (nonmembers):

- **Likelihood attack:** score each record by its mean completion-token log
  probability under the target model.
- **TRA (Target Reference Advantage):** score the mean target-minus-reference
  token log probability. This asks how much better the target predicts the record
  than the frozen reference does.
- **nAUC:** `2 * abs(AUROC - 0.5)`, where 0 is chance and 1 is perfect separation
  in either direction. Lower is better. The CSV also keeps directional AUROC.
- **Paired input/output audit:** evaluate the incoming global model and outgoing
  client model on the same local cohort to measure the change during that task.

The full benchmark includes additional attacks, greedy secret recovery and
candidate exposure.

Three model states have different roles:

- **Target:** starts from `initial.pt`; clients receive full global state and keep
  their AdamW optimizer across rounds.
- **Frozen reference:** `prepare.py` fine-tunes a separate pretrained copy on the
  public reference data and selects it by validation CE. `FrozenReferenceScorer`
  freezes and scores it; the scorer itself does not train it.
- **Incoming audit baseline:** `AuditSnapshotFilter` copies the model received for
  the current task. The output filter compares the client's result with that
  same baseline and clears it. This is independent of the frozen reference.

## Files and workflow

```text
huggingface/
├── run.py                 # Safe entry point: execute the stages below
├── prepare.py             # Generate data, download model, train public reference
├── validate.py            # Independent numerical and paired-audit checks
├── job.py                 # Two-client Recipe; run simulator or export job
├── client.py              # FLARE Client API receive/train/send loop
├── training.py            # Persistent optimizer, TRAP loss, validation CE
├── workflow.py            # Select actual global weights by public validation CE
├── hf_model.py            # Model, tokenization, frozen scorer, local audit adapter
├── dossier_data.py        # Synthetic records, splits, extraction utility
├── check_coverage.py      # Scheduled report completeness
├── evaluate.py            # Selected global checkpoint: utility and final audit
├── compare.py             # Verify evidence; export aggregate CSV and figures
├── figures/               # Plot script and measured aggregate results
├── requirements.txt
└── SDK_VALIDATION.md       # Tested revisions, measurements and limitations
```

## Training and deployment details

Each round trains one local epoch. The reference and target allow up to 40 epochs
and stop after three validation epochs without improvement. The server evaluates
the actual global aggregate and selects by public validation CE; initialization
is eligible and final audits never select checkpoints. Short smokes truncate the
same fixed schedule. See [the precise training protocol](SDK_VALIDATION.md#training-protocol)
for optimizer, warmup and checkpoint details.

For standalone scripts, use the CUDA environment flags shown in the
[recovery example](#if-a-step-fails); `run.py` sets the fp32 flags for its children.
The runner locates its scripts itself. `job.py` also resolves the client script
relative to its own file, so it can be invoked by path from another directory.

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

## Expected outputs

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

## Measured H100 comparison

The validation-selected **global models** below were evaluated on one H100 NVL
on December 8, 2026. The default weights 0 and 4 were fixed before execution.
Weights **0.5, 1 and 2** were chosen after inspecting that pair, then trained from
the same initialization using the same reference, seed 29, cohorts and settings.
This five-weight comparison is exploratory evidence on previously inspected test
cohorts. It does not establish independent confirmation or a general optimum.
See the [tested revisions and validation scope](SDK_VALIDATION.md#tested-scope).

| TRAP weight | Field accuracy | Whole-record accuracy | Likelihood nAUC | TRA nAUC | Selected / completed epochs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 99.60% | 97.98% | 0.8200 | 0.6390 | 4 / 7 |
| 0.5 | 99.80% | 98.99% | 0.9790 | 0.8100 | 8 / 11 |
| 1 | 99.49% | 97.47% | 0.5190 | 0.3960 | 13 / 16 |
| 2 | 98.89% | 94.44% | 0.3160 | 0.1650 | 5 / 8 |
| 4 | 98.48% | 92.42% | 0.1550 | 0.0490 | 5 / 8 |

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

![Global accuracy and membership leakage versus TRAP weight](figures/audit-strength-lines.png)

[PDF](figures/audit-strength-lines.pdf) ·
[All aggregate rows, including directional AUROC and source revisions](figures/audit-example.csv) ·
[Client audit trajectories](figures/audit-progress.png) ·
[Trajectory PDF](figures/audit-progress.pdf) ·
[Validation and resource summary](figures/validation.json)

Both panels show the validation-selected **global models**. Markers show evaluated
weights at their numeric spacing; connecting lines are guides, not measurements
at intermediate weights. The accuracy axis is zoomed to show the utility cost.
The [validation summary](figures/validation.json) binds the figures to the accepted
CSV, tested revisions and verification evidence.

The default 0/4 workflow, including reference preparation and final evaluations,
took **6.8 minutes**. The three additional workflows took **9.9 minutes** with
prepared assets. Sampled whole-device memory peaked at **30,464 MiB**.
See [resource measurements and their scope](SDK_VALIDATION.md#environment-and-resource-budget).

## Compare additional weights

Run any finite, nonnegative weights from one checkout without editing scripts:

```bash
# Reproduce the five measured settings with fresh assets and training.
python run.py --output /tmp/trap-hf-five-1 --weights 0 0.5 1 2 4

# Or explore an unmeasured weight; this creates a separate comparison.
python run.py --output /tmp/trap-hf-custom-1 --weights 0 1.5 4
```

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

## Integrating the audit tools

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

## Adapt to your task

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

The walkthrough code uses the repository’s Apache-2.0 license. See the
[Pythia model card](https://huggingface.co/EleutherAI/pythia-70m-deduped) for
model licensing and pretraining provenance. The generated dossiers are fictional.
