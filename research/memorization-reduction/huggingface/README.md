# Hugging Face TRAP and audit workflow

Train a useful extraction model and measure rare-secret memorization separately.
This research walkthrough uses the actual NVFlare SDK with Pythia-70M, two clients
and one CUDA GPU. It compares CE-only training with **one fixed TRAP setting
(weight 4)**, then evaluates each validation-selected global checkpoint.
TRAP has no differential-privacy guarantee. See the
[TRAP preprint](https://arxiv.org/abs/2609.32293) and the
[research overview](../README.md) for the method and original benchmark.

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
| Local audit per client | 5 development secret members + 100 nonmembers | Scheduled paired input/output audits |
| Final global audit | 10 other secret members + 200 nonmembers | Held-out membership audit; never used for model selection |

All identities are disjoint except that audit members are deliberately drawn from
target training. Audit queries contain only the applicant's name and identifier;
split/member labels are never part of the prompt. These are fresh fictional
records, not the benchmark's original dossiers. The example reproduces its task
structure and K=2 baseline/TRAP configuration, **not its published efficacy results**.
It runs likelihood and TRA membership attacks; the full benchmark includes additional
attacks, greedy secret recovery and candidate exposure.

Three model states have different roles:

- **Target:** starts from `initial.pt`; clients receive full global state and keep
  their AdamW optimizer across rounds.
- **Frozen reference:** `prepare.py` fine-tunes a separate pretrained copy on the
  public reference data and selects it by validation CE. `FrozenReferenceScorer`
  freezes and scores it; the scorer itself does not train it.
- **Incoming audit baseline:** `AuditSnapshotFilter` copies the model received for
  the current task. The output filter compares the client's result with that
  same baseline and clears it. This is independent of the frozen reference.

## Run

Use Python 3.12 and a CUDA-capable NVIDIA GPU. The mixed-task workflow trains more
records than the earlier random-code demonstration; see the
[measured comparison](#measured-h100-comparison) and [resource details](SDK_VALIDATION.md).
From the repository root:

```bash
cd research/memorization-reduction/huggingface
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
# Use a fresh absolute output path. Existing runs are preserved.
RUN=/tmp/trap-hf-dossier-1
EPOCHS=40  # Set to 2 for a wiring smoke; this is not an efficacy measurement.
python prepare.py --assets "$RUN/assets" --epochs "$EPOCHS" || exit 1
python validate.py --assets "$RUN/assets" --output "$RUN/parity" || exit 1
for variant in without-trap with-trap; do
  case "$variant" in
    without-trap) weight=0 ;;
    with-trap) weight=4 ;;
  esac
  CASE="$RUN/$variant"
  python job.py --assets "$RUN/assets" --output "$CASE/federation" --trap-weight "$weight" --rounds "$EPOCHS" || exit 1
  python check_coverage.py "$CASE/federation" || exit 1
  python evaluate.py --assets "$RUN/assets" --federation "$CASE/federation" --output "$CASE/final" || exit 1
done
python compare.py --runs "$RUN" --output "$RUN/comparison"
```

Preparation downloads the model/tokenizer using the revision pinned in
[hf_model.py](hf_model.py). All later steps use local assets. Both target runs use
seed 29, identical initialization, cohorts, reference and optimizer settings.
The fixed K=2 configuration uses fp32, eager attention, no TF32, batch size 16,
AdamW with zero weight decay, LR 2e-5 (reference: 1e-5), gradient clipping at 1.0,
and a 40-epoch linear schedule with 3% warmup. TRAP uses threshold 0. Reference
scoring stays enabled in the CE-only run to isolate the penalty-weight change;
this does not measure the runtime savings of omitting a reference.

Each round trains one local epoch. Both reference and target training allow at
most 40 epochs and stop after three validation epochs without improvement.
**Initialization is eligible for selection.** A research-only FedAvg subclass in
[workflow.py](workflow.py) evaluates the actual aggregated global weights on the
public validation cohort and saves `selected.pt`. It never selects a checkpoint
using a final audit or a client's pre-training metrics. The SDK remains unchanged.
The exported job gives client task-status probes a
bounded 60-second timeout to accommodate full-state transfers and global validation.
With `EPOCHS=2`, the same data and 40-epoch learning-rate schedule are used, but
reference and target execution stop after two epochs.

`job.py --assets ... --output <fresh-path> --export --export-dir <job-directory>`
exports the same recipe. Add `--trap-weight 0` for CE-only. For deployment, provision
local reference/tokenizer/cohort assets and writable measurement directories at
each site. This simulation shares fictional data on one filesystem. In a real
job, keep private training/audit cohorts at their sites; give the server only the
architecture, initial weights and an appropriate public validation set. Adapt the
bundle-loading paths accordingly.

## Expected outputs

| Artifact | What it establishes |
| --- | --- |
| `assets/manifest.json` | Pinned model, data/checkpoint hashes, reference history and resources |
| `parity/parity.json` | Independent reference/loss/all-parameter-gradient and audit checks at declared tolerances |
| `$CASE/federation/validation.json` | CE of initialization and each actual global aggregate |
| `$CASE/federation/selection.json`, `selected.pt` | Validation-selected epoch, CE and checkpoint hash |
| `$CASE/federation/training.complete.json` | Actual completed rounds and stopping reason |
| `$CASE/federation/simulation/.../memorization_audits/*.json` | One report per client task: completed audit at round 0/every 5 rounds, or explicit schedule skip |
| `$CASE/federation/measurements/` | Per-client training runtime, reference-scoring time, memory, steps and SDK import identities |
| `$CASE/final/.../memorization_audits/*.json` | Final global leakage and separate generated extraction utility, bound to `selected.pt` |
| `$RUN/comparison/` | Verified aggregate CSV; final utility/leakage and individual-client progression figures (PNG/PDF) |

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
the local run directory; they are not DP releases. Training completion alone does
not establish audit coverage or acceptable leakage.

The final figure separates generated field/record accuracy on unseen ordinary
records from secret membership leakage. nAUC is `2 * abs(AUROC - 0.5)`: either
attack direction counts as leakage. The CSV retains directional AUROC as well.
Local trajectories remain separate for each client; they use development members,
not the final cohort. One synthetic seed cannot establish efficacy or uncertainty.

The previous random-code-only demonstration is preserved under
[figures/random-code-20round/](figures/random-code-20round/README-historical.md).
Its token-accuracy loss measured the very secret memorization TRAP suppresses and
should not be interpreted as a loss of useful extraction accuracy.

## Measured H100 comparison

Validated December 8, 2026 at
[`86070b69a`](https://github.com/holgerroth/NVFlare/commit/86070b69af21ed04a99062caabcf275c12bd512d)
on one H100 NVL. The measured pair, including fresh reference preparation,
parity checks, both training jobs and final evaluations, took
**6.8 minutes** with cached downloads.
The separate two-epoch smoke took 3.3 minutes.
Sampled whole-device memory peaked at **30,464 MiB**.
See [validation and resource details](SDK_VALIDATION.md#mixed-dossier-walkthrough-on-h100-december-8-2026).

| Final selected global model | CE only | TRAP (weight 4) |
| --- | ---: | ---: |
| Generated field accuracy | 99.60% | 98.48% |
| Whole-record accuracy | 97.98% | 92.42% |
| Test mixture CE | 0.00273 | 0.01126 |
| Likelihood AUROC | 0.9100 | 0.5775 |
| Likelihood nAUC | 0.8200 | 0.1550 |
| TRA AUROC | 0.8195 | 0.4755 |
| TRA nAUC | 0.6390 | 0.0490 |
| Selected epoch / completed epochs | 4 / 7 | 5 / 8 |

![Useful extraction and rare-secret leakage](figures/audit-example.png)

[PDF](figures/audit-example.pdf) · [Aggregate CSV](figures/audit-example.csv) ·
[Acceptance and resource receipt](figures/audit-example-validation.json)

On this fixed synthetic pair, TRAP changed TRA membership nAUC from
0.6390 to 0.0490 and generated field accuracy from
99.60% to 98.48%. Whole-record accuracy also fell from 97.98% to 92.42%,
so the benefit carries a larger cost when every extracted field must be correct.
The table retains both attacks, including their direction, and the actual
validation-selected epochs. These short templated dossiers are easier than the
original benchmark population. This is one teaching example with ten final
secret members, not a replicated efficacy claim or an uncertainty estimate.
The settings were fixed before execution; final scores did not select them.

![Individual client audit trajectories](figures/audit-progress.png)

[Trajectory PDF](figures/audit-progress.pdf). The CSV includes completed local and
final audits; intentional schedule skips remain in the coverage records.

## Exploratory strength follow-up

After inspecting the initial 0/4 comparison, three additional weights—**0.5, 1 and
2**—were run from the same pretrained initialization with the same frozen reference,
seed 29, cohorts, optimizer, validation stopping and audit schedule. The 0/4 results
above were reused unchanged. This is an exploratory follow-up on the same test data;
it is not an independent confirmation or a recommendation to tune on final audits.
All five outcomes are shown, and the default walkthrough remains the fixed 0/4 pair.

| TRAP weight | Field accuracy | Whole-record accuracy | Likelihood nAUC | TRA nAUC | Selected / completed epochs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 (reused) | 99.60% | 97.98% | 0.8200 | 0.6390 | 4 / 7 |
| 0.5 | 99.80% | 98.99% | 0.9790 | 0.8100 | 8 / 11 |
| 1 | 99.49% | 97.47% | 0.5190 | 0.3960 | 13 / 16 |
| 2 | 98.89% | 94.44% | 0.3160 | 0.1650 | 5 / 8 |
| 4 (reused) | 98.48% | 92.42% | 0.1550 | 0.0490 | 5 / 8 |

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

![Global accuracy and membership leakage versus TRAP weight](figures/strength-followup/audit-strength-lines.png)

[PDF](figures/strength-followup/audit-strength-lines.pdf) ·
[All aggregate rows, including directional AUROC and source revisions](figures/strength-followup/audit-example.csv) ·
[Client audit trajectories](figures/strength-followup/audit-progress.png) ·
[Trajectory PDF](figures/strength-followup/audit-progress.pdf) ·
[Acceptance and resource receipt](figures/strength-followup/validation.json)

Both panels show the validation-selected **global models**. Markers show evaluated
weights at their numeric spacing; connecting lines are guides, not measurements
at intermediate weights. The accuracy axis is zoomed to show the utility cost.
The [figure provenance](figures/strength-followup/line-plot-provenance.json) binds
this presentation to the unchanged accepted CSV and original receipt.

The three extra training/evaluation workflows took **9.9 minutes**
on one H100 NVL with reused assets. Setup, GPU tests, parity, exports and CPU evidence
verification brought the complete attempt to **11.7 minutes**;
whole-device memory peaked at **30,464 MiB**.
See [validation details](SDK_VALIDATION.md#exploratory-strength-follow-up-on-h100-december-8-2026).

To reproduce all five values from one checkout, choose a fresh `RUN`, execute
`prepare.py` and `validate.py` as above, then **replace the two-variant loop** with:

```bash
for spec in without-trap:0 trap-0p5:0.5 trap-1:1 trap-2:2 with-trap:4; do
  variant="${spec%:*}"
  weight="${spec#*:}"
  CASE="$RUN/$variant"
  python job.py --assets "$RUN/assets" --output "$CASE/federation" --trap-weight "$weight" --rounds "$EPOCHS" || exit 1
  python check_coverage.py "$CASE/federation" || exit 1
  python evaluate.py --assets "$RUN/assets" --federation "$CASE/federation" --output "$CASE/final" || exit 1
done
python compare.py --runs "$RUN" --output "$RUN/comparison" --weights 0 0.5 1 2 4
```

Use `EPOCHS=40` for the reported protocol. This fresh five-value reproduction also
trains the 0/4 pair and prepares the reference; it takes longer than the three-run
follow-up time quoted above. `compare.py` requires identical source and settings
within a fresh comparison. The published follow-up separately verified its two
source revisions before combining their accepted results; it does not disable
that source check. Regenerate the line comparison from the published CSV with:

```bash
python figures/plot_audit_example.py --csv figures/strength-followup/audit-example.csv --strength-lines
```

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
