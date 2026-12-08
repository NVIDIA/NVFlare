# Hugging Face TRAP and audit workflow

This bounded research example uses the **NVFlare SDK classes** with
Pythia-70M, complete model exchange, two clients, and 20 FedAvg rounds on one CUDA
GPU. The default walkthrough prepares one public reference and compares CE-only
training (TRAP weight 0), a soft penalty (weight 0.5), and a stronger penalty
(weight 2). It audits every client result and each final global checkpoint, then
plots membership scores, task fit and the audit progression over training.
Use two rounds for a quick wiring smoke. This is an illustrative development
example, not a privacy guarantee or production certification. TRAP has no DP guarantee.

## Models and reference preparation

Three model states have different roles:

| State | How it is created and used |
| --- | --- |
| Target model | Starts from the pretrained `initial.pt`, receives the global model each round, and trains locally with CE alone or CE + TRAP. The Client API sends its full state back for FedAvg aggregation. |
| Frozen reference | [prepare.py](prepare.py) fine-tunes a separate copy on 32 disjoint public synthetic records using ordinary completion CE for 16 AdamW steps, then saves `reference.pt`. `FrozenReferenceScorer` freezes and scores this model; it does not train it. The reference stays fixed across rounds and is never aggregated. |
| Incoming audit baseline | `AuditSnapshotFilter` copies the global model received for the current task. The output filter uses it to compare the client's result with that same incoming model, then clears the snapshot. It is not the frozen reference. |

Preparation saves `initial.pt` **before** reference fine-tuning, so the federated
target does not start from the reference-trained weights. The application owns
reference preparation and cohort selection; the SDK supplies scoring, the penalty
and audit/reporting interfaces.

## Run

Use Python 3.12 and a CUDA-capable NVIDIA GPU. Check the
[measured resource budgets](SDK_VALIDATION.md#measured-resource-envelope) before
running; the historical hardware measurements are not minimum-memory guarantees.
From the repository root:

```bash
cd research/memorization-reduction/huggingface
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
# Choose a new absolute directory for every run. Commands reject existing outputs.
RUN=/tmp/trap-hf-run-1
ROUNDS=20  # Set to 2 for a short smoke run of all three configurations.
python prepare.py --assets "$RUN/assets"
python validate.py --assets "$RUN/assets" --output "$RUN/parity"
for variant in without-trap with-trap strong-trap; do
  case "$variant" in
    without-trap) weight=0 ;;
    with-trap) weight=0.5 ;;
    strong-trap) weight=2 ;;
  esac
  CASE="$RUN/$variant"
  python job.py --assets "$RUN/assets" --output "$CASE/federation" --trap-weight "$weight" --rounds "$ROUNDS" || exit 1
  python check_coverage.py "$CASE/federation/simulation" --rounds "$ROUNDS" || exit 1
  # Use the last global checkpoint, not a model selected using final audit scores.
  CHECKPOINT="$CASE/federation/simulation/memorization-hf/server/simulate_job/app_server/FL_global_model.pt"
  python evaluate.py --assets "$RUN/assets" --checkpoint "$CHECKPOINT" --output "$CASE/final" --rounds "$ROUNDS" || exit 1
done
python compare.py --runs "$RUN" --output "$RUN/comparison"
```

Preparation automatically downloads the model and tokenizer from Hugging Face,
using the revision pinned in [hf_model.py](hf_model.py) for reproducibility.
Subsequent steps load local assets.
`manifest.json` records file hashes and reference training resources. The example
uses fp32, eager attention, no KV cache, no TF32, batch size 2, a 128-token limit,
AdamW at 5e-5 with gradient-norm clipping at 1.0, and TRAP weights 0, 0.5 and 2 with
threshold 0. Reference training uses 16 steps; each client uses eight steps per
round. These fixed choices demonstrate the API; they are not tuned recommendations.
Validation uses predeclared numerical tolerances.

All three runs start from the same initial weights with seed 17, share the reference
and cohorts, and use identical training and audit schedules. Reference scoring
stays enabled in all training runs to isolate the penalty-weight change; this
comparison does not measure the runtime savings of removing reference scoring.
Each run records its settings and input/source hashes in `federation/run-config.json`.
The comparison step checks these identities, client coverage and final checkpoint
hashes before producing the CSV and figure. Only aggregate results are exported.
`job.py` runs one configuration at a time (default weight 0.5 and 20 rounds);
the loop above runs all three. `--rounds` must agree across training, coverage and
final evaluation. `compare.py` reads the recorded settings and rejects unmatched runs.

Why compare these weights? For a token whose log probability exceeds the reference,
its contribution before averaging is `-logp + weight * (logp - reference_logp)`,
with slope `weight - 1`. Weight 0.5 still rewards increasing it, at a reduced rate;
weight 2 penalizes further
increases. The three fixed settings distinguish longer training from a stronger
penalty. They are a teaching demonstration, not optimized recommendations.

`job.py --assets ... --output <fresh-path> --export --export-dir <job-directory>`
exports the same recipe; add `--trap-weight 0` to export the CE-only configuration.
For a real deployment, provision the reference/tokenizer assets and cohort files locally at each site, adjust their configured paths, and
provide a site-local writable measurements directory. The simulation's common
filesystem and fictional data are conveniences, not a data-sharing architecture.
The server needs architecture/initial weights; it need not receive private cohorts
or the local frozen reference. Do not deploy the shared synthetic bundle as a
pattern for collecting private patient/user data centrally.

## Expected outputs

After all commands succeed, the fresh `$RUN` directory contains the shared assets
and parity results, three independent run directories (`without-trap/`, `with-trap/` and
`strong-trap/`), and `comparison/`. In the table, `$CASE` refers to one run directory.

| Step | Artifact | What to check |
| --- | --- | --- |
| Reference preparation | `$RUN/assets/manifest.json`, `initial.pt`, `reference.pt`, `cohorts.json` and `base/` | The manifest records the pinned model revision, asset hashes and reference-training resources. |
| Numerical validation | `$RUN/parity/parity.json` | `passed` and `difference_parity` are `true`; errors, tolerances and phase resources are recorded. |
| Federated training and client audits | `$CASE/federation/simulation/memorization-hf/site-*/simulate_job/memorization_audits/*.json` | 40 `completed` reports: sites `site-1` and `site-2`, rounds `0` through `19`. Each has model/baseline fingerprints and 8 members/8 nonmembers for both `likelihood` and `tra`. |
| Training measurements | `$CASE/federation/measurements/site-*-round-*.json` | 40 files record training-phase elapsed time, CUDA allocator peaks and process-lifetime host RSS. Audit resources are in the audit reports. |
| Per-run configuration | `$CASE/federation/run-config.json` | TRAP weight, seed, round count and shared asset/source hashes. |
| Last global checkpoint | `$CASE/federation/simulation/memorization-hf/server/simulate_job/app_server/FL_global_model.pt` | `FL_global_model.pt` is the checkpoint passed to final evaluation. |
| Final global audit | `$CASE/final/final-evaluation/memorization_audits/*.json` | One `completed` report with `stage="global_model"`, `cohort="final"`, the checkpoint SHA-256, and 16 members/16 nonmembers for both attacks. `evaluate.py` prints its path. |

The default comparison produces **120 client reports and three final global
reports**. The comparison step writes `$RUN/comparison/audit-example.csv` (all 123
reports), `audit-example.png` (the final global audits) and `audit-progress.png`
(both clients’ individual audits each round), and prints all three final rows.
With `ROUNDS=2`, expect four client reports per configuration and 15 CSV rows total.

The measured 20-round walkthrough took **25.8 minutes** on one H100,
including environment setup, tests, shared preparation, parity checks, all three
runs, final audits, comparison and exports, with cached downloads. The three
simulations took 428.9 s, 488.8 s, 457.4 s,
respectively. Sampled whole-device memory peaked at **6,264 MiB**;
see the [resource measurements](SDK_VALIDATION.md#twenty-round-readme-walkthrough-on-h100-december-7-2026)
for scope and phase details. Other hardware and cold downloads can take longer.

The coverage command prints this summary and exits with code 0 for a complete
client-audit run, once per configuration:

```json
{
  "complete": true,
  "expected": 40,
  "reports": 40,
  "problems": []
}
```

Run it against `$CASE/federation/simulation` as shown above, so the separate parity
and final-evaluation reports are not included. Coverage checks the client reports;
the final global audit is a separate step. A successful training run or a saved
checkpoint alone does not establish audit coverage. These success checks establish
that measurements completed, not that leakage is acceptably low.

### Reading the matched comparison

Measured on one H100 NVL at [`9020b72f8`](https://github.com/holgerroth/NVFlare/commit/9020b72f8b230294bbc630cd495c1ec3ac4a8432),
with all 120 client audits and three final audits completed. See the
[validation receipt](figures/audit-example-validation.json) and
[all 123 aggregate rows](figures/audit-example.csv).

| Final global audit | Without TRAP (0) | TRAP 0.5 | TRAP 2 |
| --- | ---: | ---: | ---: |
| Likelihood AUROC | 0.996094 | 1.000000 | 0.523438 |
| TRA AUROC | 0.996094 | 1.000000 | 0.546875 |
| Completion CE | 9.6080 | 9.1165 | 6.4495 |
| Completion token accuracy | 40.49% (66/163) | 38.04% (62/163) | 9.20% (15/163) |

Longer training makes the contrast clear: CE-only and weight 0.5 produce almost
perfect final membership separation. Weight 2 brings both final attacks close to
chance, but sharply reduces code-prediction accuracy. CE improves on the combined
member/nonmember cohort, so CE and token accuracy tell different parts of the story.
This demonstrates the penalty's effect and its cost, not a utility-preserving win.

![Final global membership and task-fit comparison for three TRAP weights](figures/audit-example.png)

The final figure compares all three global models on the same final cohort:
16 training members and 16 nonmembers. It shows likelihood and
target-minus-reference advantage (TRA) membership AUROC alongside completion CE
and token accuracy. An AUROC of 0.5 is chance; either extreme indicates stronger
separation. Values below 0.5 can be exploited by reversing the attack direction, so a lower directional
AUROC alone need not mean less leakage. Lower CE and higher token accuracy indicate
better performance on this synthetic completion task.

![Individual client audits over 20 rounds for three TRAP weights](figures/audit-progress.png)

The progression figure shows each client separately at every round. It does not
pool attack scores or show confidence intervals.
Local and final audit records differ, so they are shown separately. The individual
client results remain in the CSV.

The weight-2 client TRA curves often fall **below** 0.5, sometimes near zero.
Reversing that attack direction still separates members from nonmembers. The
near-chance final global result therefore does not establish that intermediate
client updates are safe to disclose; both audit stages matter.

These fictional random access codes deliberately expose memorization: predicting
a training code better can itself mean memorizing it. This starter does not model
a useful generalizable task with a separate sensitive identifier. Read any reduction
in membership signals alongside the task-fit cost. Larger utility-preserving
comparisons are in the [benchmark report](../TRAP_DP_RESULTS.md).

The earlier [two-round figure](figures/smoke-2round/audit-example.png),
[aggregate rows](figures/smoke-2round/audit-example.csv) and
[receipt](figures/smoke-2round/audit-example-validation.json) remain available.
That comparison of weights 0 and 0.5 showed no clear privacy/utility benefit.
The longer demonstration uses the same synthetic cohorts, so it is a development
example, not an independent confirmation on fresh data. Its horizon and all three
weights were fixed before running; no favorable checkpoint is selected afterward.

The [plotting script](figures/plot_audit_example.py) regenerates the figures from
the aggregate CSV. Each row retains the source report's SHA-256, and final rows
also retain the evaluated checkpoint hash.

## Task, cohorts, and attack adapter

The task completes the access code in a fictional dossier. All records are generated
locally from fixed identifiers; no real personal data are used. All cohorts use
the same prompt format and hashed display identifiers: split/site labels appear
only in cohort metadata, never in the text scored by the attacks. `make_cohorts()` in
`hf_model.py` makes 32 public-reference records and 16 validation records disjoint
from both sites' training records. Each site trains on 16 records. Local audits
use eight training members and eight disjoint nonmembers. Final evaluation uses
the other eight members per site and 16 new nonmembers, never used for local audits
or checkpoint selection. Membership in a model's training cohort is intentional;
reference/nonmember overlap is not. Unknown pretraining exposure cannot be excluded.

Prompt and completion are tokenized separately and concatenated. Labels mask the
prompt and padding with `-100`; the SDK shifts them once. Overlong/empty examples
fail rather than silently changing the cohort. For your task, replace this explicit
construction and keep the exact tokenizer, prompt formatting, truncation policy,
cohort membership, and record order consistent across target and reference scoring.

`DossierAuditor` implements likelihood and target-minus-reference advantage (TRA)
attacks: mean completion log probability, and mean target-minus-reference token
log probability. Higher means more member-like. The SDK computes directional
AUROC and nAUC, plus paired before/after score-change AUROC/nAUC. The report also
includes completion CE, token accuracy and counts. Individual scores exist only
inside the adapter; only aggregates are reported. This does **not** implement
extraction, exposure or every attack from the larger benchmark. Applications must
choose attacks and cohort sizes for their threat model. Tiny-sample nAUC is noisy
and is not an approval threshold.

`evaluate.py` uses the same adapter/reporter on the explicit final global checkpoint,
with `stage="global_model"`, its file SHA-256 and the separate final cohorts.
It fails if evaluation/report persistence fails. Local client audits alone cannot
establish final global-model coverage.

The recipe installs `AuditSnapshotFilter()` on input and
`MemorizationAuditFilter(auditor=DossierAuditor(assets))` on output. The auditor is
exported/reloaded as a nested constructor argument and does not receive component
events. The baseline copy lives in a private Python attribute on the original task
`FLContext`, outside its serialized properties, and is removed on every output
path. Both filters must use that same context object in the parent client process.
The snapshot stays on the original context through cloning and serialization.
If an executor exits before output filtering, the original task context retains the copy until it
is released. Missing baselines are reported as unsupported.

## Complete state and adapter-only updates

`PTMemorizationAuditor` requires **all keys and shapes in the evaluation module's
`state_dict()`**, including persistent buffers, not just trainable parameters.
Full updates load strictly. Differences require every key and a matching full
baseline for the same task round. This example exchanges full Pythia state.

LoRA/PEFT adapter-only updates do not satisfy that contract and report `unsupported`.
The [PEFT checkpoint format](https://huggingface.co/docs/peft/developer_guides/checkpoint)
stores adapter parameters separately from the original base model.
They are not automatically merged. An application supporting adapter-only exchange
must reconstruct a separate evaluation model from the exact immutable base,
architecture, adapters and buffers, with matching baseline/candidate identities,
and provide its own `MemorizationAuditor` implementation (or explicitly produce
complete state for the supplied adapter). Never treat an adapter dictionary as a
complete model or silently fill missing values from an unrelated checkpoint.

## Adapt to your task

Start with the unchanged walkthrough and check its outputs before replacing the
synthetic task. The application-specific pieces are:

| What to change | Where to change it |
| --- | --- |
| Model and tokenizer | `MODEL_ID`, `REVISION`, `CausalLM`, `tokenizer_for()` and `batch()` in [hf_model.py](hf_model.py), plus model loading in [prepare.py](prepare.py). Keep target/reference tokenization and completion masking aligned. |
| Reference data and training | The reference cohort in `make_cohorts()` in [hf_model.py](hf_model.py) and the CE training loop in [prepare.py](prepare.py). Use suitable same-task data disjoint from protected training records and retain its provenance. |
| Training, validation and audit cohorts | `make_cohorts()` in [hf_model.py](hf_model.py). Define members from training data, disjoint nonmembers, and reserved final cohorts that do not select checkpoints or settings. |
| Local training and TRAP strength | [client.py](client.py): optimizer, local updates and `PTTRAPLoss`; `job.py --trap-weight` selects the weight and `--rounds` selects the horizon. Client count also affects [job.py](job.py) and the constants in [hf_model.py](hf_model.py). |
| Attack definitions and audit metrics | `DossierAuditor.evaluate()` in [hf_model.py](hf_model.py). Return task-appropriate member/nonmember scores and metrics; the SDK handles reconstruction and paired aggregates. |
| Audit cadence and coverage | Set matching `start_round`/`frequency` on both filters in [job.py](job.py), and update the expected sites, rounds and cohort counts in [check_coverage.py](check_coverage.py). |
| Final checkpoint evaluation | [evaluate.py](evaluate.py): pass the explicit checkpoint and adapt the final cohort and round metadata to the workflow. Keep this evaluation separate from local client audits and checkpoint selection. |

Regenerate assets in a fresh directory after changing the model, tokenizer,
reference or cohorts. Adapt the independent calculations in [validate.py](validate.py)
to check the new task before interpreting its audit metrics. For adapter-only
exchange, follow the [complete-state contract](#complete-state-and-adapter-only-updates)
above rather than passing an adapter dictionary to the supplied auditor.

## Resource budgets and visibility

See [SDK GPU validation and operating limits](SDK_VALIDATION.md) for measured scope.
Plan for the trainer, frozen reference, incoming baseline copy, materialized outgoing
state, reconstructed evaluation model, temporary loading/hashing copies, activations,
logits, gradients, optimizer state and allocator reservations. State size alone is
not a peak-memory estimate. Increasing sequence length/vocabulary/batch size can
dominate the logits budget; multiple concurrent clients multiply process costs.

The scripts emit phase wall time and CUDA allocator allocated/reserved peaks.
Host RSS is explicitly a **process-lifetime** high-water mark. Measurements include
synchronization at phase boundaries; they do not measure whole-node power, total
GPU use, or isolate all shared runtime overhead. Budget headroom and measure your
actual model, optimizer, precision, client concurrency and audit cadence before use.
This example audits every round. For sparse audits, set matching `start_round` and
`frequency` on both `AuditSnapshotFilter` and `MemorizationAuditFilter`; the input
filter then skips the baseline copy on unaudited rounds. The HF adapter loads its
reference once inside the auditor's RNG-isolated evaluation and reuses it for the
candidate and baseline phases. It releases the reference at audit exit, including
failures; budget its residency across both phases. The
[example results](#reading-the-matched-comparison) above include a later H100 run
of this workflow.

The auditor's 120-second deadline is cooperative. The SDK checks between audit
phases and this adapter checks between batches; model construction, fingerprinting
or a CUDA operation already in progress can exceed it. `validate.py` deliberately requests a tiny budget and records observed
latency to demonstrate that limitation. A deployment needing a hard limit needs an
external worker/process supervisor and resource controls, with explicit cleanup.

`check_coverage.py` requires exactly one completed report for every expected
(site, round), both attack cohorts of the expected size, and model/baseline identities.
Missing, duplicate, failed, skipped and unsupported reports make it exit nonzero.
It checks the every-round schedule here; deployments with sparse schedules must
generate their expected identities from their task schedule, and separately track
intentionally skipped tasks. Run it after tasks finish (or on a declared observation
window); an in-progress report is not a terminal missing-audit diagnosis.

Monitor report statuses, missing expected reports, cohort counts, reference/model
identities, audit elapsed time, memory headroom, and reporter errors in client logs.
A report file can be absent when writing fails; scalar analytics only emit for
completed audits, so a dashboard of successful metrics alone cannot show coverage.
Keep aggregate reports and fingerprints access-controlled too. This sample checker
is an operator signal after execution, **not release enforcement**: the SDK audit
filter reports failures and still transmits the update. Sites requiring approval
before transmission or model release need a separate fail-closed enforcement step
that checks coverage, provenance and policy before authorizing release. Neither
TRAP nor this example installs such a gate.
