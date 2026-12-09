# Hugging Face TRAP and audit workflow

**TRAP (Target Reference Advantage Penalty)** adds a training penalty when a model
predicts a token more confidently than a frozen reference model. This walkthrough
trains Pythia-70M with two federated clients, compares ordinary cross-entropy (CE)
with TRAP weight 4, and audits the selected global models.
TRAP has no differential-privacy guarantee. See the
[TRAP preprint](https://arxiv.org/abs/2609.32293) and [research overview](../README.md).

## Before you start

- **Python 3.12 and CUDA:** both clients share one visible GPU. Select it with
  `CUDA_VISIBLE_DEVICES`; scripts use logical `cuda:0`. This walkthrough has no
  CPU mode; the [tiny CPU example](../README.md#minimal-smoke-example) checks wiring.
- **Budget:** the measured H100 NVL 0/4 workflow took **6.8 minutes**. Allow extra
  time for installation/downloads. The five-weight validation peaked at **30,464 MiB** of device
  memory. **Fit on 16/24 GB cards is unverified.** Allow memory headroom; these are
  observations, not minimum requirements. [Measurement scope](SDK_VALIDATION.md#environment-and-resource-budget).
- **Reference data:** fictional records are generated for you. For your own task,
  reference training needs authorized, task-matched public data disjoint from
  private target training and evaluation cohorts, with a compatible model/tokenizer.
- **Full model state:** this example fine-tunes and exchanges the whole model.
  Its audit adapter does **not** support adapter-only LoRA/PEFT updates; those need
  reconstruction with the matching base model. It uses a hand-written loop;
  [Trainer adaptation](SDK_VALIDATION.md#using-hugging-face-trainer) is an untested outline.

## Run

From the repository root:

```bash
cd research/memorization-reduction/huggingface
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the default 0/4 comparison in a **new output directory**:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --output /tmp/trap-hf-dossier-1
```

Or start with a two-epoch wiring smoke:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --output /tmp/trap-hf-smoke-1 --epochs 2
```

[run.py](run.py) prepares the reference, checks numerical parity, trains and audits
each variant, checks coverage, evaluates selected global checkpoints and draws
comparison figures. It sets the fp32 CUDA flags for its children. A failing step
stops the runner and preserves files; your shell and venv stay open.

Each round trains one local epoch. The full run has a 40-epoch ceiling and stops
after three validation epochs without improvement. Public validation CE selects
the global checkpoint; initialization is eligible. A smoke truncates the same
schedule. [Exact training protocol](SDK_VALIDATION.md#training-protocol).

## What success looks like

For a two-epoch smoke, each variant's coverage check should report:

```json
{"complete": true, "expected": 4, "reports": 4, "problems": []}
```

That means two completed client audits and two intentional schedule skips per
variant. Each also gets one final global audit. Comparison prints JSON containing
`"accepted": true` and the final results, followed by:

```text
Walkthrough complete. Results: /tmp/trap-hf-smoke-1/comparison
```

A smoke checks the integration, **not whether TRAP improves privacy or accuracy**.
The published results below are observations, not exact-output tests: hardware,
dependency and source differences can change numbers.

## Expected outputs

Under the directory passed to `--output`:

| Open | What you get |
| --- | --- |
| `comparison/audit-example.png` / `.pdf` | Selected global-model accuracy and leakage versus TRAP weight |
| `comparison/audit-progress.png` / `.pdf` | Separate client audit trajectories |
| `comparison/audit-example.csv` | Aggregate results, selected epochs and report/checkpoint identities |
| `<variant>/federation/selected.pt`, `selection.json` | Selected global weights, epoch and validation CE |
| `<variant>/federation/simulation/.../memorization_audits/` | Client audit reports; final reports are under `<variant>/final/` |

See the [full artifact inventory and coverage rules](SDK_VALIDATION.md#artifacts-and-evidence)
for raw evidence, standard persistor checkpoints and acceptance checks.

## If a step fails

Keep the failed directory, inspect the reported error and simulator logs, and
confirm the job's processes have stopped. Retry with a fresh `--output` path;
there is no automatic checkpoint resume. If only final evaluation failed, you
can reuse completed training: follow the [standalone recovery steps](SDK_VALIDATION.md#failure-recovery-and-standalone-commands).

## Task and model roles

The task separates useful extraction from secret memorization: 99% of training
records ask for five fields visible in the prompt; 1% ask for a random secret
absent from it. There are 2,000 training records split across two clients (K=2).
The [cohort details](SDK_VALIDATION.md#cohorts-and-result-interpretation) explain the
reference, validation, test and audit splits. This follows the benchmark's task
structure using fresh fictional data; it does not reproduce its efficacy results.

- **Target:** the model being fine-tuned; clients receive global weights and keep
  their AdamW optimizer across rounds.
- **Frozen reference:** a separate copy trained on public data by `prepare.py`.
  `FrozenReferenceScorer` freezes and scores it; the scorer does not train it.
- **Audit baseline:** the incoming global model for the current client task,
  compared with the outgoing model on the same local cohort. It is not the reference.

## How TRAP enters the training loop

For valid completion tokens, with prompt/padding tokens masked:

```text
loss = CE + weight × mean_valid(max(0, log p_target(token) - log p_reference(token) - threshold))
```

The reference receives no gradients. Weight 0 gives CE-only training; larger
weights penalize positive advantage more strongly. This example uses threshold 0.
The condensed [training loop](training.py) below assumes `module`, `reference`
and tokenized `tokens` are prepared:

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

## Measured H100 comparison

These validation-selected **global models** were evaluated on one H100 NVL on
December 8, 2026, using seed 29 and the same initialization, reference and cohorts.
Weights 0/4 were fixed before execution; 0.5/1/2 were added after inspecting that
pair. This is exploratory single-seed evidence on previously inspected cohorts,
not independent confirmation or a general optimum. [Tested revisions and scope](SDK_VALIDATION.md#tested-scope).

Membership attacks distinguish training records from nonmembers. **Likelihood**
uses mean target completion-token log probability; **TRA (Target Reference Advantage)**
uses mean target-minus-reference log probability. **nAUC** is `2 * abs(AUROC - 0.5)`:
0 is chance and 1 is perfect separation in either direction; lower is better.

| TRAP weight | Field accuracy | Whole-record accuracy | Likelihood nAUC | TRA nAUC | Selected / completed epochs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 99.60% | 97.98% | 0.8200 | 0.6390 | 4 / 7 |
| 0.5 | 99.80% | 98.99% | 0.9790 | 0.8100 | 8 / 11 |
| 1 | 99.49% | 97.47% | 0.5190 | 0.3960 | 13 / 16 |
| 2 | 98.89% | 94.44% | 0.3160 | 0.1650 | 5 / 8 |
| 4 | 98.48% | 92.42% | 0.1550 | 0.0490 | 5 / 8 |

Weight 1 reduced both leakage measures with a small extraction-accuracy cost;
2 and 4 reduced leakage further at a larger cost. **Weight 0.5 increased leakage**
despite slightly better accuracy. Selected training durations also differ, so
these results do not isolate the cause or identify a universally useful weight.

![Global accuracy and membership leakage versus TRAP weight](figures/audit-strength-lines.png)

Global checkpoints: accuracy uses 198 unseen extraction dossiers; leakage uses
10 secret members and 200 nonmembers. The accuracy axis is zoomed. Lines connect
observations; intermediate weights were not evaluated.
[Global PDF](figures/audit-strength-lines.pdf) · [All aggregate rows](figures/audit-example.csv)

![Individual client membership-leakage trajectories](figures/audit-progress.png)

Audits run after completed rounds **1, 6, 11, ...**, not every round. Early stopping
ends training after three epochs without improved validation CE, so curves have
different lengths. The last scheduled audit can precede training's end: weights
2 and 4 trained for eight rounds but were last audited at round 6. All recorded
client audit points are shown; lines only connect those measurements.

Each client has only five development members and 100 nonmembers, so these curves
are noisy diagnostics. Their first point is after one local epoch, not shared
initialization. Final global audits use separate members.
[Client PDF](figures/audit-progress.pdf) · [Provenance and resource summary](figures/validation.json)

## Compare additional weights

Start with the default 0/4 pair to see the workflow. For later exploration, weight
1 was a milder tradeoff in this example; evaluate utility and leakage on your own
held-out cohorts rather than treating it as a universal recommendation.
Reproduce all five measured settings with:

```bash
python run.py --output /tmp/trap-hf-five-1 --weights 0 0.5 1 2 4
```

Any finite, nonnegative weights are accepted, for example `--weights 0 1.5 4`.
The runner creates the directory names required by comparison and draws plots
from your results. [Manual comparisons and plot regeneration](SDK_VALIDATION.md#comparing-and-redrawing-results).

## Integrating the audit tools

`AuditSnapshotFilter` captures the incoming model; `MemorizationAuditFilter`
audits the outgoing model against it at round zero/every five rounds. The filters
must share the same task context in one process. Missing coverage is not zero
leakage. Audits are **report-only**: they do not block transmission or authorize
release. [Filter wiring and operating limits](SDK_VALIDATION.md#audit-integration-contract).

## Files and workflow

```text
huggingface/
├── run.py                 # Run every stage
├── prepare.py             # Generate data and train the public reference
├── validate.py            # Check numerical parity and paired auditing
├── job.py                 # Build, simulate or export the Recipe
├── client.py              # Receive/train/send with the FLARE Client API
├── training.py            # Persistent optimizer and TRAP objective
├── workflow.py            # Select the actual global model by validation CE
├── hf_model.py            # Model, tokenizer, reference scorer and auditor
├── dossier_data.py        # Synthetic records, cohorts and utility metrics
├── check_coverage.py       # Check scheduled reports
├── evaluate.py            # Evaluate the selected global checkpoint
├── compare.py             # Verify results and draw comparisons
├── figures/               # Plot script and published aggregate results
├── requirements.txt
└── SDK_VALIDATION.md       # Evidence, operating limits and advanced usage
```

## Adapt to your task

Start with `dossier_data.py` for records/cohorts, `hf_model.py` for model/scoring,
`training.py` for the objective and `workflow.py` for global selection. Keep final
audit data out of checkpoint selection. The [customization map and Trainer outline](SDK_VALIDATION.md#adapting-the-workflow)
describe the remaining integration work; no tested Trainer/PEFT path is provided here.

## Export and deployment paths

```bash
python job.py --assets /tmp/trap-hf-dossier-1/assets --output /tmp/trap-hf-export-1 \
  --export --export-dir /tmp/trap-hf-job-1
```

Export bundles code, **not assets or portable data/output paths**. Provision or
change those paths at the executing sites/server before deployment, and keep
private cohorts at their sites. [Deployment path mapping](SDK_VALIDATION.md#export-and-deployment-paths).

The code uses the repository's Apache-2.0 license. See the
[Pythia model card](https://huggingface.co/EleutherAI/pythia-70m-deduped) for model
licensing and pretraining provenance. The dossiers are fictional.
