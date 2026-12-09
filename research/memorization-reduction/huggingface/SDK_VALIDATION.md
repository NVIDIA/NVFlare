# SDK GPU validation and operating limits

The [GB300 SDK validation report](../SDK_VALIDATION_GB300.md) covers the current
nested-auditor API and context-attribute baseline. It includes 24 fresh, prespecified
training-and-evaluation workflows at
[`6270840c1`](https://github.com/holgerroth/NVFlare/commit/6270840c1d32510b22eb91a8a848bfb87246468d)
and a separate complete GPU/Hugging Face probe of the inference-mask fix at
[`28c5defc4`](https://github.com/holgerroth/NVFlare/commit/28c5defc4433d5ed8cf7c7dc47828d722230eed9).
Both GPU probes reran fresh reference preparation, numerical parity, real two-client
training, expected audit coverage, job export and final global-checkpoint auditing.
The 24-workflow matrix was not replayed or relabeled as the later revision.

**The November H100 measurements remain historical**, validated November 6, 2026 at
[`778d632e35bd46c8b40a928837d43a55d0931373`](https://github.com/holgerroth/NVFlare/commit/778d632e35bd46c8b40a928837d43a55d0931373).
Their [machine-readable results, source hashes and artifact hashes](validation-h100.json)
are unchanged. That run used the former snapshot store and direct auditor calls;
its timings and memory figures do not measure the later API. Current `validate.py`
uses the public input/output filters and includes reporting in its full-audit measurement.
Use the GB300 report and the December walkthrough sections below for the newer
implementation's evidence and resource scope.

The historical [525-fit efficacy benchmark](../TRAP_DP_RESULTS.md) used the research
implementation preceding the SDK refactor. The newer fixed subset is a validation
of selected settings, not another search. None of these studies establishes general
production readiness. The context serialization regression verifies that the
snapshot stays on the original task context. The simulator and GPU/Hugging Face
workflows exercise ClientRunner baseline pairing.

## Exploratory strength follow-up on H100 (December 8, 2026)

The additional weights **0.5, 1 and 2** were tested at
[`e1506caf4`](https://github.com/holgerroth/NVFlare/commit/e1506caf4720e872dd3fc4b778c6c0cac08ed5f7).
They were chosen after the initial mixed-task 0/4 result was inspected, using the
same seed and cohorts. Every additional outcome is retained in the
[comparison](README.md#exploratory-strength-follow-up). This is development evidence
on previously inspected test data, not a new confirmatory benchmark.

The original 0/4 models, results, reference and all prepared assets were mounted
read-only. No original model or reference was retrained. The prior acceptance
receipt and file hashes were checked before execution and again at acceptance.
Training, data generation, reference scoring, auditing, global validation/selection
and final evaluation modules are byte-identical to `86070b69a`. The only changes
to `client.py` and `job.py` allow the extra CLI values; their ASTs match after
removing precisely that parser-choice change. Comparison retains every original
assertion and metric calculation, adding an explicit variant selection. The entire
`nvflare/` source tree is unchanged. Three local negative fixtures reject changes
to the learning rate, client weight handling and coverage check.

- **79 focused SDK/example tests passed on H100, zero CUDA skips**. Reference scores,
  loss, all 76 parameter gradients and full/difference audit parity passed at
  unchanged tolerances.
- The three new runs contain **18 completed client audits, 52 intentional
  schedule skips and three final global audits**, with no missing, duplicate or failed
  reports. All **nine new simulator error logs are empty**; the six original measured
  run logs were also rechecked. Each exported job contains its correct weight, both
  filters with frequency five, nested auditor, global CE selection and 60-second probe timeout.
- CPU-only verification independently recomputed membership aggregates and generated
  field/record accuracy, checked all assets, source/imports, optimizer steps, initial
  baselines and selected checkpoint tensors, and ran **24 actual-evidence rejection
  checks** (eight per new weight). CE/token summaries retain the same evidence limits
  described for the original pair. A second read of both verified batches matched
  the combined **31-row CSV**, which labels each row's phase and source commit.
- Each batch must independently satisfy exact source/configuration equality.
  Cross-batch combination additionally requires the explicit code-compatibility proof,
  identical non-weight settings, the same initial baseline, unchanged original final
  reports/checkpoints and the same asset manifest. No source-mismatch waiver was added
  to the walkthrough's normal comparison command.

The run reused the exact prior container image and dependency freeze in a fresh
Python 3.12 venv, installing source `e1506caf4` editable. PyTorch remains
2.15.0 and Transformers 5.12.1. It used one H100 NVL, eight CPUs, 64 GiB host RAM
and 4 GiB shared memory, with a 90-minute watchdog. The three extra workflows took
**9.9 minutes**; the complete successful allocation took
**11.7 minutes**, including setup, checks and CPU verification.
Sampled whole-device memory peaked at **30,464 MiB**. The owned container
was removed and the GPU released. These timings exclude preparing a new reference
or rerunning the accepted 0/4 pair. The
[receipt](figures/strength-followup/validation.json) retains each phase's synchronized
timing, process-lifetime host RSS, allocated/reserved CUDA peaks, artifact hashes,
source compatibility and the prior receipt identity. Sampling can miss short peaks.

Both final and client-trajectory figures were inspected in PNG and rendered PDF.
The default walkthrough remains 0/4; the optional five-value commands run all values
fresh under one source revision. No general optimum, uncertainty estimate or DP
guarantee is inferred from these five single-seed points.

The README now presents the same accepted global results as connected line plots
of accuracy and both membership attacks against numeric TRAP weight. This later
change affects presentation only: training, evaluation, aggregate values and the
original acceptance receipt are unchanged. The original figures remain preserved;
the [line-plot provenance](figures/strength-followup/line-plot-provenance.json) records
the input CSV, renderer and new PNG/PDF hashes. Both new formats were visually
inspected, and each plotted coordinate was checked against the accepted CSV.

## Mixed-dossier walkthrough on H100 (December 8, 2026)

The initial mixed-dossier [pair](README.md#run) was tested at
[`86070b69a`](https://github.com/holgerroth/NVFlare/commit/86070b69af21ed04a99062caabcf275c12bd512d).
It uses fresh synthetic five-field dossiers with the original benchmark's 99/1
extraction/rare-secret structure, two clients and seed 29. The fixed CE-only/TRAP-4
pair uses persistent AdamW, the frozen K=2 learning-rate/clipping/batch settings,
a 40-epoch ceiling, patience three and validation of the actual global aggregate.
Initialization is eligible. No final audit was used for selection or tuning.

- **75 focused SDK/example tests passed; zero CUDA skips.**
- Actual reference scores, loss and all **76 parameter gradients** passed the
  original tolerances: reference atol 1e-5/rtol 1e-6, loss 1e-6/1e-6, gradients
  1e-6/1e-4, audit aggregates 1e-6. Maximum reference/loss/gradient errors were
  0 / 1.19e-07 / 0.
  The actual trained reference activates 0 penalty tokens in the diagnostic
  initialization batch. A separate detached positive-gap fixture exercises the
  active branch for every valid token and checks all 76 gradients. It never
  affects reference training, target training, checkpoint selection or final results.
- Real two-client baseline pairing, full/difference reconstruction, report persistence
  and the two-epoch smoke passed. The measured pair has **8 completed client
  audits, 22 intentional schedule skips and two final global audits**, with exact
  identities/counts and no missing, duplicate or failed audit reports.
- A separate CPU verifier bound initial baselines, reference fingerprints (including
  nonpersistent buffers), selected global tensors, checkpoint/asset/source hashes,
  client SDK import locations, optimizer step counts and both exported jobs.
  Membership AUROC/nAUC and paired changes were recomputed from retained scores;
  generated extraction accuracy was recomputed from retained text. CE/token
  summaries are bound to their reports; per-token final predictions were not retained
  for an independent CE recomputation. **Eight actual-evidence rejection checks passed.**
- The reference stopped after 9 epochs and selected epoch
  6. CE-only completed 7 epochs,
  selecting 4; TRAP completed 8, selecting 5.
  [Results and figures](README.md#measured-h100-comparison) and the
  [10-row CSV](figures/audit-example.csv) retain both outcomes.

The exact source checkout was installed editable in a fresh Python 3.12 venv:
PyTorch 2.15.0, Transformers 5.12.1,
NumPy 2.5.5 and Matplotlib 3.11.2.
This validates the source workflow, not the requirements-only PyPI installation.
The fixed container image digest and resolved version identities are in the
[acceptance receipt](figures/audit-example-validation.json).

The measured pair took **6.8 minutes**. The complete GPU
attempt, including setup, smoke and postchecks, took 11.5 minutes;
the CPU-only evidence verification took 9.0 seconds.
The GPU container had eight CPUs, 64 GiB host memory and 4 GiB shared memory;
it hosted both clients on one H100 NVL. Sampled whole-device memory peaked at
**30,464 MiB**. The container was removed and GPU processes exited.

| Phase | Observations | Wall-time range | CUDA allocated peak | CUDA reserved peak |
| --- | ---: | ---: | ---: | ---: |
| without-trap/training | 14 | 3.90–5.98 s | 3.37–3.41 GiB | 7.96–15.69 GiB |
| without-trap/paired_audit | 4 | 2.60–2.92 s | 2.36–2.37 GiB | 7.97–15.69 GiB |
| with-trap/training | 16 | 4.37–5.81 s | 3.37–3.41 GiB | 7.96–15.69 GiB |
| with-trap/paired_audit | 4 | 2.85–2.96 s | 2.36–2.37 GiB | 7.97–15.69 GiB |

These synchronized measurements include other live tensors in each process;
they are not incremental phase costs or minimum-memory guarantees. Host RSS is a
process-lifetime high-water mark, retained in the receipt. Sampling may miss short
whole-device peaks. Reference scoring remains enabled in both arms. The earlier
12-GiB admission estimate below applies only to the historical tiny random-code
run, not this larger workload. Only the H100 configuration above was validated.

Earlier execution issues are preserved explicitly:

1. The first attempt at `7897b4fd5` passed its smoke but stopped before measured
   target training because the diagnostic wrongly required a positive penalty from
   the real reference. It used 398.0 seconds. The corrected diagnostic retains the
   real-reference check and adds the active-branch fixture without changing tolerances
   or scientific settings. An initialization-selected final checkpoint is also now
   represented with `selected_epoch=0` and no training-round identity.
2. A second attempt at `6b9956186` completed its GPU workflows but logged
   task-status-check timeouts at the default five-second bound. ClientRunner
   continued result submission; the strict empty-error-log acceptance check rejected
   the attempt. The final revision sets an explicit, bounded **60-second per-job
   task-check timeout** through the existing job configuration API. The fixed
   comparison was then rerun from initialization in a fresh directory. No framework
   code, scientific setting or tolerance changed, and the final accepted run's
   server/client error logs are all empty.
3. The first timeout-configuration revision (`1b3b284a4`) stopped before pilot
   federated training because it called a nonexistent `recipe.job` attribute.
   It used 106.3 seconds. The accepted revision uses `Recipe.add_client_config`;
   a regression exports the actual job and checks both schedules and the timeout.
   A subsequent bundle-staging attempt failed before any GPU launch because its
   base commit was absent from the remote clone; its diagnostics are also preserved.

4. A fresh run at `9e682505f` was deliberately stopped during its pilot after
   review found that final evaluation could accept another prepared asset bundle.
   The final revision verifies every asset against the training manifest and binds
   its hash into the final report and comparison. The accepted run exercises that
   check; it did not change training, cohorts, selection or the numerical objective.

All earlier roots and outcomes remain preserved. The receipt includes the failed
attempts; together with the successful run they used
40.4 minutes of GPU-container wall time.
This total includes setup and CPU postchecks, not GPU compute time alone.

The original 525-fit benchmark, 24-workflow GB300 validation and random-code/H100
studies below remain separately identified and unchanged.

## Twenty-round README walkthrough on H100 (December 7, 2026)

The earlier random-code-only walkthrough was validated at
[`9020b72f8`](https://github.com/holgerroth/NVFlare/commit/9020b72f8b230294bbc630cd495c1ec3ac4a8432).
It compares fixed TRAP weights **0, 0.5 and 2**, each for 20 rounds with two clients,
seed 17 and the same prepared initialization, reference and synthetic cohorts.
The horizon and weights were recorded before launch. All three last global
checkpoints and all round audits are retained. The earlier two-round results
motivated this development example on the same cohorts; it is not independent
confirmatory efficacy evidence or a tuned operating-point recommendation.

The [historical figures and result table](figures/random-code-20round/README-historical.md#reading-the-matched-comparison),
[123 aggregate rows](figures/random-code-20round/audit-example.csv) and
[validation receipt](figures/random-code-20round/audit-example-validation.json) report the outcome.
The receipt includes exact source/input hashes, final checkpoint/report hashes,
package versions, all final metrics, phase resources and published artifact hashes.

- **71 focused tests passed, zero skips**, including both CUDA tests.
- Reference scores, loss and all **76** gradient tensors matched independent
  calculations with maximum error **zero**; full/difference audit parity passed.
- **120/120 client audits and 3/3 final global audits completed**. Expected site/round
  identities, shared baselines within each round, matching initial baselines across
  configurations, prepared assets, source identities, client weights and final
  checkpoints were checked. All **nine simulator error logs were empty**.
- All **three job exports** contained the expected input/output filters, nested
  auditor and configuration-specific weight. All **263 collected file hashes** and
  every published CSV row were verified against retained evidence/source reports.

One H100 NVL hosted both clients. The container had eight CPUs, 24 GiB host memory
and 4 GiB shared memory. A fresh Python 3.12.3 venv used PyTorch 2.15.0,
Transformers 5.12.1, NumPy 2.5.5 and Matplotlib 3.11.2. The exact source checkout
was installed editable; the requirements-only released-package installation was
not tested. Download caches were reused. The complete successful attempt took
**1547.1 s (25.8 minutes)**; the simulator portions took
**428.9 s / 488.8 s / 457.4 s**
for weights 0 / 0.5 / 2. Both reference scoring and auditing stayed enabled for all
settings, so these timings do not measure removing their overhead.

| Phase | Wall-time range | CUDA allocated peak range | CUDA reserved peak range |
| --- | ---: | ---: | ---: |
| Client training (120 observations) | 0.364–0.642 s | 1.580–1.580 GiB | 1.615–1.959 GiB |
| Paired client audit (120 observations) | 2.462–2.878 s | 1.889–1.892 GiB | 1.957–1.959 GiB |
| Final global audit (3 observations) | 4.210–4.335 s | 0.575–0.575 GiB | 0.625–0.625 GiB |

These are synchronized phase measurements and process allocator peaks, including
other live tensors; they are not incremental costs of the named phase. The receipt
also retains process-lifetime host RSS ranges. Sampled whole-device memory peaked
at **6,264 MiB**; sampling can miss short peaks.
The 30-minute watchdog did not fire. The container exited with code 0, was removed,
and released the GPU. These measurements describe this tiny task, not a general
minimum resource requirement.

After GPU validation, documentation and a stale client module docstring were
updated, and figures were regenerated from the verified CSV to show individual
client trajectories and clarify AUROC direction. Training, evaluation and comparison
validation logic are unchanged from the tested commit. The older two-round,
November H100 and GB300 evidence below remains separately identified.

## Earlier two-round comparison on H100 (December 7, 2026)

The earlier two-round [walkthrough](https://github.com/holgerroth/NVFlare/blob/3dc24d58db97c9b1a25dc2df74e6d14256c4ce70/research/memorization-reduction/huggingface/README.md#run) compared CE-only training (TRAP weight 0)
and CE + TRAP (weight 0.5), starting both from the same prepared initialization,
reference and cohorts with seed 17. Both keep reference scoring and all audits
enabled; this isolates the penalty-weight change and does not measure the savings
of removing the reference scorer. The shared final cohort has 16 members and
16 nonmembers. Settings were fixed before execution and were not tuned on outcomes.

That workflow was validated at
[`1d3b7bfe7`](https://github.com/holgerroth/NVFlare/commit/1d3b7bfe72403f885049dd40e8919f7c68cba6a2).
The [receipt](figures/smoke-2round/audit-example-validation.json) records source/input hashes and
runtime versions; [all ten aggregate rows](figures/smoke-2round/audit-example.csv) retain source
report hashes and both final checkpoint hashes. The
[two-round figure](figures/smoke-2round/audit-example.png) is preserved separately
from the later 20-round random-code demonstration.

- **71 focused tests passed, zero skips**, including both CUDA tests.
- Reference scores, loss and all 76 gradient tensors matched independent
  calculations with maximum error zero; full/difference audit parity passed.
- **Eight client audits and two final global audits completed**. Coverage, shared
  round-zero baselines, changed round-one baselines, per-client weights, prepared
  asset hashes, final checkpoint hashes and all ten exported aggregate rows were
  checked. All six simulator error logs were empty. Both configurations exported.
- The pair showed no clear privacy/utility benefit: the two membership attacks
  changed slightly in opposite directions, CE worsened and token accuracy fell
  from 22/163 to 21/163 correct tokens. This small illustrative result is retained.

One H100 NVL hosted both clients, in the same container image as the prior
walkthrough with eight CPUs, 24 GiB host memory and 4 GiB shared memory. A fresh
Python 3.12.3 venv used PyTorch 2.15.0, Transformers 5.12.1, NumPy 2.5.5 and
Matplotlib 3.11.2. The tested checkout was installed editable; this validates the
workflow, not the released-package requirements-only installation. The isolated
Git snapshot produced distribution metadata `0+untagged.1.g1d3b7bf`; the exact
commit above identifies the tested SDK.

The simulators reported **53.6 s without TRAP and 56.2 s with TRAP**; the successful
attempt took **310.1 s** including setup, tests, preparation, parity, both runs,
comparison, exports and verification. Sampled whole-device memory peaked at
**6,264 MiB**. The container exited successfully and was removed; the GPU was
released. An earlier **131.4 s** setup attempt failed before tests or training
because an incremental checkout lacked required Git objects. Its evidence remains
preserved; the successful retry used a verified self-contained source snapshot.
Both configurations ran once in this comparison.

## Current API simulator smoke

On November 10, 2026, the unchanged parent `../job.py` passed at SDK revision
[`62873bbcc`](https://github.com/holgerroth/NVFlare/commit/62873bbcc7882d0d1fce7266cf8086024e904416)
with the context-attribute baseline: two real simulator clients, two rounds and
all four completed paired audits. Expected site/round identities, 32 members and
32 nonmembers per report, finite metrics, shared per-round baseline fingerprints,
a changed baseline in round 1, the saved global checkpoint and empty error logs
were checked. The command was `python job.py` from the parent research directory,
using macOS arm64, Python 3.12.9 and PyTorch 2.11.0. `PYTHONPATH` selected the
checkout; the simulator workspace and CPU thread limits were set externally.
A five-minute watchdog did not fire.
This verifies the real ClientRunner filter lifecycle after the baseline change.

## Workload and runtime (H100)

One NVIDIA H100 NVL (96 GB nominal), with two simulator clients sharing the device.
The isolated container had eight CPUs, a 24-GiB host-memory limit and 4-GiB shared
memory. Its 40-minute external watchdog did not fire; cleanup released the GPU.

- Image: `nvcr.io/nvidia/nemo-automodel:26.08`, pinned digest
  `sha256:b0bd0e50b29cb0a3ec69c3cbbb49652d3c1aabedbfe22ee0fa6d053b6bb33aee`.
- Python 3.12.3, PyTorch `2.13.0a0+8145d630e8.nv26.06`, Transformers 5.12.1,
  NumPy 1.26.4, safetensors 0.8.0; editable NVFlare from the validated checkout.
- Pythia-70M model/tokenizer revision
  `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`; complete fp32 state, eager attention,
  KV cache disabled and TF32 disabled (including the container's override).
- 112 distinct fictional records; shared prompt format without split labels.
  Actual sequence lengths **16–22 tokens**. The code rejects lengths above 128,
  but this run **does not measure capacity at 128 tokens**.
- Batch size 2; public reference: 32 records/16 AdamW steps. Two clients each use
  16 training records/eight AdamW steps per round, for two FedAvg rounds. Learning
  rate 5e-5, gradient clipping norm 1.0, TRAP weight 0.5 and threshold 0. Seed 17.
  Pre-training validation uses 16 separate records in one batch.

That historical run followed the single-configuration version of the
[README workflow](README.md#run): preparation, parity validation, federation,
coverage check, final checkpoint evaluation and job export. The container first
installed the checkout with `pip install -e /workspace` and ran the six focused test modules for the loss, scorer, auditor, filter, reporter
and HF example. Because its shallow checkout lacked usable Versioneer metadata,
the runner set `NVFL_BASE_VERSION=2.10.0`, producing distribution version
`2.10.0.dev261106`; this changed packaging metadata only.

## Numerical and workflow checks

**42 focused tests passed, including both CUDA tests; none skipped.** Four new
in-process tests cover cohort separation/template consistency, completion masking
and truncation rejection, incomplete coverage, and offline report persistence.
GPU/model downloads and the simulator run are explicit integration validation,
not hidden unit-test subprocesses or an automatic CI guarantee.

`validate.py` exercised the actual `FrozenReferenceScorer`, `PTTRAPLoss`,
`AuditModelSnapshot` and `PTMemorizationAuditor`:

| Check | Observed result |
|---|---|
| Reference token log probabilities vs independently shifted cross-entropy | Maximum absolute error **0** |
| CE + TRAP loss vs literal masked penalty equation | Absolute error **0** |
| All **76** parameter-gradient tensors | Maximum absolute error **0** |
| Nontrivial penalty and masking | **6/12** valid completion tokens active; prompts/padding excluded |
| Likelihood and TRA AUROC/nAUC and paired score changes | Matched independent pairwise AUROC calculation within **1e-6** |
| Full-state vs complete-difference reconstruction | Same aggregate metrics and reconstructed-state fingerprint |
| Baseline ownership | Independent snapshot storage, with the matching round identity |

Reference tolerances were atol 1e-5/rtol 1e-6; loss 1e-6/1e-6; parameter gradients
1e-6/1e-4. They were set before the first GPU attempt and were not relaxed. Audit
aggregate tolerance was 1e-6. These are fp32 implementation checks, separate from
the historical study's retained-evidence verification tolerances. A single SGD
perturbation forms the parity harness's nontrivial reconstruction candidate; the
actual federated workflow uses AdamW as specified above.

The real Recipe run exercised incoming snapshots and outgoing
`MemorizationAuditFilter` reports through the merged `ModelFilter`:

- **Two clients × two rounds**, all four reports `completed`, with correct site/round
  identities, matching per-round baseline fingerprints and **8 members/8 nonmembers**
  for both likelihood and TRA. The expected-coverage checker passed.
- The saved last `FL_global_model.pt` was separately evaluated with the actual
  `DossierAuditor` and `MemorizationAuditReporter`, `stage="global_model"`, on
  **16 previously unaudited members/16 new nonmembers**. Its file SHA-256 matched
  the report; it differs from the initial checkpoint. Final cohorts did not select
  a checkpoint or training configuration.
- Prepared asset hashes, exported auditor/filter configuration and terminal exit
  code were checked. Source hashes in the receipt identify the validated commit.
  No SDK numerical/runtime behavior was changed to obtain the pass.

These tiny synthetic cohorts validate execution and arithmetic. Their attack
metrics, retained in the receipt, are not evidence that this short run protects
privacy or reproduces the historical benchmark.

## Measured resource envelope

GiB means 2^30 bytes. CUDA values below are **process allocator peaks**, including
other live tensors in that process, not incremental costs of just the named phase.
Host RSS is a **process-lifetime high-water mark**, not a phase allocation delta.
See [PyTorch CUDA memory accounting](https://docs.pytorch.org/docs/2.15/notes/cuda.html#cuda-memory-management)
for the distinction between allocated tensors, allocator reservations and device-level usage.

| Phase | Wall time | CUDA allocated peak | CUDA reserved peak |
|---|---:|---:|---:|
| Public reference training, 16 steps including checkpoint save | 2.165 s | 1.383 GiB | 1.426 GiB |
| Frozen-reference construction/fingerprinting in parity harness | 1.613 s | 0.263 GiB | 0.281 GiB |
| First reference scoring batch | 0.875 s | 0.580 GiB | 0.611 GiB |
| First SDK CE+TRAP forward/backward | 0.089 s | 0.854 GiB | 0.885 GiB |
| Actual client training, eight steps, four site/round observations | 0.430–0.526 s | 1.645–1.677 GiB | 1.693–2.043 GiB |
| Actual paired client audit, four observations | 4.143–4.194 s | 1.965–1.972 GiB | 2.023–2.043 GiB |
| Separate final global audit | 6.495 s | 0.590 GiB | 0.631 GiB |

The full state contains **281,706,496 bytes (268.656 MiB)**. The standalone CPU
baseline snapshot took **0.052 s** and owns an additional full-state copy. Largest
client process RSS was **3.777 GiB**; the diagnostic reconstruction harness reached
**3.839 GiB**. Whole-device memory sampled every second peaked at **6,422 MiB**
(**6.271 GiB**) while both clients shared the GPU. Sampling can miss short peaks;
CUDA contexts/runtime allocations also explain why this differs from tensor peaks.
The container's host limit is not a measurement of total host usage.

The simulator reported **58.4 s** for the federated run, including its orchestration
and communication. Download/setup, reference preparation, parity checks, final
audit and export are outside that number. First-call initialization, warmed kernels,
and concurrent client work differ across phases: these times do not support a
causal percentage-slowdown claim against CE-only training.

For the historical two-round random-code starter, an initial admission budget to **re-test** is a dedicated
GPU slot with at least 12 GiB available and 24 GiB host memory for the container.
That provides headroom over the observed workload; a smaller GPU was not validated.
Do not extrapolate it to longer contexts, larger vocabularies/models, mixed
precision, different optimizers, extra concurrent clients, PEFT, quantization or
DDP/FSDP. Measure those workloads first. Include baseline/update copies, reference
and evaluation modules, activations/logits, optimizer states, loading/hashing
copies, allocator reservations and runtime contexts in the budget.

A requested **one-microsecond** audit deadline took **2.019 s** to raise
`TimeoutError`, because construction/reference setup is cooperative and not
preemptible. That revision’s normal 120-second deadline is not a hard wall-time or memory bound.
Hard limits require a supervised worker/process and cleanup policy. Audit failures
still permit normal model transmission; release approval needs separate enforcement.

## Coverage and deployment acceptance

Use the [coverage and complete-state contract](README.md#integrating-the-audit-tools)
before adapting this example. In particular:

1. Provision the exact reference, tokenizer and task cohorts at each site, and bind
   the evaluation model's complete state, including buffers. Adapter-only state is
   unsupported by the supplied adapter; reconstruct the exact base/adapters in an
   application-specific auditor.
2. Derive expected job/task/site/round coverage from the execution schedule, with
   required attack/cohort counts. Alert on missing, failed, unsupported, duplicate
   or incomplete reports and reporter errors; distinguish scheduled skips. The
   sample checker checks the every-round site/round schedule in a fresh run root.
3. Monitor memory headroom and elapsed time alongside coverage. Completed-only
   scalar analytics cannot show absent reports. Check final global-checkpoint
   coverage separately and apply access/retention policy to aggregate reports too.
4. For approval-sensitive deployments, a separate fail-closed policy must authorize
   transmission/release. The SDK filters and this post-run checker are not that gate.

The API remains experimental. This representative run closes the missing SDK GPU
exercise and supplies a runnable adoption/resource example; it does not replace
application-specific security review, task/attack validation or production qualification.

## Development findings retained

Setup attempts exposed shallow-checkout version metadata handling; the first
independent gradient calculation used a transposed softmax layout that produced
fp32 gradient differences. A diagnostic showed identical repeated SDK gradients
and exact agreement with flattened cross-entropy. The harness adopted that usual
layout and explicitly disabled the image's TF32 override; tolerances and SDK code
were unchanged. A standalone workspace omission was fixed with a focused regression.
The preliminary SGD starter deteriorated in CE and was replaced with fixed AdamW
and clipping. Finally, split labels were removed from scored prompts and the entire
workflow was rerun at the validated commit above. Earlier attempts and diagnostics
remain retained; only the final cohort-corrected run supplies this report's results.
