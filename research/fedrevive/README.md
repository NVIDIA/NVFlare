# FedRevive: Reviving Stale Updates with Data-Free Knowledge Distillation

This research project implements [FedRevive](https://arxiv.org/abs/2511.00655)
with the NVIDIA FLARE Collab API. It targets the CIFAR-10 experiment in the
paper and provides FedAvg, FedBuff, and FedRevive through one entry point.

FedRevive retains the ordinary parameter-space update from an asynchronous
client and supplements stale updates with server-side data-free knowledge
distillation (DFKD). Recent returned client models act as teachers, a
persistent meta-learned generator produces synthetic inputs, and a
staleness-dependent coefficient blends the client and distilled updates.

## Scope

The initial scope is the CIFAR-10 comparison of FedAvg, FedBuff, and FedRevive.
It uses the model, data partition, runtime distributions, and training settings
reported in the paper. It is intentionally separate from the other NVIDIA
FLARE CIFAR-10 examples.

The default `--arrival-mode simulated` generates the paper's seeded schedule
and runs the `FedBuffRecipe` with `FedReviveSimEnv`, a `FedBuffSimEnv` that
carries the plan. FedBuff preflights it with placeholder uploads, then executes and
verifies its logical events on the physical worker pool.
All arrival modes use the same `FedBuffRecipe` and FedRevive update transform.
Use `--arrival-mode actual` for live arrivals or `--arrival-mode replay` to
supply a saved or externally generated plan.

CIFAR-100, FEMNIST, 20NewsGroups, DD-FedRevive, and AFL-DW are outside this
initial contribution.

`--class-proportion-source true-histogram` reads each client's
prepared class histogram, while `--class-proportion-source estimated` derives
it entirely on the server from ordinary model uploads. `--generation-interval`
controls how many global model versions elapse between synthesis steps.
`--synthesis-label-distribution` selects uniform targets or targets sampled from
the mean of the buffered teachers' class proportions.

## Class-proportion estimation

When `--class-proportion-source estimated` is selected, the server probes only
each logical client's first two ordinarily uploaded models with fresh i.i.d.
Gaussian CIFAR-shaped inputs. It averages the resulting softmax vectors using
the CIFAR-10 probe temperature $T_{probe}=0.8$, uses the first estimate as a
running proxy until the second arrives, and then freezes the average. This adds
no client computation, label histogram, or message field. The implementation
also removes the prepared true proportions from its server-side manifest copy.

The paper does not report the number of Gaussian probe inputs. This
implementation uses 64, matching its reported synthesis batch size. One
reusable probing model serves all 1,000 logical clients. The shared probe uses a
temporary model copy, and the estimator keeps one ten-element sum and one count
per observed client. Use
`--class-proportion-probe-count` to change the total for a sensitivity run;
probes are forwarded in chunks of at most 64 so peak device memory remains
bounded.

FedRevive defaults to estimated class proportions, uniform synthesis targets,
and `--generation-interval 10`. All settings use
$K_{synth}=2$, $K_{KD}=10$, and an eight-model teacher buffer ($c=8$).
Distillation still occurs on every eligible stale arrival after warmup. Between
synthesis steps, the bounded synthetic pool is reused.

## Unified scheduling and aggregation

This section describes the deterministic scheduler used only for the controlled
paper experiment; real deployments use actual client arrivals directly.

The server exposes three scheduling parameters:

- Concurrency (`--concurrency`) is the maximum number of active assignments.
  The legacy `--num-active-jobs` spelling is also accepted.
- Buffer size (`--buffer-size`) is the number of returned updates required to create a
  new global model version.
- Minimum open slots (`--min-open-slots`) is the number of open execution slots required
  before the current global model is distributed to more clients.

All returned models pass through the same update function. The client delta is
computed against the exact model snapshot used by that assignment. The shared
`FedBuffTrainingCoordinator` accumulates accepted deltas in a running sum and
publishes only after `buffer_size` contributions. The method presets are:

| Method | Concurrency | Buffer size | Minimum open slots | Server learning rate |
|---|---:|---:|---:|---:|
| FedAvg | 100 | 100 | 100 | 1.4 |
| FedBuff | 100 | 2 | 1 | 0.05 |
| FedRevive | 100 | 1 | 1 | 0.10 |

Thus, FedAvg waits for all 100 results before producing and redistributing the
next global model; FedBuff immediately refills each open slot but creates a
version every two arrivals; and FedRevive immediately refills the open slot
and creates a version from each arrival. Explicit CLI overrides allow other
concurrency, buffer-size and refill configurations.

The Collab calls are genuinely nonblocking. Physical sites perform PyTorch
training while the server keeps other calls in flight. For reproducible runs,
the server uses a seeded logical event order: it selects clients, then samples
training time when each download event fires and upload time when each training
event fires. The server accepts completed calls in simulated upload order, so
host scheduling does not change logical participation, model snapshots, or
staleness.

This workflow also illustrates the flexibility of CollabAPI. Nonblocking
`collab.get_clients(...).train(...)` calls let the server express logical
scheduling, result ordering, and algorithm state directly in Python, while
`@collab.publish` exposes the corresponding client operation. The same behavior
can be implemented with FLARE's lower-level `Controller` and `Executor` APIs,
but doing so requires explicit `Task` and `Shareable` construction, callback
and result correlation, and additional lifecycle bookkeeping. The resource
controls below remain application logic rather than automatic CollabAPI
behavior.

### Composition and resource controls

| Component | Responsibility |
| --- | --- |
| `nvflare.collab.fedbuff.recipe` | Shared assignment acceptance, buffered publication, Collab calls, one bounded receipt queue and lifecycle |
| `update.py` | Optional `FedReviveUpdate`: proxies, shared teacher history, revival gates and delta blending |
| `dfkd.py` | Conditional generator, optimized latent/embedding tensors, Reptile update, weighted per-teacher objectives and sampling |
| `schedule_standard.py`, `schedule_shifted.py` | Paper planner and examples of log-normal and trace-based delay sampling |
| `schedule_simple.py` | Minimal sampler with uniform delays for every phase |
| `plot_plan.py` | Plot a saved plan and estimate peak temporary payload storage |
| `FedBuffRecipe` with `FedBuffSimEnv(simulation_plan=...)` | Explicit assignment and acceptance order or timing, with evidence in the run's `simulation/` directory |
| `server.py` | Separate initial model loader, FedRevive model operations, and CIFAR evaluation/artifact observer |

Concurrency bounds active logical assignments. Physical sites bound concurrent
training calls and the receipt queue. The paper plan keeps intermediate payloads
on disk only while needed. Assignments share one base file per version. The
runner releases it after its last planned consumer finishes and writes uploads
to disk only when the plan calls for their acceptance. Each cached upload is
removed after acceptance and its callbacks.

The observer retains experiment evidence:

| Artifact | Contents |
| --- | --- |
| `run_config.json` | Resolved experiment options |
| `dfkd_config.json` | Resolved synthesis/KD defaults when FedRevive is enabled |
| `schedule.jsonl` | Dispatch/accept identities, versions and training seeds |
| `updates.jsonl` | Validated upload metadata/metrics, including actual-arrival seeds and shards |
| `revival.jsonl` | FedRevive gate decisions, blend weights and DFKD metrics |
| `accuracy_history.json`, `results.json` | Centralized evaluations and final run summary |
| `final_model/global_model.pt` | Final model |
| `simulation/preflight.jsonl` | Expected logical assignments, phases, and acceptance/publication versions |
| `simulation/phases.jsonl`, `simulation/accepted.jsonl` | Observed timed phases and acceptance events checked against preflight |
| `simulation/run.jsonl` | Input plan SHA-256, final logical trace verification, and timing |

The generated plan is saved as `server/simulate_job/simulation/simulation_plan.json`
in the job workspace, next to the traces. Pass this file to `--simulation-plan` with a fresh
workspace to replay the schedule.

At the horizon the workflow releases bases for assignments that will never
dispatch and releases the remaining bases as active calls finish. Normal
shutdown, managed aborts, and handled failures remove temporary model files.
A process killed before cleanup can leave temporary files in that run's directory.
Before starting the simulator, the launcher rejects a job directory that
already exists or is reserved by another run under the effective workspace root.
Use a distinct `--workspace-root` for each repeat of the same method, including
when changing arrival modes. If `NVFLARE_SIMULATOR_WORKSPACE_ROOT` is set, it
selects the root instead. Exceptions stop training, and core cleanup ignores
late callbacks.

The shared teacher buffer owns CPU model snapshots. FedRevive owns client-level
class proxies, including refreshing retained teachers after the second probe.
`SyntheticPool.add` clones only new CPU images, and `SyntheticPool.sample_batch_indices`
plans KD batches as indices. Images are stacked only when a batch is used.
Ordinary KD uses the shared detached
teacher loss. Synthesis retains teacher-input gradients, optimized latent and
embedding tensors, raw-image pooling and repeated augmentation. The generic
trainer's same-batch multi-teacher policy and generic synthesizer's fixed-latent
policy are different; the corresponding FedRevive loops remain research code.

## FedRevive update

The server keeps the eight most recently returned client models. It adds each
return to this teacher buffer before processing the update. For an update with
staleness $\tau$, FedRevive uses

$$
\beta(\tau) = 1 - \frac{1}{2}\left(1 +
\cos\left(\frac{\pi\tau}{2s_{max}}\right)\right), \qquad s_{max}=75,
$$

clipped to $[0,1]$. If $\widetilde{\Delta}_i$ is the ordinary client delta
and $\widetilde{\Delta}^{KD}_i$ is the DFKD student delta, the processed update
is

$$
(1-\beta(\tau))\widetilde{\Delta}_i
+ \beta(\tau)\widetilde{\Delta}^{KD}_i.
$$

DFKD becomes eligible when the current global model is at version 50 or
later and the accepted update has nonzero staleness. Through current version
100, the student delta is zero and the server applies the client delta with
weight $1-\beta(\tau)$. These warmup thresholds are experiment settings.

1. On eligible versions divisible by `--generation-interval`, draw synthesis
   targets and adapt a fast copy of the persistent generator for two steps.
   The synthesis loss weights each teacher by its class proportions, even when
   target labels are uniform as described in Section 2.2 of the paper. The
   adversarial loss starts at the 100th synthesis call.
2. Apply a Reptile update to the persistent generator and add the best
   generated batch to the bounded 16,000-image pool.
3. After current version 100, plan ten batches per teacher using its class
   proportions. Prefer distinct images within each class when the pool has
   enough samples. Load one batch per teacher for each KD step and return the
   trained student's delta from the current global model.

All synthesis and KD work is server-side. No synthetic data is sent to clients.

## CIFAR-10 configuration

| Category | Setting |
|---|---|
| Logical clients | 1,000 |
| Concurrent jobs | 100 |
| Samples per logical client | 350 |
| Data heterogeneity | Dirichlet, $\alpha=0.5$ |
| Train/validation/KD split | 37,500 / 7,500 / 5,000 |
| Model | CIFAR ResNet-18 topology with non-normalizing feature-statistic trackers |
| Client optimizer | Adam |
| Client learning rate | $3\times10^{-4}$ |
| Client batch size | 32 |
| Local iterations | 25 |
| Teacher buffer | 8 models |
| Synthesis batch / steps | 64 / 2 |
| Generator interval | Configurable; 10 by default |
| Generator / latent learning rate | 0.003 / 0.001 |
| KD batch / iterations / learning rate | 32 per teacher / 10 / $10^{-4}$ |
| DFKD weights | adversarial 0.1, feature 0.003, one-hot 1.0 |
| Simulated-time budget | 200 |

The ResNet-18 follows the curve-producing architecture: each conventional
BatchNorm transform is replaced by a `StatTracker` that records per-channel
running mean and variance but returns its activation unchanged. Thus, these
statistics support the DFKD feature loss without normalizing client or server
activations.

Each logical client has persistent runtime characteristics. Local-training time
is exponential with a mean drawn from 1.0, 1.3, or 1.6 with probabilities
0.25, 0.50, and 0.25. Download time is 0.1. Upload time is uniform within 0.02
of a client mean drawn equally from 0.15 and 0.25.

The paper's Figure 3 uses a shifted delay schedule to test sensitivity to the
arrival process: every client's exponential local-training mean is 0.1,
download time is 0.02, and upload time is uniform within 0.01 of a persistent
client mean drawn equally from 0.05 and 0.10. All algorithm and optimization
settings remain unchanged. Because the delay schedule changes which client
updates become stale and which updates share a FedBuff boundary, it is stored
in the prepared-data manifest and checked by `job.py`; a run cannot silently
use a manifest prepared for the other schedule. The CIFAR-10 panel in Figure 3
uses a 100-unit simulated-time window.

## Setup and data preparation

Run from this directory using an NVIDIA FLARE `main` checkout:

```bash
cd research/fedrevive
python -m pip install -r requirements.txt
```

Prepare CIFAR-10 and the 1,000 deterministic logical shards once:

```bash
python prepare_data.py \
  --download-root /tmp/cifar10 \
  --output-root /tmp/fedrevive/cifar10 \
  --num-logical-clients 1000 \
  --client-data-size 350 \
  --alpha 0.5 \
  --setup-seed 10
```

Prepare a separate manifest for the shifted delay schedule. The same seed
recreates the identical logical CIFAR-10 shards while recording the alternate
runtime profiles:

```bash
python prepare_data.py \
  --download-root /tmp/cifar10 \
  --output-root /tmp/fedrevive/cifar10_shifted \
  --delay-schedule shifted \
  --num-logical-clients 1000 \
  --client-data-size 350 \
  --alpha 0.5 \
  --setup-seed 10
```

The prepared manifest and shards live outside the repository. Logical shards
can overlap because deterministic wraparound allocation is used when the
requested population exceeds the available training examples.

## Run the experiments

`set_seed` seeds Python, NumPy, and PyTorch on CPU and CUDA. The launcher uses
`--setup-seed` before data preparation or job construction, and the server
uses it to initialize the model and DFKD components. Once those components
are built, `--run-seed` starts the server's training RNG before any client
updates. It also seeds the simulated arrival sequence and the probe generator.
Each client training call uses its assignment's own seed for shuffled batches
and augmentation.

Each method uses the same entry point and defaults to its table preset. The
FedRevive defaults additionally select estimated class proportions, uniform
synthesis targets, and a generation interval of 10.

```bash
python job.py --method fedavg \
  --data-root /tmp/cifar10 --prepared-data-root /tmp/fedrevive/cifar10 \
  --max-time 200 --setup-seed 10 --run-seed 10

python job.py --method fedbuff \
  --data-root /tmp/cifar10 --prepared-data-root /tmp/fedrevive/cifar10 \
  --max-time 200 --setup-seed 10 --run-seed 10

python job.py --method fedrevive \
  --data-root /tmp/cifar10 --prepared-data-root /tmp/fedrevive/cifar10 \
  --max-time 200 --setup-seed 10 --run-seed 10
```

To run with true histograms, teacher-mean targets, and synthesis on every
eligible version:

```bash
python job.py --method fedrevive \
  --class-proportion-source true-histogram --generation-interval 1 \
  --synthesis-label-distribution teacher-mean \
  --data-root /tmp/cifar10 --prepared-data-root /tmp/fedrevive/cifar10 \
  --workspace-root /tmp/nvflare/fedrevive-true-histogram \
  --max-time 200 --setup-seed 10 --run-seed 10
```

After establishing the default-schedule baseline, run FedBuff and FedRevive
under the shifted schedule by selecting its matching manifest explicitly:

```bash
python job.py --method fedbuff \
  --delay-schedule shifted \
  --data-root /tmp/cifar10 \
  --prepared-data-root /tmp/fedrevive/cifar10_shifted \
  --workspace-root /tmp/nvflare/fedrevive-shifted \
  --max-time 100 --setup-seed 10 --run-seed 10

python job.py --method fedrevive \
  --delay-schedule shifted \
  --data-root /tmp/cifar10 \
  --prepared-data-root /tmp/fedrevive/cifar10_shifted \
  --workspace-root /tmp/nvflare/fedrevive-shifted \
  --max-time 100 --setup-seed 10 --run-seed 10
```

For the shifted run with teacher-mean targets, use the same three options and
`--workspace-root /tmp/nvflare/fedrevive-shifted-true-histogram`.

A CUDA-capable GPU is recommended for both client training and FedRevive's
server-side DFKD. Device selection defaults to `auto`; use `--client-device
cpu` when GPU sharing is not appropriate. Use `--num-clients` to size the
physical worker pool independently of logical concurrency, and `--workspace-root` to
select the output location.

For a small functional test, reduce both the number of physical clients and
concurrency, and cap the number of versions:

```bash
python job.py --method fedrevive \
  --num-clients 2 --concurrency 2 --buffer-size 1 --min-open-slots 1 \
  --local-iterations 1 --max-model-versions 54 --max-time 1000 \
  --workspace-root /tmp/nvflare/fedrevive-smoke \
  --eval-interval 54 --server-device cpu
```

## Actual arrivals

Use the production async recipe when host/RPC arrivals should determine acceptance:

```bash
python job.py --arrival-mode actual --method fedrevive \
  --num-clients 2 --concurrency 2 --buffer-size 1 --min-open-slots 1 \
  --workspace-root /tmp/nvflare/fedrevive-actual \
  --num-rounds 120 --data-root /tmp/cifar10 \
  --prepared-data-root /tmp/fedrevive/cifar10
```

Here concurrency cannot exceed the physical client count. Sites named `site-N` use prepared shard
`client-(N-1)`; sites named `client-N` use that shard directly. Each site keeps
its shard identity, and assignment-derived seeds are still applied. The core
recipe supplies actual arrival order. `--num-rounds` counts global publications
and also accepts the existing `--max-model-versions` spelling.
`--max-time` and prepared delay profiles apply only to paper mode. Seeds
alone do not make actual arrivals reproducible. This mode shares the algorithm
components but does not reproduce the paper's logical participation schedule.

## Replay a simulation plan

Use replay mode to run the same recipe with a fixed sequence or a virtual timing
plan: `job.py` passes the file given with `--simulation-plan` to `FedReviveSimEnv`
(a `FedBuffSimEnv`). For example, save this as `plan.json` after
preparing the shards above:

```json
{
  "format_version": 1,
  "async_execution": {
    "logical_sequence": ["client-0", "client-1", "client-1", "client-0"],
    "arrival_sequence": [1, 0, 2, 3],
    "train_seeds": [10000001, 10000002, 10000003, 10000004]
  }
}
```

```bash
python job.py --arrival-mode replay --simulation-plan plan.json --method fedrevive \
  --num-clients 1 --concurrency 2 --buffer-size 1 --num-rounds 4 \
  --workspace-root /tmp/nvflare/fedrevive-replay \
  --local-iterations 1 --client-device cpu --server-device cpu
```

Use prepared `client-N` names and supply one assignment per contribution in
`num_rounds * buffer_size`. The logical sequence and acceptance order stay the
same if you rerun with two physical clients and a fresh workspace. When a plan
omits `train_seeds`, the client uses the existing seed derived from
`--run-seed` and assignment ID. For timing plans and the evidence layout, see
the [simulation guide](../../docs/user_guide/data_scientist_guide/reproducible_simulation.rst).

The default paper planner emits ordered events with eligibility at training
completion, so a logical client can start again while its earlier upload is
pending. To replay that schedule, pass the saved plan with the same logical
concurrency, buffer, refill and publication settings. For numerical replay, also
keep the training configuration, including the server's `--run-seed`. The physical
worker count can vary. Externally generated plans can use explicit per-assignment delays.

### Generate standard and shifted plans offline

From `research/fedrevive`, use the same prepared manifest and scheduling
settings to compare the paper delays with a custom delay distribution.
`schedule_shifted.py` reuses the standard scheduler with a delay callback.
Its default is log-normal training with the same per-client mean and a log-scale
standard deviation of 0.6. Download and upload use the paper distributions.

```bash
python schedule_standard.py /tmp/fedrevive/cifar10/manifest.json standard.json \
  --num-rounds 4 --concurrency 2 --run-seed 10
python schedule_shifted.py /tmp/fedrevive/cifar10/manifest.json shifted.json \
  --num-rounds 4 --concurrency 2 --run-seed 10
```

Set `--train-lognormal-sigma` to change the spread, or pass `--delay-trace` to
sample measured durations. Save the durations in `measured_delays.json` using
the same virtual time unit as `--max-time`:

```json
{"download": [0.09, 0.12], "train": [0.8, 1.7, 3.2], "upload": [0.13, 0.21]}
```

```bash
python schedule_shifted.py /tmp/fedrevive/cifar10/manifest.json trace.json \
  --num-rounds 4 --concurrency 2 --run-seed 10 --delay-trace measured_delays.json
```

Each phase samples independently with replacement from its own list. Use
explicit per-assignment delays if correlations between measured phases matter.
Use the output JSON with the replay command above and the matching logical
scheduling settings, including any overrides to `--buffer-size` and
`--min-open-slots`. Use `plot_plan.py` to compare timelines before launch.

For the paper's Figure 3 preset, run `schedule_standard.py` with the
`cifar10_shifted/manifest.json` prepared for Figure 3. The standard planner
reads either paper preset from its manifest and preserves the paper RNG stream.

### Generate a custom paper schedule offline

`schedule_simple.py` shows the smallest custom sampler. It draws each phase's
delay uniformly between 0 and 1 virtual time units for every logical client.

```bash
python schedule_simple.py /tmp/fedrevive/cifar10/manifest.json simple.json \
  --num-rounds 4 --concurrency 2 --run-seed 10
```

The callback below uses gamma-distributed training times with the mean from
the input manifest. Save it as `schedule_custom.py` in `research/fedrevive` and
run it with the same manifest and scheduling options.

```python
from schedule_standard import main, sample_paper_delay


def custom_delay(assignment_id, logical_name, phase, profile, rng):
    if phase == "train":
        return float(rng.gamma(shape=2, scale=profile["train_mean"] / 2))
    return sample_paper_delay(phase, profile, rng)


if __name__ == "__main__":
    main(delay_sampler=custom_delay)
```

The callback returns a finite nonnegative duration and receives a NumPy RNG
derived from the run seed, assignment ID, and phase. For programmatic use, pass
it directly to `make_simulation_plan()`. The generator uses the shared
`FedBuffScheduleState` for reservations, refill limits, and publication counts.
To change the participation policy, emit an ordered FedBuff simulation plan from your own
generator. FedBuff preflights the resulting JSON against the workflow before training.

### Visualize a plan before running it

For a small, runnable comparison that defines two delay policies, saves their
plans, plots their timelines, and checks staleness, see the
[simulation plan notebook](simulation_plan_tutorial.ipynb).

Install the optional Matplotlib dependency and run this from `research/fedrevive`.

```bash
python -m pip install matplotlib
python plot_plan.py plan.json plan.png --first-assignment 0 --limit 30
```

The chart shows virtual-time download, training, and upload phases for timed
plans and acceptance positions for fixed plans. Faded spans show phases still
open at the displayed plan boundary. Use `--first-assignment` to inspect later
reservations by zero-based assignment ID. In Python, import
`plot_simulation_plan` from `plot_plan` to get a Matplotlib figure from a plan
dictionary or JSON path. FedBuff's preflight checks feasibility against the
configured recipe.

Timed plans with explicit `base_versions` and `retain_artifacts: false` show a
peak bound for temporary base and upload files over the full plan. The estimate
assumes each accepted upload could be ready as soon as its assignment is
reserved. Physical readiness can lower actual usage. For a size estimate, add
`--base-mib` and `--upload-mib` with the sizes of one serialized base and one
serialized upload. The estimate covers model payloads in the replay workspace.

## Adapt the workflow to another image dataset

1. Update `data.py` to prepare logical shards and class proportions for the
   dataset, then wire the training and evaluation dataset constructors in
   `client.py` and `server.py`. Keep shard names consistent with the manifest
   and any replay plan.
2. Update `model.py` and the model construction used by client training, server
   evaluation, and DFKD together. Use the same parameter shapes across those
   paths. If using the feature-statistics objective, expose the tracked
   features from the model.
3. Adjust the generator output shape, class count, probe input shape, and
   synthetic-data transforms in `dfkd.py` and `update.py` to match the inputs
   and labels used by the model. Run a short check through synthesis and KD
   warmup before comparing experiments.

## Evaluation protocol

For direct comparison under different settings, every reported point is a
centralized evaluation of the global model on the same official CIFAR-10 test
set. Clients do not evaluate global models. This avoids requiring every site to
evaluate every asynchronous version, which would interrupt asynchronous
progress and make the evaluation load method-dependent.

FedAvg is evaluated after each global version. FedBuff and FedRevive are
evaluated every ten versions to keep centralized evaluation cost bounded and
consistent between the asynchronous methods. A final evaluation is added only
when the last version was not already evaluated.
Because progression uses sampled simulated time, centralized evaluation changes
host runtime but not client completion order or simulated time.

The server writes `accuracy_history.json`, `results.json`, a final model, DFKD
pool checkpoints, and TensorBoard events in the NVFlare run directory.

## Results

Figures 1–3 show historical runs with seed 10 and the pre-migration Collab
workflow. Both FedRevive configurations used teacher-mean synthesis targets
and the earlier warmup and KD sampling rules. The paper reports averages over
three seeds.

On CIFAR-10 with seed 10, FedRevive accepted the same sequence of client updates
before and after the refactor. After 250 global model updates, test accuracy
was 20.89% before and 20.76% after. [Run details and code revisions](https://github.com/NVIDIA/NVFlare/issues/5572)

### Default delay schedule

Figure 1 shows all three method presets over 200 simulated-time units.

![FedAvg, FedBuff, and FedRevive under the default delay schedule](figs/figure_1.png)

| Method | Versions at stop | Final accuracy | Best accuracy |
|---|---:|---:|---:|
| FedAvg | 28 | 0.4022 | 0.4056 |
| FedBuff | 6,343 | 0.6111 | 0.6659 |
| FedRevive | 12,687 | 0.7462 | 0.7566 |

### Shifted delay schedule

Figure 2 shows FedBuff and FedRevive over approximately 100 simulated-time
units after only the delay schedule is changed. FedBuff exhibits large
fluctuations and reduced accuracy, while FedRevive remains stable under the
shifted arrival process. This FedRevive run reached the former 50,000-version
safety limit at simulated time 97.43; the example now defaults to a
100,000-version ceiling so the simulated-time budget remains the normal stop
condition for future runs.

![FedBuff and FedRevive under the shifted delay schedule](figs/figure_2.png)

| Method | Versions at stop | Time at stop | Final accuracy | Best accuracy |
|---|---:|---:|---:|---:|
| FedBuff | 25,662 | 100.00 | 0.3019 | 0.4886 |
| FedRevive | 50,000 | 97.43 | 0.8025 | 0.8253 |

### FedRevive configuration options

Figure 3 compares server-estimated class proportions using 64 Gaussian probes
and synthesis every ten versions with true histograms and synthesis every
eligible version.
Both runs use seed 10 and the same 1,270 centralized evaluation points, model
versions, and simulated arrival times.

![FedRevive configuration comparison](figs/figure_3.png)

| Class-proportion source | Generation interval | Final accuracy | Best accuracy | Final 51-evaluation mean |
|---|---:|---:|---:|---:|
| True histogram | 1 | 0.7612 | 0.7712 | 0.7483 |
| Estimated (64 probes) | 10 | 0.7462 | 0.7566 | 0.7376 |

The raw accuracy curves have a Pearson correlation of 0.9986 and a pointwise
mean absolute difference of 0.0091. Thus, the lightweight estimated setting
closely follows the true-histogram trajectory while avoiding client label
statistics and reducing synthesis frequency.

### FedRevive delay planner comparison

We ran FedRevive for 1,200 publications with each offline planner. All three
runs used the same CIFAR-10 shards, setup and run seed 10, two physical workers,
and a logical concurrency limit of 100. The buffer size and refill threshold
were both one. The server estimated class proportions with 64 probes and
generated synthetic images every ten versions using teacher-mean targets.
FedBuff verified the accepted updates against each run's own plan.

![FedRevive test accuracy by publication and simulated time for the three delay planners](figs/planner_accuracy.png)

| Planner | Phase delays | Simulated time | Wall time | Final accuracy |
|---|---|---:|---:|---:|
| [Standard](schedule_standard.py) | Paper defaults | 19.05 s | 56m 51s | 37.31% |
| [Shifted](schedule_shifted.py) | Log-normal training delays ($\sigma=0.6$) | 19.45 s | 58m 07s | 32.65% |
| [Simple](schedule_simple.py) | Uniform delays in all phases | 18.42 s | 57m 44s | 34.06% |

Wall times were measured sequentially on one RTX 6000 Ada. The plan previews
show assignments 100–111. Each full plan has a bound of 200 temporary payload
files, or about 8.33 GiB. The estimate uses 42.65 MiB per serialized base or
upload, rounded up from the run's payloads.

<details>
<summary>Plan timelines and temporary storage bounds</summary>

**Standard planner**

![Standard plan timeline and peak temporary payload estimate](figs/plan_standard.png)

**Shifted planner**

![Shifted plan timeline and peak temporary payload estimate](figs/plan_shifted.png)

**Simple planner**

![Simple plan timeline and peak temporary payload estimate](figs/plan_simple.png)

</details>

## License

This contribution is provided under the repository's Apache License 2.0. It
does not copy third-party implementation code, pretrained models, or assets.
It uses PyTorch and TorchVision under their BSD-style license, Kornia and
TensorBoard under Apache License 2.0, and downloads the
[CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html) through
TorchVision. Those dependencies and data retain their respective terms.

## Repository layout

```text
fedrevive/
├── README.md
├── figs/
│   ├── figure_1.png
│   ├── figure_2.png
│   └── figure_3.png
├── requirements.txt
├── prepare_data.py
├── data.py
├── model.py
├── client.py
├── server.py             # Model loader, operations, evaluation observer
├── schedule_standard.py  # Standard paper planner and delay sampler
├── schedule_shifted.py   # Log-normal and measured-delay examples
├── schedule_simple.py    # Minimal uniform-delay example
├── plot_plan.py          # Inspect a plan and its storage bound offline
├── update.py             # Optional FedRevive update transform
├── fedrevive.py
├── dfkd.py
├── job.py
└── trace_resources.py
```

## Citation

```bibtex
@misc{askin2025fedrevive,
  title         = {Reviving Stale Updates: Data-Free Knowledge Distillation for Asynchronous Federated Learning},
  author        = {Baris Askin and Holger R. Roth and Zhenyu Sun and Carlee Joe-Wong and Gauri Joshi and Ziyue Xu},
  year          = {2025},
  eprint        = {2511.00655},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2511.00655}
}
```

Research projects under `research/` are community contributions and are not
maintained by the NVIDIA FLARE team after contribution.
