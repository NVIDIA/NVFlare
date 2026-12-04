# Asynchronous FL with FedBuff and the Collab API

This example implements online buffered asynchronous federated learning on
CIFAR-10. Client jobs remain active across global-model updates, and the
server aggregates each full update buffer using FedBuff.

## Install

Create and activate a virtual environment. Get the example and enter its folder:

```bash
nvflare examples get collab-pt-async
cd collab-pt-async/collab/pt_async_cifar10
```

Add the PT extra to the same released NVFlare package that
provided the example, then install its remaining dependencies:

```bash
# Stable installation
python -m pip install "nvflare[PT]"

python -m pip install -r requirements.txt
```

If you are working from a source checkout instead, install that checkout in
editable mode so the example and NVFlare revision stay aligned:

```bash
git clone https://github.com/NVIDIA/NVFlare.git
cd NVFlare
python -m pip install -e ".[PT]"
cd examples/advanced/collab/fedbuff/pt_async_cifar10
python -m pip install -r requirements.txt
```

For other installation options, see the
[NVFlare installation guide](https://nvflare.readthedocs.io/en/main/installation.html).

## Code Structure

```text
pt_async_cifar10/
├── async_aggregator.py  # CIFAR model, evaluation, and artifact hooks
├── trainer.py           # Published client-side local training
├── model.py             # FedAvg ModerateCNN, state and arithmetic helpers
├── cifar10_data.py      # Local CIFAR-10 download and Dirichlet splitter
├── prepare_data.sh      # Standalone CIFAR-10 download entry point
├── job.py               # FedBuffRecipe CLI and simulator wiring
└── requirements.txt
```

## Data

This example uses the [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)
dataset, downloaded to `/tmp/cifar10` by the preparation step.

`job.py` calls the included `split_and_save()` function. The defaults
create eight non-overlapping Dirichlet shards with
alpha 0.5 and seed 0 at:

```text
/tmp/cifar10_splits/cifar10_fedavg_8sites_alpha0.50_seed0/
├── site-1.npy
├── site-2.npy
└── ...
```

Use `--alpha` and `--split-seed` to change that partition; see
[Customize the Run](#customize-the-run).

## Model

The workflow uses the same `ModerateCNN` as the existing CIFAR-10 FedAvg
example. Every client trains from the exact global-model snapshot attached to
its assignment. An update can therefore be stale when it returns after newer
global versions have already been created.

## Client Code

`Cifar10Trainer.initialize()` uses `@collab.init` to load the prepared dataset
once. `Cifar10Trainer.train()` uses `@collab.publish`, which exposes local
training to the server's matching `collab.get_clients(...).train(...)` call.
Its signature in [`trainer.py`](trainer.py) is:

```python
    # @collab.publish exposes this method to the server's nonblocking
    # collab.get_clients(...).train(...) calls.
    @collab.publish
    def train(
        self,
        assignment_ids: dict[str, int],
        model_version: int,
        global_model: dict[str, torch.Tensor],
        logical_assignments: dict[str, str],
    ):
```

Each response contains the trained model, metrics, assignment ID, and base
model version. Each physical client retains its optimizer, learning-rate
scheduler, data loader, and corresponding `site-<N>` shard across assignments.
The cosine schedule reaches its minimum after `--total-client-rounds`
assignments and remains there if asynchronous refill gives a faster client
additional assignments.

## Job Recipe Code

`job.py` constructs a `FedBuffRecipe` with a published client trainer,
`Cifar10ModelLoader`, `PTModelOps`, and a CIFAR evaluation/artifact observer. The recipe owns
assignment tracking, client concurrency, buffering and refill, and step-weighted buffered aggregation.
`async_aggregator.py` contains the model loader and observer. `recipe.execute(SimEnv(...))` starts the requested physical
simulator clients. The recipe in [`job.py`](job.py):

```python
recipe = FedBuffRecipe(
    name=JOB_NAME,
    model_loader=Cifar10ModelLoader(setup_seed=args.setup_seed, run_seed=args.run_seed),
    observer=observer,
    model_ops=PTModelOps(),
    num_rounds=args.num_rounds,
    concurrency=concurrency,
    buffer_size=args.buffer_size,
    min_open_slots=args.min_open_slots,
    server_lr=args.server_lr,
    weight_metric="num_steps",
    call_timeout=args.call_timeout,
    client=client,
    min_clients=args.num_clients,
    sync_task_timeout=600,
    max_call_threads_for_server=max(8, args.num_clients),
    max_call_threads_for_client=max(100, args.num_clients),
)
```

`FedBuffRecipe` provides the server workflow, so the example needs no custom
server code. It runs the shared `FedBuffWorkflow.execute()` entry point, marked
with `@collab.main`. `Cifar10ModelLoader` supplies the initial model, and
`Cifar10Observer` supplies evaluation and artifact hooks. The shared workflow:

1. fills the configured active-client slots;
2. invokes selected clients with a nonblocking Collab group call;
3. handles successful responses in arrival order;
4. refills when at least `min_open_slots` client slots are open;
5. creates a new global version whenever `buffer_size` updates are buffered; and
6. leaves other jobs active on the model versions they originally received.

The server computes each client delta relative to that assignment's base
model, weights updates by local training steps, and applies the FedBuff average
with `--server-lr` to match the existing FedAvg example.

## Prepare Data

Use the included preparation script to download the dataset to `/tmp/cifar10`:

```bash
./prepare_data.sh
```

Prepare the data once before the run, so simulated clients do not download it
at the same time. `job.py` then creates the client shards described under
[Data](#data).

## Run Job

Run the default FedBuff configuration with eight active clients and buffer size four:

```bash
python job.py \
    --num-clients 8 \
    --alpha 0.5 \
    --split-seed 0 \
    --concurrency 8 \
    --buffer-size 4 \
    --min-open-slots 1 \
    --num-rounds 100
```

| Setting | Default |
| --- | --- |
| Physical simulator clients | 8 |
| Active clients (`--concurrency`) | 8 |
| Buffer size | 4 |
| Minimum open slots | 1 |
| Global aggregations (`--num-rounds`) | 100 |
| Data partition | 8 Dirichlet shards, alpha 0.5, split seed 0 |
| Local training | Batch size 64, 4 epochs, learning rate 0.05 |
| Workspace root | `/tmp/nvflare/collab` |

`--num-rounds` counts global aggregations, not dispatches. The defaults match
the referenced eight-client, 50-round FedAvg baseline's 400 accepted-update
budget.

## Output

The simulation workspace is
`/tmp/nvflare/collab/collab_pt_async_cifar10`. The server run directory
contains:

- `eval_snapshots/model_version_<N>.pt`
- `accuracy_history.json`
- `schedule.jsonl`
- `final_model/global_model.pt`
- `tensorboard/`

Additional round checkpoints are optional and controlled by
`--checkpoint-interval`.

View metrics with:

```bash
tensorboard --logdir /tmp/nvflare/collab/collab_pt_async_cifar10
```

## Customize the Run

See all options:

```bash
python job.py --help
```

The execution policy has three independent parameters:

| CLI argument | Meaning |
|---|---|
| `--concurrency` | Maximum concurrent client assignments |
| `--buffer-size` | Returned updates required to create a global model version |
| `--min-open-slots` | Free client slots required before replacement work is dispatched |

Aggregation happens before dispatch when a response reaches both the buffer
size and refill threshold. Replacement work therefore receives the newly
published model.

| Configuration | Behavior |
|---|---|
| `min_open_slots=1` | FedBuff: refill each completed slot immediately |
| `min_open_slots=buffer_size<concurrency` | Aggregate and refill in batches while other clients remain active |
| `min_open_slots=buffer_size=concurrency` | Synchronous FedAvg-style rounds |

The [FedBuff paper](https://proceedings.mlr.press/v151/nguyen22b/nguyen22b.pdf)
distinguishes concurrency from buffer size and uses K for buffer size. This
example uses full parameter names. The configurable refill threshold is an
implementation extension beyond immediate refill.

`concurrency` also sets the initial client-training parallelism. It may
be smaller than `--num-clients`, but cannot exceed available physical clients.

Use `--alpha` and `--split-seed` to change the data partition. Keeping their
defaults makes the Collab and existing FedAvg jobs consume the exact same
eight shards.

## Export and Deploy

From this directory:

```bash
python -c "
from job import DEFAULT_DATA_ROOT, define_parser, make_recipe
args = define_parser().parse_args([])
args.data_root = DEFAULT_DATA_ROOT
args.train_idx_root = '/tmp/cifar10_splits/cifar10_fedavg_8sites_alpha0.50_seed0'
make_recipe(args).export('/tmp/nvflare/jobs/job_config')
"
```

The exported job is written under `/tmp/nvflare/jobs/job_config/collab_pt_async_cifar10`.
Each site must have the CIFAR-10 data and its shard at the configured paths.

## Synchronous FedAvg comparison

Set `concurrency=buffer_size=min_open_slots` to give this Collab workflow the same scheduling boundary as the
[standard CIFAR-10 FedAvg example](../../../cifar10/pt/cifar10-sim/cifar10_fedavg/README.md):

The following configurations consume the same number of accepted client
updates, which makes them a useful first comparison:

| Workflow | Active clients | Buffer size | Minimum open slots | Global aggregations | Accepted updates |
|---|---:|---:|---:|---:|---:|
| FedBuff | 8 | 4 | 1 | 100 | 400 |
| Synchronous | 8 | 8 | 8 | 50 | 400 |

The shared splitter creates the same eight shards used by the existing
example. The Collab workflow also uses the same `ModerateCNN`, fixed
site-to-shard mapping, augmentation and normalization, batch size 64, four
local epochs, SGD with momentum, cosine learning-rate schedule, and
step-weighted aggregation.

```bash
# FedBuff: 4 updates/version x 100 versions = 400 updates.
python job.py \
    --num-clients 8 \
    --alpha 0.5 \
    --split-seed 0 \
    --concurrency 8 \
    --buffer-size 4 \
    --min-open-slots 1 \
    --num-rounds 100 \
    --total-client-rounds 50 \
    --workspace-root /tmp/nvflare/collab-fedbuff

# Synchronous: 8 updates/round x 50 rounds = 400 updates.
python job.py \
    --num-clients 8 \
    --alpha 0.5 \
    --split-seed 0 \
    --concurrency 8 \
    --buffer-size 8 \
    --min-open-slots 8 \
    --num-rounds 50 \
    --total-client-rounds 50 \
    --workspace-root /tmp/nvflare/collab-sync
```

In synchronous mode, all eight jobs receive one version, all eight must
complete to fill the buffer, and only then are eight jobs dispatched with the
next version.

### Evaluation for direct comparison

For direct comparison under different settings, every global model version
must be scored on the same evaluation population. Evaluating on whichever
client happens to receive an asynchronous version is not comparable: different
versions can be evaluated by different sites, and broadcasting every version
to every site would introduce a synchronization barrier into FedBuff.

The workflow therefore uses the union CIFAR-10 test set on the server. During
training, the server only snapshots each global version; it does not run
evaluation concurrently with client training. After training is complete, the
server evaluates every saved version on that common test set. Deferring
evaluation prevents evaluation work from changing client completion order,
open-slot timing, staleness, or the asynchronous participation sequence.

## Seeds and arrival timing

`--split-seed` controls the prepared shards; `--setup-seed` controls initial
model weights. `--run-seed` sets the server-side RNG after model setup. Client
training uses ordinary persistent loaders, optimizer and scheduler state; this
example does not impose per-assignment RNG scopes or replay.

Actual arrivals depend on training and RPC timing. `schedule.jsonl` records the
observed assignment IDs, physical/logical clients and base versions.

## Next Steps

See the [FedBuff recipe guide](../../../../../docs/user_guide/data_scientist_guide/fedbuff_recipe.rst)
for configuration, client contracts, observer hooks, and component scope.
For plan-driven replay and assignment seed helpers, see the separate
[reproducible CIFAR-10 example](../pt_async_cifar10_reproducible/README.md).
The [NumPy replay example](../numpy_async_reproducible/README.md) provides a
small dataset-free path through the same shared execution adapter.
