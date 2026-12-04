# Reproducible asynchronous CIFAR-10

This companion to [asynchronous CIFAR-10](../pt_async_cifar10/README.md)
trains the same ModerateCNN on Dirichlet CIFAR-10 shards with a standard
`FedBuffRecipe`. This example passes the fixed-order or timed plan to
`FedBuffSimEnv` (`simulation_plan=`), and the workflow replays it through the
same execution adapter it uses for live arrivals. The recipe has no plan, so
an exported job never contains one.

## Install

Create and activate a virtual environment. Get the example and enter its folder:

```bash
nvflare examples get collab-pt-async-reproducible
cd collab-pt-async-reproducible/collab/pt_async_cifar10_reproducible
```

Install the same requirements as the basic example:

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
cd examples/advanced/collab/fedbuff/pt_async_cifar10_reproducible
python -m pip install -r requirements.txt
```

For other installation options, see the
[NVFlare installation guide](https://nvflare.readthedocs.io/en/main/installation.html).

## Code Structure

```text
pt_async_cifar10_reproducible/
├── job.py               # make_recipe(), make_plan() and the FedBuffSimEnv entry point
├── trainer.py           # Seeded client training with a per-assignment loader and optimizer
├── async_aggregator.py  # CIFAR model loader, evaluation, and artifact hooks
├── model.py             # ModerateCNN, state and arithmetic helpers
├── cifar10_data.py      # Local CIFAR-10 download and Dirichlet splitter
├── seed_policy.py       # Independent seed streams from the run seed
├── pt_seed.py           # PyTorch seed scope and loader-worker seeding
├── prepare_data.sh      # Standalone CIFAR-10 download entry point
└── requirements.txt
```

The folder includes its CIFAR model, data splitter, evaluator, and trainer so
the catalog download works independently of the basic example.

## Data

This example uses the [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)
dataset, downloaded to `/tmp/cifar10` by the preparation step. `job.py` splits
it into Dirichlet shards, one per logical client: eight by default
(`--num-logical-clients`), with alpha 0.5 (`--alpha`) and split seed 0
(`--split-seed`), under `/tmp/cifar10_splits/`. The trainer selects a shard by
logical client name, so the same logical client trains on the same shard
whichever physical worker runs it.

## Model

The example trains the same ModerateCNN as the
[basic example](../pt_async_cifar10/README.md#model), defined in
[`model.py`](model.py). `Cifar10ModelLoader` in
[`async_aggregator.py`](async_aggregator.py) creates the initial weights from
`--setup-seed`.

## Client Code

The trainer accepts the plan's per-assignment seed, selects data by logical
client name, and creates a fresh loader and optimizer for each assignment. Its
published method in [`trainer.py`](trainer.py) starts with:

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
        train_seeds: dict[str, int] | None = None,
    ):
        started = time.time()
        if collab.is_aborted:
            self.logger.info(f"[{collab.site_name}] training aborted")
            return None

        physical_name = collab.site_name
        logical_name = logical_assignments.get(physical_name, physical_name)
        assignment_id = assignment_ids[physical_name]
        seed = (
            train_seeds[physical_name]
            if train_seeds is not None
            else SeedPolicy(self.run_seed).seed("train", assignment_id=assignment_id, logical_name=logical_name)
        )
```

That reset makes the result independent of which physical worker runs a
logical assignment. It differs from the basic example's persistent per-site
optimizer and cosine scheduler. The learning rate here follows a deterministic
assignment-index cosine schedule.

## Job Recipe Code

From the example folder:

```python
from job import make_plan, make_recipe, define_parser, prepare_splits
from nvflare.collab import FedBuffSimEnv

args = define_parser().parse_args([])
args.train_idx_root = prepare_splits(args.num_logical_clients, args.alpha, args.split_seed)
recipe = make_recipe(args)
run = recipe.execute(FedBuffSimEnv(num_clients=2, simulation_plan=make_plan(args)))
```

`make_recipe()` builds a standard `FedBuffRecipe` with the trainer,
`Cifar10ModelLoader`, `Cifar10Observer` and `PTModelOps`. `FedBuffRecipe`
provides the server workflow, so the example needs no custom server code; see
the [basic example](../pt_async_cifar10/README.md#job-recipe-code) for its steps. `make_plan()`
supplies `num_rounds * buffer_size` logical assignments and training seeds. The
fixed order is compatible with the active logical-client rule: a client is
assigned again only after its earlier result is accepted.

## Prepare Data

Download CIFAR-10 to `/tmp/cifar10`:

```bash
./prepare_data.sh
```

Prepare the data once before the run, so simulated clients do not download it
at the same time. `job.py` then creates the logical client shards described
under [Data](#data).

## Run Job

After preparing the data, run a short replay:

```bash
python job.py --num-rounds 1 --aggregation-epochs 1
```

| Setting | Default |
| --- | --- |
| Physical simulator clients | 2 |
| Logical clients (CIFAR shards) | 8 |
| Logical assignments in flight (`--concurrency`) | All shards (8) |
| Buffer size | 4 |
| Minimum open slots | 1 |
| Global publications (`--num-rounds`) | 100 |
| Plan mode | `fixed` |
| Device | `cpu` |
| Workspace root | `/tmp/nvflare/collab` |

The CLI prepares eight logical CIFAR shards by default and runs them on two
physical simulator clients with eight logical assignments in flight. The
fixed plan swaps the first two accepted IDs; later IDs are accepted in order.

## Output

The FedBuff workflow writes `simulation_plan.json`, `assignments.jsonl`, `dispatch.jsonl`,
`accepted.jsonl`, retained `models/` and `results/`, and `run.jsonl`
under `<workspace-root>/<job>/server/simulate_job/simulation/`. Timed runs
also write `phases.jsonl`. The CIFAR observer writes model snapshots,
accuracy history, TensorBoard data, and `final_model/global_model.pt` in
the server run directory.

## Customize the Run

See all options:

```bash
python job.py --help
```

To compare physical worker counts, use separate workspace roots:

```bash
python job.py --num-clients 1 --num-rounds 1 \
  --aggregation-epochs 1 --workspace-root /tmp/nvflare/cifar-replay-one
python job.py --num-clients 2 --num-rounds 1 \
  --aggregation-epochs 1 --workspace-root /tmp/nvflare/cifar-replay-two
```

For a timed plan, use `--plan-mode timed`. Assignments start in logical
batches, with one virtual unit each for download, training, and upload.
`--horizon 2` stops before the first upload; the observer still saves the
initial model as the final model. All started physical calls are drained.

## Export and Deploy

From this directory:

```bash
python -c "
from job import define_parser, make_recipe
args = define_parser().parse_args([])
args.train_idx_root = '/tmp/cifar10_splits/cifar10_fedavg_8sites_alpha0.50_seed0'
make_recipe(args).export('/tmp/nvflare/jobs/job_config')
"
```

The exported job is written under
`/tmp/nvflare/jobs/job_config/collab_pt_async_cifar10_reproducible`. The same
recipe built without a plan can run in `ProdEnv`, where the client derives the seed
from assignment ID and logical name. Production sites must have the prepared
shards at the configured path.

## Reproducibility limits

CPU runs on the same software stack are the intended comparison. Seeds and
server acceptance order do not guarantee identical GPU kernels, results
across library versions, or restart recovery. See the
[simulation guide](../../../../../docs/user_guide/data_scientist_guide/reproducible_simulation.rst)
for the exact replay boundary.

## Next Steps

The [NumPy replay example](../numpy_async_reproducible/README.md) shows the
same plans without a dataset, and the
[FedBuff recipe guide](../../../../../docs/user_guide/data_scientist_guide/fedbuff_recipe.rst)
describes the client protocol and model operations.
