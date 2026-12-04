# Async with reproducible simulation

This dataset-free companion to the [basic NumPy FedBuff example](../numpy_async/README.md)
shows the complete `FedBuffRecipe` + `FedBuffSimEnv(simulation_plan=...)` path. It uses
small NumPy models so replay can be checked without downloading a dataset or
installing PyTorch.

`job.py` constructs an ordinary `FedBuffRecipe` and runs it with
`FedBuffSimEnv`, which carries the plan from `make_plan()`: a fixed acceptance
order or virtual timing. The workflow replays it through the same async
execution adapter it uses for live arrivals. The recipe itself has no plan, so
it runs unchanged in `SimEnv` or `ProdEnv` with live arrivals, and an exported
job is always live. No example-specific recipe subclass or scheduler is required.

## Install

Create and activate a virtual environment, then install NVFlare:

```bash
# Stable installation
python -m pip install nvflare
```

Get the example with `nvflare examples get collab-numpy-async-reproducible`,
then enter `collab-numpy-async-reproducible/collab/numpy_async_reproducible`.
From a source checkout, install that checkout in editable mode instead, so the
example and NVFlare revision stay aligned:

```bash
git clone https://github.com/NVIDIA/NVFlare.git
cd NVFlare
python -m pip install -e .
cd examples/advanced/collab/fedbuff/numpy_async_reproducible
```

The example has no other dependencies; only the optional
[PyTorch seed helpers](#pytorch-seed-helpers) need PyTorch. For other
installation options, see the
[NVFlare installation guide](https://nvflare.readthedocs.io/en/main/installation.html).

## Code Structure

```text
numpy_async_reproducible/
├── job.py            # make_recipe(), make_plan() and the FedBuffSimEnv entry point
├── components.py     # Seeded client, model loader and final-weights observer
├── model.py          # NumPy model operations
├── seed_policy.py    # Independent seed streams from the run seed
├── pt_seed.py        # Optional PyTorch seed helpers
└── README.md
```

## Model

The model is a dictionary of NumPy arrays. `NumpyModelLoader` in
[`components.py`](components.py) supplies the initial weights, and
`NumpyModelOps` in [`model.py`](model.py) handles model arithmetic. The NumPy
model operations are example code and can be replaced for another task.

## Client Code

`SeededNumpyClient.train()` in [`components.py`](components.py) applies the
supplied plan seed; without a plan it derives the same seed locally:

```python
class SeededNumpyClient:
    @collab.publish
    def train(self, assignment_ids, model_version, global_model, logical_assignments, train_seeds=None):
        site = collab.site_name
        identity = assignment_ids[site]
        logical_name = logical_assignments[site]
        # A plan supplies its explicit seed. Live runs use the same independent
        # seed stream without needing a simulator-specific client protocol.
        seed = (
            train_seeds[site]
            if train_seeds is not None
            else SeedPolicy(collab.get_app_prop("run_seed")).seed(
                "train", assignment_id=identity, logical_name=logical_name
            )
        )
        rng = SeedPolicy(seed).numpy_rng("local_update")
        updated = {key: value + rng.normal(size=value.shape).astype(value.dtype) for key, value in global_model.items()}
        return (
            updated,
            {},
            {
                "assignment_id": identity,
                "model_version": model_version,
                "logical_name": logical_name,
                "train_seed": seed,
            },
        )
```

`SeedPolicy` derives independent seed streams from the run seed, assignment ID,
and logical name. A client with persistent data or optimizer state must separate
or reset it by logical name.

## Job Recipe Code

The complete program is in [job.py](job.py). Its essential wiring, run from the
example folder, is:

```python
from job import make_plan, make_recipe
from nvflare.collab import FedBuffSimEnv

recipe = make_recipe(run_seed=10)  # FedBuffRecipe
run = recipe.execute(FedBuffSimEnv(num_clients=2, simulation_plan=make_plan(run_seed=10, mode="fixed")))
```

`make_recipe()` builds a `FedBuffRecipe` with the client, `NumpyModelLoader`,
`FinalWeightsObserver` and `NumpyModelOps`. `FedBuffRecipe` provides the server
workflow, so the example needs no custom server code; the
[FedBuff recipe guide](../../../../../docs/user_guide/data_scientist_guide/fedbuff_recipe.rst)
describes it. `make_plan()` lists logical
names, acceptance IDs, and per-assignment training seeds. The recipe and plan
can be imported independently for experiments.

## Run Job

From this directory:

```bash
python job.py --num-clients 2 --run-seed 10
```

| Setting | Default |
| --- | --- |
| Physical simulator clients | 2 |
| Run seed | 10 |
| Plan mode | `fixed` |
| Logical assignments | 4 (`alice`, `bob`, `bob`, `alice`) |
| Acceptance order | `[1, 0, 2, 3]` |
| Workspace root | `/tmp/nvflare/collab` |

The run uses four logical assignments with acceptance order `[1, 0, 2, 3]`. It
starts with `alice` and `bob`; `bob` is assigned again only after `bob`'s first
result is accepted, and likewise for `alice`. This preserves the
active-logical-client eligibility rule even when one physical worker executes
both clients.

## Output

The FedBuff workflow saves the plan as `simulation_plan.json` and writes `assignments.jsonl`,
`dispatch.jsonl`, `accepted.jsonl`, retained `models/` and `results/`, and
`run.jsonl` under
`<workspace-root>/collab_numpy_async_reproducible/server/simulate_job/simulation/`.
Timed runs also write `phases.jsonl`. The observer saves `final_weights.npy` in
the server run directory. Use a fresh workspace root for independent runs.
These artifacts are run evidence; they are not restart checkpoints.

## Customize the Run

See all options:

```bash
python job.py --help
```

Compare physical worker counts and use a timed plan with separate workspace roots:

```bash
python job.py --num-clients 1 --run-seed 10 \
  --workspace-root /tmp/nvflare/collab-replay-one-worker
python job.py --plan-mode timed --num-clients 2 \
  --workspace-root /tmp/nvflare/collab-replay-timed
```

Assignment bases and final weights should match between the one-worker run and
the default two-worker run; physical dispatch records may differ. The timed
command uses explicit logical starts and constant download, train, and upload
delays on a virtual clock. In timed mode, `make_plan()` replaces acceptance IDs
with starts, delay profiles, and a horizon. Its horizon is 8, after all four
planned uploads.

## Export and Deploy

From this directory:

```bash
python -c "from job import make_recipe; make_recipe().export('/tmp/nvflare/jobs/job_config')"
```

The exported job is written under
`/tmp/nvflare/jobs/job_config/collab_numpy_async_reproducible`. It never
contains a simulation plan and runs with live arrivals.

## Reproducibility limits

A fixed plan controls acceptance, not client training kernels; matching weights
also requires deterministic client computations and data loading.

## PyTorch seed helpers

For a PyTorch client, `pt_seed.py` offers `torch_seed_scope()` and
`seed_worker()`. The client must call them with the assignment's `train_seed`;
importing the helpers alone has no effect. The scope restores Python, NumPy,
and PyTorch RNG states after training. CPU mode does not initialize CUDA; list
every GPU used explicitly. Recreate loader workers when assignment seeds change.
These helpers do not guarantee deterministic kernels or equality across
devices and software versions.

## Next Steps

The [reproducible simulation guide](../../../../../docs/user_guide/data_scientist_guide/reproducible_simulation.rst)
describes plan validation, timing, evidence, and determinism limits. The
[FedBuff recipe guide](../../../../../docs/user_guide/data_scientist_guide/fedbuff_recipe.rst)
describes the client protocol and model operations. The
[reproducible CIFAR-10 example](../pt_async_cifar10_reproducible/README.md)
applies the same plans to PyTorch training.
