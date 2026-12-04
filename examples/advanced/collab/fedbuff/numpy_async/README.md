# Small FedBuffRecipe example

This NumPy example adds a constant local delta using buffered asynchronous
training. It requires no dataset, PyTorch, or KD components.

## Install

Create and activate a virtual environment, then install NVFlare:

```bash
# Stable installation
python -m pip install nvflare
```

Get the example with `nvflare examples get collab-numpy-async`, then enter
`collab-numpy-async/collab/numpy_async`. From a source checkout, install that
checkout in editable mode instead, so the example and NVFlare revision stay
aligned:

```bash
git clone https://github.com/NVIDIA/NVFlare.git
cd NVFlare
python -m pip install -e .
cd examples/advanced/collab/fedbuff/numpy_async
```

The example has no other dependencies. For other installation options, see the
[NVFlare installation guide](https://nvflare.readthedocs.io/en/main/installation.html).

## Run the example

From this directory:

```bash
python job.py --num-clients 2 --num-rounds 4 --buffer-size 2
```

| Setting | Default |
| --- | --- |
| Simulated clients (and concurrent assignments) | 2 |
| Global publications (`--num-rounds`) | 4 |
| Buffer size | 2 |
| Minimum open slots | 1 |

`--num-rounds` counts global publications; clients may remain in flight across
rounds. Results use the normal Collab run result mechanism. Each successful run
saves `schedule.json` and `final_weights.npy` in the server run directory under
`/tmp/nvflare/simulation/numpy_async`. Actual arrival order depends on execution
timing.

## Code structure

```text
numpy_async/
├── job.py      # Client, model loader, observer, model operations and FedBuffRecipe entry point
└── README.md
```

## Client-side workflow

`ArrayClient` returns the standard `(model, metrics, metadata)` tuple. This is
its published method from [`job.py`](job.py):

```python
class ArrayClient:
    @collab.publish
    def train(self, assignment_ids, model_version, global_model, logical_assignments):
        metadata = {
            "assignment_id": assignment_ids[collab.site_name],
            "model_version": model_version,
            "logical_name": logical_assignments[collab.site_name],
        }
        updated = {key: value + 1 for key, value in global_model.items()}
        return updated, {}, metadata
```

## Server-side workflow

`ArrayModelLoader` supplies initial weights and `ArrayObserver` records results.
`FedBuffRecipe` handles assignments, versions, buffering, and lifecycle;
`NumpyModelOps` handles arithmetic:

```python
recipe = FedBuffRecipe(
    name="numpy_async",
    model_loader=ArrayModelLoader(),
    observer=ArrayObserver(),
    client=ArrayClient(),
    model_ops=NumpyModelOps(),
    num_rounds=num_rounds,
    concurrency=num_clients,
    buffer_size=buffer_size,
    min_open_slots=min_open_slots,
    call_timeout=30,
)
run = recipe.execute(SimEnv(num_clients=num_clients))
```

## Customize the run

See all options:

```bash
python job.py --help
```

`--num-clients`, `--num-rounds`, `--buffer-size` and `--min-open-slots` set the
corresponding `FedBuffRecipe` arguments. See
[the FedBuff recipe guide](../../../../../docs/user_guide/data_scientist_guide/fedbuff_recipe.rst) for independent
imports, observer hooks, weighting, transformations, and failure behavior.

## Export a deployable job

From this directory:

```bash
python -c "from job import make_recipe; make_recipe().export('/tmp/nvflare/jobs/job_config')"
```

The exported job is written under `/tmp/nvflare/jobs/job_config/numpy_async`.

## Next steps

For fixed acceptance, virtual timing and isolated seed streams, use the separate
[reproducible NumPy example](../numpy_async_reproducible/README.md).
