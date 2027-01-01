# Receive Collab tensor replies on disk

Compare eager and file-backed replies from two PyTorch trainers. The server
weights each model update by the trainer's local step count and gives
each control update equal weight. The job runs on CPU with synthetic values
using the Collab API and the Recipe API simulator.

## Install

Use a virtual environment. If you have the NVFlare examples CLI, download
the example and enter its folder.

```bash
nvflare examples get collab-tensor-reply-offload
cd collab-tensor-reply-offload
```

From the downloaded folder or the example folder in a source checkout, run

```bash
python -m pip install -r requirements.txt
```

See the [NVFlare installation guide](https://nvflare.readthedocs.io/en/main/installation.html)
for other installation options.

## Code Structure

- [job.py](job.py) contains the trainers, coordinator, and simulator entry point.

## Client Code

`Trainer.train` accepts a regular tensor dictionary. The two trainers use
one and three local steps respectively. Both return the same three keys in
either mode.

```python
@collab.publish
def train(self, weights):
    assert all(isinstance(value, torch.Tensor) for value in weights.values())
    steps = collab.get_app_prop("steps")
    return {
        "weights": {name: value + 2 * steps for name, value in weights.items()},
        "control_delta": {name: torch.full_like(value, -steps) for name, value in weights.items()},
        "num_steps": steps,
    }
```

## Server-Side Workflow

`Coordinator.collect` sets the receive policy on the group call. The blocking
snapshot lets the coordinator apply a different reducer to each field.

```python
replies = collab.clients(enable_tensor_disk_offload=offload).train(weights)
```

The `aggregate` function in [job.py](job.py) uses the same two weighted
aggregation helpers for eager tensors and disk references.

```python
def aggregate(replies):
    weights = WeightedAggregationHelper()
    controls = WeightedAggregationHelper()
    for site, row in replies:
        weights.add(row["weights"], weight=row["num_steps"], contributor_name=site, contribution_round=0)
        controls.add(row["control_delta"], weight=1, contributor_name=site, contribution_round=0)
    return weights.get_result(), controls.get_result()
```

The coordinator checks that offloaded replies have readable backing files.
It drops the snapshot after aggregation and verifies that the scratch files
are gone.

## Job Recipe Code

`make_recipe` sets a local step count for each site and registers the named
`checkpoint` object for the peer pull. `main` runs the recipe with
`SimEnv(clients=recipe.configured_sites(), workspace_root=args.workspace)`.

## Run Job

```bash
python job.py
```

The default compares eager and disk-backed replies for one synthetic round
each, with 65,536 float32 values per tensor and two clients. The offloaded run
also checks a client pulling from the server and from another client. The
client forwards a file-backed checkpoint back to the server.

## Output

Look for `Eager and offloaded aggregation agree` and
`Job Status FINISHED:COMPLETED`. Each weight is `15.0` and each averaged
control change is `-2.0`. The client pulls report `42` from the server and
`3` from the peer. The default simulator workspace is
`/tmp/nvflare/collab/reply_offload/collab_reply_compare`.

Each phase prints receiver RSS, tensor payload bytes, scratch bytes, receive
time, and aggregation time. The RSS samples describe the simulator server
process at those points. Aggregation still produces two complete dictionaries
in memory.

## Customize the Run

To measure each receive mode in its own simulator process, run each mode
separately. This example sends 64 MiB of raw reply tensor data per run across
the two sites.

```bash
python job.py --mode eager --elements 4194304
python job.py --mode offload --elements 4194304
```

Use `--workspace` to choose the simulator output directory.

## Next Steps

The same call option works with the original
[CIFAR-10 SCAFFOLD workflow](https://github.com/NVIDIA/NVFlare/blob/main/examples/advanced/collab/pt_cifar10/scaffold/server.py). The Collab API
guide describes supported reply layouts and reference lifetime.
