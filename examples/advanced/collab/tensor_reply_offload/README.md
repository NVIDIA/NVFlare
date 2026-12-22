# Receive Collab tensor replies on disk

Compare eager and file-backed replies from two PyTorch trainers. The server
reuses the CIFAR-10 Collab reducer to average weights by local steps and
average control changes uniformly. The job runs on CPU with synthetic values
using the Collab API and the Recipe API simulator.

## Install

Use a virtual environment in a source checkout. From this example folder,
install NVFlare with its PyTorch extra.

```bash
python -m pip install -e "../../../..[PT]"
```

## Code Structure

- [job.py](job.py) contains the trainers, coordinator, and simulator entry point.
- The [CIFAR-10 aggregation helper](../pt_cifar10/aggregation.py) applies both
  averaging rules.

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

```python
averaged = aggregate_result(replies, "weights", 0)
control = aggregate_result(replies, "control_delta", 0, weight_by_steps=False)
```

The coordinator checks that offloaded replies have readable backing files.
It drops the snapshot after aggregation and verifies that the scratch files
are gone.

## Job Recipe Code

`make_recipe` sets a local step count for each site and registers the named
`checkpoint` object for the peer pull. `main` runs the recipe with
`SimEnv(clients=recipe.configured_sites(), workspace_root=args.workspace)`.

## Run Job

From this folder, put the `examples/advanced` directory on `PYTHONPATH` so
the simulator workers can also import the existing reducer.

```bash
PYTHONPATH="$(cd ../.. && pwd)${PYTHONPATH:+:$PYTHONPATH}" python job.py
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
export PYTHONPATH="$(cd ../.. && pwd)${PYTHONPATH:+:$PYTHONPATH}"
python job.py --mode eager --elements 4194304
python job.py --mode offload --elements 4194304
```

Use `--workspace` to choose the simulator output directory.

## Next Steps

The same call option works with the original
[CIFAR-10 SCAFFOLD workflow](../pt_cifar10/scaffold/server.py). The Collab API
guide describes supported reply layouts and reference lifetime.
