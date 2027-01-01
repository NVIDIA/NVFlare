# Choose a memory cleanup point in a Collab job

Train a small PyTorch regression model with the Collab API and run it locally
with the Recipe API. Compare how long the coordinator keeps the replies,
whether manual cleanup changes host resident set size (RSS), and how much time
it adds. The job uses CPU and generates its own data.

## Install

Use a virtual environment. If you have the NVFlare examples CLI, download
the example and enter its folder.

```bash
nvflare examples get collab-manual-memory
cd collab-manual-memory
```

From the downloaded folder or the example folder in a source checkout, run

```bash
python -m pip install -r requirements.txt
```

See the [NVFlare installation guide](https://nvflare.readthedocs.io/en/main/installation.html)
for other installation options.

## Code Structure

| File | Purpose |
| --- | --- |
| [job.py](job.py) | Model, client training, server aggregation, and job entry point |

## Data

Each client generates 64 feature vectors from a separate fixed seed. The first
32 features, scaled by 0.25, give the regression targets. Both clients use
batches of 32.

## Model

`make_model()` in [job.py](job.py) defines a two-layer network with a ReLU
activation. Each reply contains about 8.3 MiB of float32 weights. The server
seeds the initial model and distributes the current weights in each round.

## Client Code

`Trainer` trains two batches and returns the new weights and a scalar loss.
The local batch loop has finished at this point. The reply, model, and SGD
optimizer with momentum are still in use. The client cleanup point in
[job.py](job.py) measures what cleanup can reclaim around that live state.

```python
collab.log_rss(f"{tag} after local training")
if self.cleanup_client:
    started = time.perf_counter()
    collab.cleanup_memory()
    print(f"{tag} cleanup_ms={(time.perf_counter() - started) * 1000:.1f}", flush=True)
collab.log_rss(f"{tag} before returning reply")
return reply, loss
```

## Server-Side Workflow

`Coordinator.run()` averages the two replies into new tensors. In
[job.py](job.py), the last use of the blocking snapshot is inside
`aggregate()`. Releasing it before the next request reduces how long the
previous replies overlap with the next round's work.

```python
results = collab.clients.train(weights, round_number)
weights, loss = aggregate(results)
collab.log_rss(f"{tag} after aggregation")
if self.mode != "ordinary":
    del results
collab.log_rss(f"{tag} after release point")
```

The following lines in the job time the optional cleanup and log RSS again.
The new global weights stay live across rounds.

## Job Recipe Code

`make_recipe()` in [job.py](job.py) registers the two program roles, assigns
the site seeds, and requires both sites.

```python
recipe = CollabRecipe(
    job_name=f"collab_memory_{mode}{suffix}",
    server=Coordinator(rounds, mode),
    client=Trainer(cleanup_client),
    min_clients=len(SITE_CONFIG),
)
recipe.set_per_site_config(SITE_CONFIG)
```

`main()` runs the recipe with `SimEnv` and the configured site names.

## Run Job

The default runs eight rounds in `drop` mode with client cleanup disabled.
Both clients use SGD with learning rate 0.02 and momentum 0.9. Run once with
each mode from this example's directory. Export the logging variable before
launch so the server and client processes see it at import time.

```bash
export NVFLARE_CLIENT_MEMORY_PROFILE=1
python job.py --mode ordinary
python job.py --mode drop
python job.py --mode cleanup
```

| Mode | Coordinator behavior |
| --- | --- |
| `ordinary` | The round's variable holds the finished snapshot until the next assignment or function return. |
| `drop` | Release the snapshot after aggregation. |
| `cleanup` | Release the snapshot at the same point and call `collab.cleanup_memory()`. |

Set `NVFLARE_CLIENT_MEMORY_PROFILE=0` before launching to suppress RSS
measurements. The comparisons use the same seeds, work, and logging. Run each
mode in a fresh process and repeat if there is noticeable run-to-run variation.

## Output

The default workspace root is `/tmp/nvflare/collab/manual_memory`.
Each mode creates a job folder named `collab_memory_<mode>`. Look for these
files inside it.

| Path | Contents |
| --- | --- |
| `server/log.txt` | Server RSS markers at the same points in each round |
| `site-1/log.txt`, `site-2/log.txt` | Each trainer's own RSS markers |
| `server/simulate_job/rounds.json` | Loss, elapsed time, and cleanup time by round |
| `server/simulate_job/model.pt` | Final global weights |

Expect `FINISHED:COMPLETED` and the same losses and weights across modes on
the same setup. Compare the RSS after aggregation, at the release point, after
cleanup, and at the start of the next round. The `[RSS]` values describe each
process separately. Compare the round timings to see the cleanup cost without
the simulator's startup time.

## Customize the Run

Run a separate comparison at the trainer boundary. This keeps the server in
`drop` mode and adds cleanup just before the trainer hands off its reply. It
writes to `collab_memory_drop_client`.

```bash
python job.py --mode drop --cleanup-client
```

Use `--rounds` to change the number of rounds and `--workspace-root` to keep
a separate set of outputs.

## Export and Deploy

```bash
python job.py --mode drop --export --export-dir /tmp/nvflare/collab/manual_memory_export
```

The exported job targets `site-1` and `site-2`. Use those names or update
`SITE_CONFIG` for your deployment. When you want RSS logs, set the environment
variable for the job processes before they start. See the
[deployment guide](https://nvflare.readthedocs.io/en/main/user_guide/admin_guide/deployment/index.html).

## What the comparison showed

A separate experiment measured each server mode in two fresh eight-round
runs on one arm64 macOS CPU host. The round timings include the training call,
aggregation, a sampler that polls RSS every 10 ms, and per-round validation
and tensor fingerprinting. The published job measures rounds with RSS log
markers, so its absolute timings can differ.

| Server mode | Sampled peak RSS | Median round time after round one |
| --- | ---: | ---: |
| Ordinary lifetime | 378–381 MiB | 91–94 ms |
| Release replies | 348–351 MiB | 90–91 ms |
| Release replies and clean up | 364–367 MiB | 124–125 ms |

Early release reduced overlap between rounds. The median immediate RSS
change at cleanup was 0 MiB whether the snapshot had been released or was
still live. Cleanup after release took 33–34 ms per round. The NVFlare
cleanup utility detected no supported allocator on this macOS host and did
no glibc heap trimming. These observations depend on the platform, workload,
and measurement interval.

If RSS stays high, look for another owner of the result, a model or optimizer
used by the next call, or memory retained by the allocator or a mapping. A
follow-up trainer comparison used a temporary evaluation model with a forward hook.
Manual collection reclaimed the unreachable evaluator, but removing the hook
at the end of evaluation reclaimed it without a full collection. Start with
scope and explicit teardown. Add cleanup only if measurements at your own
boundary show a repeatable benefit that justifies the pause. For CUDA, compare
allocated and reserved GPU memory separately from host RSS.

## Next Steps

See [Explicit Memory Cleanup and RSS Logging](https://nvflare.readthedocs.io/en/main/user_guide/data_scientist_guide/collab_api.html#explicit-memory-cleanup-and-rss-logging)
for the behavior of live references, host allocators, and the optional PyTorch
CUDA cache cleanup.
