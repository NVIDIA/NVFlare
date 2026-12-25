# Compute a mean with peer messages

Use the NVFlare peer executors to estimate an average on a three-site network. This Recipe API example runs on a CPU without downloading data or requiring credentials.

## Install

Use a fresh Python 3.11 or newer virtual environment. For a 2.10 release, run `python -m pip install -r requirements.txt` from this folder.

For a source checkout, start at the repository root and install the matching revision.

```bash
example=examples/tutorials/self-paced-training/part-4_advanced_federated_learning/chapter-9_flare_low_level_apis/09.4_implementing_p2p_algorithms/code
NVFL_BASE_VERSION=2.10.0 python -m pip install -e . torch matplotlib networkx numpy scipy
cd "$example"
```

## Code Structure

- [job.py](job.py) parses the options and runs the recipe.
- [client.py](client.py) implements the executor.
- [server.py](server.py) implements the controller.
- [recipe.py](recipe.py) places the controller and executors.
- [requirements.txt](requirements.txt) lists the dependencies.

## Data

The recipe supplies the initial counts 2, 4 and 9 as public inputs. Every pair of clients exchanges estimates.

## Client Code

`AverageExecutor` uses `SyncAlgorithmExecutor` to collect values for one iteration. It gives each neighbor a quarter of the weight and retains half the weight locally.

## Server-Side Workflow

`NetworkController` builds the neighbor lists. Its base class `DistOptController` sends each client a configuration and broadcasts `run_algorithm`.

## Job Recipe Code

[The custom recipe](recipe.py) places the controller on the server and assigns executors to the clients. [job.py](job.py) starts a local simulation.

```python
recipe = ConsensusRecipe(iterations=args.iterations)
env = SimEnv(clients=["site-1", "site-2", "site-3"], workspace_root=args.workspace, log_config="progress")
run = recipe.execute(env)
```

## Run Job

```bash
python job.py
```

| Setting | Default |
| --- | --- |
| Clients | 3 |
| Iterations | 6 |
| Neighbors per site | 2 |

Use `python job.py --help` for all options. Set `--workspace` to choose a different root. The `NVFLARE_SIMULATOR_WORKSPACE_ROOT` environment variable takes precedence if set.

## Output

The default result folder is `/tmp/nvflare/simulation/peer-consensus`. Open `server/log.txt` and `site-1/log.txt` there to follow one task.

Read `site-1/simulate_job/app_site-1/history.json`. It starts with 2 and 4.25. After six exchanges all three estimates should be within 0.001 of 5.

## Customize the Run

Run `python job.py --iterations 1`. The final entries for sites 1, 2 and 3 should be 4.25, 4.75 and 6.

## Export and Deploy

```bash
python job.py --export --export-dir ./jobs
```

Inspect `jobs/peer-consensus/meta.json` and the application configurations before [deployment](https://github.com/NVIDIA/NVFlare/blob/main/docs/user_guide/data_scientist_guide/poc.rst). The job includes custom Python code. Each site must allow it and have the dependencies installed.

## Next Steps

Open [the walkthrough](../implementing_p2p_algorithms.ipynb) or continue to [Server tasks and peer messages](../../09.5_recap/recap.ipynb).
