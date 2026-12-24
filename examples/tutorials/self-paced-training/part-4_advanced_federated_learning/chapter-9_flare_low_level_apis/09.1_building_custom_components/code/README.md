# Check which sites can run a task

Send a readiness task to three sites and collect one successful return code per site. This Recipe API example runs on a CPU without downloading data or requiring credentials.

## Install

Use a fresh Python 3.11 or newer virtual environment. For a 2.10 release, run `python -m pip install -r requirements.txt` from this folder.

For a source checkout, start at the repository root and install the matching revision.

```bash
example=examples/tutorials/self-paced-training/part-4_advanced_federated_learning/chapter-9_flare_low_level_apis/09.1_building_custom_components/code
NVFL_BASE_VERSION=2.10.0 python -m pip install -e .
cd "$example"
```

## Code Structure

- [job.py](job.py) parses the options and runs the recipe.
- [client.py](client.py) implements the executor.
- [server.py](server.py) implements the controller.
- [recipe.py](recipe.py) places the controller and executors.
- [requirements.txt](requirements.txt) lists the dependencies.

## Data

No payment records are needed. The request is an empty `Shareable`.

## Client Code

`ReadyExecutor` logs the start and end of the run. Its `execute` method handles `ready` and returns a status code.

## Server-Side Workflow

`ReadyController` gets the participating sites from the engine and broadcasts to that group. It checks for a successful reply from each site, including any beyond the recipe’s minimum of three.

## Job Recipe Code

[The custom recipe](recipe.py) places the controller on the server and assigns executors to the clients. [job.py](job.py) starts a local simulation.

```python
recipe = ReadyRecipe()
env = SimEnv(num_clients=3, workspace_root=args.workspace, log_config="progress")
run = recipe.execute(env)
```

## Run Job

Run `python job.py --stage placeholder` to start three clients without sending a task. Run `python job.py --stage logging` to trace the controller and executor lifecycle in `components/server/log.txt` and `components/site-1/log.txt`. The default job adds a readiness task.

```bash
python job.py
```

| Setting | Default |
| --- | --- |
| Clients | 3 |
| Task | `ready` |
| Timeout | 60 seconds |

Use `python job.py --help` for all options. Set `--workspace` to choose a different root. The `NVFLARE_SIMULATOR_WORKSPACE_ROOT` environment variable takes precedence if set.

## Output

The default result folder is `/tmp/nvflare/simulation/check-sites`. Open `server/log.txt` and `site-1/log.txt` there to follow one task.

The server log should contain one `Ready reply` per site. In `site-1/log.txt` find `Executing ready at site-1` between the start and end events.

## Export and Deploy

```bash
python job.py --export --export-dir ./jobs
```

Inspect `jobs/check-sites/meta.json` and the application configurations before [deployment](https://github.com/NVIDIA/NVFlare/blob/main/docs/user_guide/data_scientist_guide/poc.rst). The job includes custom Python code. Each site must allow it and have the dependencies installed.

## Next Steps

Open [the walkthrough](../building_custom_components.ipynb) or continue to [Sending and receiving tasks and data](../../09.2_tasks_and_data_share/tasks_and_data_share.ipynb).
