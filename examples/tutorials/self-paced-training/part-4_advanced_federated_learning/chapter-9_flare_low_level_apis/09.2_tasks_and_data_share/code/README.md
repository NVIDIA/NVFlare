# Count payments across three branches

Send one threshold to three sites and sum their counts on the server. This Recipe API example runs on a CPU without downloading data or requiring credentials.

## Install

Use a fresh Python 3.11 or newer virtual environment. For a 2.10 release, run `python -m pip install -r requirements.txt` from this folder.

For a source checkout, start at the repository root and install the matching revision.

```bash
example=examples/tutorials/self-paced-training/part-4_advanced_federated_learning/chapter-9_flare_low_level_apis/09.2_tasks_and_data_share/code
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

Each site uses ten synthetic payments in [client.py](client.py). The three simulator sites use the listed samples. For other sites the executor generates a repeatable sample using the site name as the seed. For real deployments, replace the synthetic samples with local records.

## Client Code

`CountExecutor` unpacks a data exchange object (DXO), counts amounts at or above the threshold and returns a DXO with a single count.

## Server-Side Workflow

`HelloController` checks each response and stops the sequence on a failed task or timeout. `CountController` gets the participating sites from the engine and stores each count under the responding site name. It reports a total only when every targeted site has replied, including any beyond the recipe’s minimum of three.

## Job Recipe Code

[The custom recipe](recipe.py) places the controller on the server and assigns executors to the clients. [job.py](job.py) starts a local simulation.

```python
recipe = CountRecipe(threshold=args.threshold)
env = SimEnv(num_clients=3, workspace_root=args.workspace, log_config="progress")
run = recipe.execute(env)
```

## Run Job

For the introductory exercise, run `python job.py --hello`. Check `greetings/site-1/log.txt` for task delivery and `greetings/server/log.txt` for the three clients' messages. The default job counts payments.

```bash
python job.py
```

| Setting | Default |
| --- | --- |
| Clients | 3 |
| Threshold | 100 inclusive |
| Task timeout | 60 seconds |

Use `python job.py --help` for all options. Set `--workspace` to choose a different root. The `NVFLARE_SIMULATOR_WORKSPACE_ROOT` environment variable takes precedence if set.

## Output

The default result folder is `/tmp/nvflare/simulation/count-payments`. Open `server/log.txt` and `site-1/log.txt` there to follow one task.

Look for `Payment count from` in the server log. The three counts are 2, 4 and 9. The final line from the controller reports a total of 15.

## Customize the Run

Run `python job.py --threshold 150`. The counts should drop to 1, 2 and 4 for a total of 7.

## Export and Deploy

```bash
python job.py --export --export-dir ./jobs
```

Inspect `jobs/count-payments/meta.json` and the application configurations before [deployment](https://github.com/NVIDIA/NVFlare/blob/main/docs/user_guide/data_scientist_guide/poc.rst). The job includes custom Python code. Each site must allow it and have the dependencies installed.

## Next Steps

Open [the walkthrough](../tasks_and_data_share.ipynb) or continue to [Implementing peer-to-peer (P2P) communication](../../09.3_p2p_communication/p2p_communication.ipynb).
