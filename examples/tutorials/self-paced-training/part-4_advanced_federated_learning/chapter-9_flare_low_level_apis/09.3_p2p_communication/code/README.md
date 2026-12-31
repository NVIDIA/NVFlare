# Send messages to neighboring clients

Have each client contact the two others during a server task. This Recipe API example runs on a CPU without downloading data or requiring credentials.

## Install

Use a fresh Python 3.11 or newer virtual environment. For a 2.10 release, run `python -m pip install -r requirements.txt` from this folder.

For a source checkout, start at the repository root and install the matching revision.

```bash
example=examples/tutorials/self-paced-training/part-4_advanced_federated_learning/chapter-9_flare_low_level_apis/09.3_p2p_communication/code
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

The task contains the names of the participating sites. Each greeting carries a `DXO` with a short message such as `Hello from site-1`.

## Client Code

`PeerExecutor` registers a `greeting` handler at the start of the run. During `exchange` it contacts every other site and checks each reply.

## Server-Side Workflow

`PeerController` gets the site list from the engine and uses it for both the broadcast and the peer addresses. It expects a successful task result from every participating client. The recipe requires at least three clients.

## Job Recipe Code

[The custom recipe](recipe.py) places the controller on the server and assigns executors to the clients. [job.py](job.py) starts a local simulation.

```python
recipe = PeerRecipe()
env = SimEnv(num_clients=3, workspace_root=args.workspace, log_config="progress")
run = recipe.execute(env)
```

## Run Job

```bash
python job.py
```

| Setting | Default |
| --- | --- |
| Clients | 3 |
| Peer timeout | 15 seconds |
| Task timeout | 60 seconds |

Use `python job.py --help` for all options. Set `--workspace` to choose a different root. The `NVFLARE_SIMULATOR_WORKSPACE_ROOT` environment variable takes precedence if set.

## Output

The default result folder is `/tmp/nvflare/simulation/peer-messages`. Open `server/log.txt` and `site-1/log.txt` there to follow one task.

Each client log should show two `Peer message from` lines. The server log should show three `Exchange complete` messages. Acknowledgments are handled by the sending client.

## Export and Deploy

```bash
python job.py --export --export-dir ./jobs
```

Inspect `jobs/peer-messages/meta.json` and the application configurations before [deployment](https://github.com/NVIDIA/NVFlare/blob/main/docs/user_guide/data_scientist_guide/poc.rst). The job includes custom Python code. Each site must allow it and have the dependencies installed.

## Next Steps

Open [the walkthrough](../p2p_communication.ipynb) or continue to [Implementing peer-to-peer algorithms](../../09.4_implementing_p2p_algorithms/implementing_p2p_algorithms.ipynb).
