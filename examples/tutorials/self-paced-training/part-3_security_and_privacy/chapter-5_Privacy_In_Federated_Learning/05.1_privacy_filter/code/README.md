# Filtering client updates

Run a one-round result filter example on CPU.

## Install

Use the [course environment](../../../README.md) or install the dependencies in a virtual environment from this directory.

```bash
python -m pip install -r requirements.txt
```

## Code Structure

[job.py](job.py) defines a NumPy recipe. [client.py](client.py) contains the Client API loop.

## Data

The server starts with `[[0.0, 0.0]]`. Each client adds a synthetic diagnostic to its outgoing result.

## Client Code

Each client receives the global array with `flare.receive()`, adds one to every element and returns a full model via `flare.send()`. The extra field is named `local_only`.

## Job Recipe Code

`NumpyFedAvgRecipe` attaches `ExcludeVars` with `add_client_output_filter` for the training task.

## Run Job

```bash
python job.py
```

## Output

The two simulated clients yield `[[1.0, 1.0]]` in `server/simulate_job/models/server.npy` under the printed result directory.

## Export and Deploy

```bash
python job.py --export --export-dir ./exported
```

Inspect the generated job under `exported/`. Exporting does not start services or install site policies.

## Next Steps

Open the [notebook](../privacy_filtering.ipynb) to inspect the result and try the lesson's variations.
