# Job authorization

Compare two job names against a client-side authorization rule.

## Install

Use the [course environment](../../../../README.md) or install the dependencies in a virtual environment from this directory.

```bash
python -m pip install -r requirements.txt
```

## Code Structure

[job.py](job.py) defines a NumPy recipe. [client.py](client.py) contains the Client API loop. [security_handler.py](security_handler.py) demonstrates the site rule.

## Data

Each of two sites receives the same synthetic NumPy array.

## Client Code

Each client receives the global array with `flare.receive()`, adds one to every element and returns a full model via `flare.send()`.

## Job Recipe Code

`NumpyFedAvgRecipe` runs one round with a minimum of two clients. `--name` selects one of two job names.

## Run Job

```bash
python job.py --name FL-Demo-Job1
```

## Output

A plain simulator run shows training progress. The notebook passes the two exported metadata objects to `JobPolicy`, which vetoes the second name during the resource check.

## Customize the Run

Use `--name FL-Demo-Job2` to export the second case.

## Export and Deploy

```bash
python job.py --name FL-Demo-Job2 --export --export-dir ./exported
```

Inspect the generated job under `exported/`. Exporting does not start services or install site policies.

## Next Steps

Open the [notebook](../client_side_security_check.ipynb) to inspect the result and try the lesson's variations.
