# Site policies

Inspect a job’s privacy scope and test site permissions locally.

## Install

Use the [course environment](../../../README.md) or install the dependencies in a virtual environment from this directory.

```bash
python -m pip install -r requirements.txt
```

## Code Structure

[job.py](job.py) defines a NumPy recipe. [client.py](client.py) contains the Client API loop. [policies](policies) contains site-managed files for the exercise.

## Data

The simulation uses a synthetic two-element NumPy array.

## Client Code

Each client receives the global array with `flare.receive()`, adds one to every element and returns a full model via `flare.send()`.

## Job Recipe Code

`set_recipe_meta` sets `JobMetaKey.SCOPE` on a `NumpyFedAvgRecipe`. Omitting `--scope` leaves the field unset.

## Run Job

```bash
python job.py --scope private
```

## Output

The training summary confirms the simulation ran. The notebook checks site policy separately using exported metadata. The simulator does not install these policies.

## Customize the Run

Compare `public`, `test`, `private`, no scope and the unknown scope `foo`.

## Export and Deploy

```bash
python job.py --scope private --export --export-dir ./exported
```

Inspect the generated job under `exported/`. Exporting does not start services or install site policies.

## Next Steps

Open the [notebook](../site_policy.ipynb) to inspect the result and try the lesson's variations.
