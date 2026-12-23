# Match synthetic identifiers

Run a two-site NVFlare 2.10 Recipe API exercise on CPU. No dataset, model download or account is needed.

## Install

Follow the [course setup](../../../../../README.md) to install the matching checkout in a virtual environment. With the corresponding published release, run `python -m pip install -r requirements.txt` from this folder.

## Code Structure

```text
job.py              # Recipe and local simulator
client.py           # Client implementation
requirements.txt    # Runtime dependencies
```

## Data

Each site generates five unique strings. The second range starts one item later.

## Client Code

The [local PSI component](client.py) provides unique identifiers through `load_items()`.

## Job Recipe Code

Open [job.py](job.py) to inspect the configuration. `DhPSIRecipe` connects two clients and writes the matches in each client workspace. Use Python 3.11–3.13 for the PSI dependency.

## Run Job

```bash
python job.py
```

## Output

The simulator prints the result folder. In the result folder, compare `site-1/simulate_job/site-1/psi/intersection.txt` with the corresponding site 2 file. Both contain items 102 through 105.

## Export and Deploy

Run `python job.py --export --export-dir ./exports` to inspect `exports/match-ids` without training. Review the code, site names and dependencies before submitting to a federation.

## Next Steps

[Open the exercise](../../federated_private_set_intersection.ipynb) · [Choose another lesson](../../../../../README.md)
