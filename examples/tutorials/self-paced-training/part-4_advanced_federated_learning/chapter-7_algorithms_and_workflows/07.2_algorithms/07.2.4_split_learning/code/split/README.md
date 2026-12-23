# Split learning with features and labels at different sites

Run two simulated sites on your CPU with the NVFlare 2.10 Recipe API. The example generates its own data and runs offline after installation.

## Install

Follow the [course setup](../../../../../README.md) to install the matching checkout in a virtual environment. With the corresponding published release, run `python -m pip install -r requirements.txt` from this folder.

## Code Structure

```text
job.py              # Recipe and local simulator
client.py           # Client implementation
server.py           # Collab coordinator
model.py            # Model definition
prepare_data.py     # Synthetic examples
requirements.txt    # Runtime dependencies
```

## Data

Both clients receive [the same public examples](prepare_data.py). Site 1 reads the features and site 2 reads the labels, ordered by the same four IDs. No previous job is needed. For real data, load each site’s records locally and keep them out of the exported job.

## Model

[model.py](model.py) defines the network. Site 1 computes four intermediate values (activations) per example. Site 2 uses them to predict a score for each of two classes.

## Client Code

The [Collab client](client.py) at site 1 sends activations to site 2, which returns the loss and the gradient. Each site updates its part of the network using stochastic gradient descent (SGD).

## Server-Side Workflow

[server.py](server.py) calls the feature site and records the loss history. The sites exchange activations and gradients during training. These can reveal information about the inputs.

## Job Recipe Code

Open [job.py](job.py) to inspect the configuration. `CollabRecipe` assigns features to site 1 and labels to site 2. The server initiates eight steps.

## Run Job

```bash
python job.py
```

## Output

The simulator prints the result folder. Inspect `server/simulate_job/training_loss.json` and each site’s checkpoint, `features.pt` or `labels.pt`, under its `simulate_job` folder.

## Export and Deploy

Run `python job.py --export --export-dir ./exports` to inspect `exports/split-model` without training. Review the code, site names and dependencies before submitting to a federation.

## Next Steps

[Open the exercise](../../split_learning.ipynb) · [Choose another lesson](../../../../../README.md)
