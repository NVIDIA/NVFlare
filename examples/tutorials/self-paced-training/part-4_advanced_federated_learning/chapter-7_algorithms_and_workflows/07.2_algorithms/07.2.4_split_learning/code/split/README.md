# Train a split neural network

Run a two-site NVFlare 2.10 Recipe API exercise on CPU. No dataset, model download or account is needed.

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

[model.py](model.py) defines the network. The feature site produces a four-value activation per example. The label site maps these to two logits.

## Client Code

The [Collab client](client.py) exchanges detached activations and gradients. Each site applies SGD to its own parameters.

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
