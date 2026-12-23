# Recognize place names with BERT

Run two simulated sites on your CPU with the NVFlare 2.10 Recipe API. The example generates its own data and runs offline after installation.

## Install

Follow the [course setup](../../../README.md) to install the matching checkout in a virtual environment. With the corresponding published release, run `python -m pip install -r requirements.txt` from this folder.

## Code Structure

```text
job.py              # Recipe and local simulator
client.py           # Client implementation
model.py            # Model definition
prepare_data.py     # Synthetic examples
requirements.txt    # Runtime dependencies
```

## Data

Each site trains on four synthetic sentences and evaluates two held-out sentences. Words occupy one token each.

## Model

[model.py](model.py) defines the network. BERT uses one encoder layer to label each word as the beginning of a place name, a continuation of the name or outside a name. The model starts from random weights.

## Client Code

In [client.py](client.py), each site tests the model it receives. For a training task, the site takes four steps with the AdamW optimizer. For an evaluation task, it reports the results without updating the model.

## Job Recipe Code

Open [job.py](job.py) to inspect the configuration. `FedAvgRecipe` combines full weights across three rounds and selects checkpoints by minimum loss.

## Run Job

```bash
python job.py
```

## Output

The simulator prints the result folder. Compare token accuracy and loss for the final and best checkpoints. Open the notebook to inspect individual predictions.

## Export and Deploy

Run `python job.py --export --export-dir ./exports` to inspect `exports/bert` without training. Review the code, site names and dependencies before submitting to a federation.

## Next Steps

[Open the exercise](../federated_nlp_with_bert.ipynb) · [Choose another lesson](../../../README.md)
