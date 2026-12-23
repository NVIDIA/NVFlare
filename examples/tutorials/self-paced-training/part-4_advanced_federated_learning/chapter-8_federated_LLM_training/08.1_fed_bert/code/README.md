# Tag place names with BERT

Run a two-site NVFlare 2.10 Recipe API exercise on CPU. No dataset, model download or account is needed.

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

[model.py](model.py) defines the network. A single BERT encoder layer predicts outside, beginning or continuation at each token. The model starts from random weights.

## Client Code

The Client API loop in [client.py](client.py) scores incoming weights, performs four AdamW steps on a training task and returns only scores on an evaluation task.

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
