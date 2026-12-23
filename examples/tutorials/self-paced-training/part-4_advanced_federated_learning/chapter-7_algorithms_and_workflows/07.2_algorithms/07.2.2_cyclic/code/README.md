# Follow a cyclic model transfer

Run a two-site NVFlare 2.10 Recipe API exercise on CPU. No dataset, model download or account is needed.

## Install

Follow the [course setup](../../../../README.md) to install the matching checkout in a virtual environment. With the corresponding published release, run `python -m pip install -r requirements.txt` from this folder.

## Code Structure

```text
job.py              # Recipe and local simulator
client.py           # Client implementation
model.py            # Model definition
prepare_data.py     # Synthetic examples
requirements.txt    # Runtime dependencies
```

## Data

Each site generates 200 training images and 100 balanced test images. The position of a bright patch indicates one of ten classes. By default one site sees mostly even labels and the other mostly odd labels.

## Model

[model.py](model.py) defines the network. A seeded convolutional network predicts the patch position.

## Client Code

The [Client API script](client.py) records the first output bias before and after one epoch. It returns full weights during training and metrics during evaluation.

## Job Recipe Code

Open [job.py](job.py) to inspect the configuration. `CyclicRecipe` relays the model for three passes and schedules a final global evaluation.

## Run Job

```bash
python job.py
```

## Output

The simulator prints the result folder. Read `site-*/log.txt` under the result folder. Match the outgoing bias of one client with the incoming bias of the next. Compare final per-site accuracy.

## Export and Deploy

Run `python job.py --export --export-dir ./exports` to inspect `exports/cyclic` without training. Review the code, site names and dependencies before submitting to a federation.

## Next Steps

[Open the exercise](../cyclic_weight_transfer_example.ipynb) · [Choose another lesson](../../../../README.md)
