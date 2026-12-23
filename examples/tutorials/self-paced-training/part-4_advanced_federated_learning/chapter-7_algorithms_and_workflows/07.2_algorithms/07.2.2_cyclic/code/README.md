# Cyclic weight transfer between two sites

Run two simulated sites on your CPU with the NVFlare 2.10 Recipe API. The example generates its own data and runs offline after installation.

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

[model.py](model.py) defines the network. A convolutional network predicts the patch position. A fixed random seed gives both sites the same starting weights.

## Client Code

The [Client API script](client.py) records the first output bias before and after one epoch. It returns full weights during training and metrics during evaluation.

## Job Recipe Code

Open [job.py](job.py) to inspect the configuration. `CyclicRecipe` has the sites take turns training the model for three rounds. Both sites then evaluate the same final model.

## Run Job

```bash
python job.py
```

## Output

The simulator prints the result folder. Read `site-*/log.txt` under the result folder. Check that site 2 starts each round with the bias that site 1 returned. Compare final per-site accuracy.

## Export and Deploy

Run `python job.py --export --export-dir ./exports` to inspect `exports/cyclic` without training. Review the code, site names and dependencies before submitting to a federation.

## Next Steps

[Open the exercise](../cyclic_weight_transfer_example.ipynb) · [Choose another lesson](../../../../README.md)
