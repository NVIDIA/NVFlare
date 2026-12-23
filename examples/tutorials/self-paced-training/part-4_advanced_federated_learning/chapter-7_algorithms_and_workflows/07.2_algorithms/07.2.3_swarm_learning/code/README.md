# Swarm learning with client-side aggregation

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

The [Client API script](client.py) trains for one epoch per round and handles evaluation tasks without training.

## Job Recipe Code

Open [job.py](job.py) to inspect the configuration. `SwarmLearningRecipe` enables three rounds, accuracy-based selection and client-controlled cross-site evaluation.

## Run Job

```bash
python job.py
```

## Output

The simulator prints the result folder. Find `ACCEPTED by the aggregator` in the site logs. Inspect the client checkpoints and the evaluation records in `server/simulate_job/cross_site_val/result_shareables`.

## Export and Deploy

Run `python job.py --export --export-dir ./exports` to inspect `exports/swarm` without training. Review the code, site names and dependencies before submitting to a federation.

## Next Steps

[Open the exercise](../swarm_learning.ipynb) · [Choose another lesson](../../../../README.md)
