# Compare FedAvg, FedProx, FedOpt and SCAFFOLD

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

The [Client API script](client.py) evaluates the model it receives and trains for seven steps of stochastic gradient descent (SGD). FedAvg and FedProx return the updated weights. FedOpt and SCAFFOLD return the change in each weight. SCAFFOLD also reports changes to its correction terms.

## Job Recipe Code

Open [job.py](job.py) to inspect the configuration. FedAvg is the baseline. FedProx penalizes changes that move the local model away from its starting weights. FedOpt applies momentum on the server. SCAFFOLD uses correction terms that clients keep across rounds.

## Run Job

```bash
python job.py
```

## Output

The simulator prints the result folder. Compare final per-site accuracy for `SRV_FL_global_model.pt` across the runs. The accuracy reported during a round describes the model each site received before training.

## Customize the Run

Use `--balanced` for equal training class counts, or `--algorithm fedprox`, `--algorithm fedopt` or `--algorithm scaffold` to change the optimization rule.

## Export and Deploy

Run `python job.py --export --export-dir ./exports` to inspect `exports/fedavg-skewed` without training. Review the code, site names and dependencies before submitting to a federation.

## Next Steps

[Open the exercise](../advanced_fl_algorithms.ipynb) · [Choose another lesson](../../../../README.md)
