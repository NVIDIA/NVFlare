# Compare optimization on skewed labels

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

The [Client API script](client.py) scores the incoming weights, applies the selected local rule and reports its seven SGD steps. FedOpt and SCAFFOLD return differences. SCAFFOLD also returns control differences.

## Job Recipe Code

Open [job.py](job.py) to inspect the configuration. FedAvg is the baseline. Select FedProx to penalize local drift, FedOpt for server momentum or SCAFFOLD for persistent client controls.

## Run Job

```bash
python job.py
```

## Output

The simulator prints the result folder. Compare final per-site accuracy for `SRV_FL_global_model.pt` across the runs. The round metrics score earlier states.

## Customize the Run

Use `--balanced` for equal training class counts, or `--algorithm fedprox`, `--algorithm fedopt` or `--algorithm scaffold` to change the optimization rule.

## Export and Deploy

Run `python job.py --export --export-dir ./exports` to inspect `exports/fedavg-skewed` without training. Review the code, site names and dependencies before submitting to a federation.

## Next Steps

[Open the exercise](../advanced_fl_algorithms.ipynb) · [Choose another lesson](../../../../README.md)
