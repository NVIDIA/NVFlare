# Differential privacy

Compare three training and release mechanisms on CPU.

## Install

Follow the [course setup](../../../README.md) in a virtual environment with NVFlare 2.10. Install PyTorch for all three modes. Only Opacus mode additionally requires `python -m pip install -r requirements.txt`. Run the commands below from this directory.

## Code Structure

[job.py](job.py) selects the recipe settings, [client.py](client.py) trains with the Client API and [model.py](model.py) defines the classifier. [requirements.txt](requirements.txt) specifies the Opacus dependency.

## Data

Every site generates 128 synthetic examples locally. Each has four input features and a binary label determined by the sign of the sum of the first two features. Site-specific seeds give the two clients different examples. Both clients evaluate on an independent public synthetic set.

## Model

The server initializes `Classifier`, a PyTorch linear layer with four inputs and two outputs. There is no pretrained checkpoint.

## Client Code

The client evaluates the received model, trains for one pass through its loader and sends the updated weights and step count. In Opacus mode, one `PrivacyEngine` tracks both rounds.

## Job Recipe Code

`FedAvgRecipe` computes weight differences. In SVT mode, `add_client_output_filter` applies `SVTPrivacy` to training results.

## Run Job

```bash
python job.py
python job.py --mode svt
python job.py --mode opacus
```

## Output

The simulator prints a summary per mode. For SVT and Opacus, read the privacy accounting entries in `site-1/log.txt` under each run's result directory.

## Export and Deploy

```bash
python job.py --mode svt --export --export-dir ./exported
```

Inspect the generated job under `exported/`. Exporting does not start services or install site policies.

## Next Steps

Open the [notebook](../privacy_with_differential_privacy.ipynb) to inspect the result and try the lesson's variations.
