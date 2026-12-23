# Encrypted model aggregation

Train on CPU with two local clients and encrypted aggregation.

## Install

Follow the [course setup](../../../../README.md) in a virtual environment with NVFlare 2.10. Use PyTorch and TenSEAL on Python 3.11–3.13. Use free ports 18126 and 18127 on an isolated development host. If a CLI POC is running in the configured workspace, wait for it to finish before starting the recipe. Run the commands below from this directory.

## Code Structure

[job.py](job.py) selects the recipe settings, [client.py](client.py) trains with the Client API and [model.py](model.py) defines the classifier. [project.yml](project.yml) defines the participants, ports and HE builder.

## Data

Every site generates 128 synthetic examples locally. Each has four input features and a binary label determined by the sign of the sum of the first two features. Site-specific seeds give the two clients different examples.

## Model

The server initializes `Classifier`, a PyTorch linear layer with four inputs and two outputs. There is no pretrained checkpoint.

## Client Code

Each client uses one full batch per round, sends its step count and returns weights. FLARE computes the difference and encrypts the result.

## Job Recipe Code

`FedAvgRecipeWithHE` runs two rounds in `PocEnv`. The project provisions separate client and server HE contexts.

## Run Job

```bash
python job.py
```

## Output

Wait for `FINISHED:COMPLETED`. The recipe prints a summary and stops its local services. It removes the temporary POC workspace, including any results stored there. For deployment, protect the client contexts and distribute the startup kits separately.

## Export and Deploy

```bash
python job.py --export --export-dir ./exported
```

Inspect the generated job under `exported/`. Exporting does not start services or install site policies.

## Next Steps

Open the [notebook](../../05.3.1_privacy_with_homormorphic_encryption.ipynb) to inspect the result and try the lesson's variations.
