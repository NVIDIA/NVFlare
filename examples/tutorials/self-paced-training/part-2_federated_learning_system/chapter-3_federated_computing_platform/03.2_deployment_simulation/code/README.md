# Compare simulation and local services

Run the same PyTorch model in `SimEnv` and `PocEnv`. Both runs use two CPU clients with synthetic data. The second run needs ports 8002 and 8003 free.

## Install

Follow the [course setup](../../../README.md) for a virtual environment with the matching NVFlare 2.10 source and notebook kernel. For a standalone run with the corresponding release, install the dependencies from this folder with `python -m pip install -r requirements.txt`.

## Code Structure

```text
job.py              # Recipe and execution environment
client.py           # Client API training and evaluation
model.py            # PyTorch network
prepare_data.py     # Reproducible site-specific examples
project.yml         # Optional hospital identities for the POC CLI
requirements.txt    # Runtime dependencies
```

## Data

Each site generates 200 training images and 100 held-out images. The position of a bright patch encodes one of ten classes. No download is required.

## Model

[model.py](model.py) creates a small convolutional network with seeded initial weights.

## Client Code

[client.py](client.py) calls `flare.receive()`, loads the incoming weights and evaluates them. On a training task it also trains for one epoch and sends updated weights with `flare.send()`. On a final evaluation task it returns metrics only.

## Job Recipe Code

[job.py](job.py) creates a `FedAvgRecipe` for two clients, calls `add_final_global_evaluation(recipe)` and executes it in the selected environment.

## Run Job

Open [the exercise](../simulate_real_world_deployment.ipynb) and run the cells in order. For a terminal run from this directory, use the activated course environment.

```bash
python job.py --env sim
python job.py --env poc
```

## Output

The default summary shows three rounds, the saved model’s accuracy at each site and the result location. Compare final scores between environments. `PocEnv` stops the services after result retrieval. Protect the retained workspace and remove it when finished.

## Customize the Run

Use `--num-rounds 1` to compare a single round with the default three.

## Export and Deploy

Run `python job.py --export --export-dir ./exports` to create `exports/site-training` without submitting a job. Review its `meta.json` and packaged application before deployment.

## Next Steps

Return to [the exercise](../simulate_real_world_deployment.ipynb) or choose another [system lesson](../../../README.md).
