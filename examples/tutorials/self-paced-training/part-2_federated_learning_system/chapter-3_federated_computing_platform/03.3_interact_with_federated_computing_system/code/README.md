# Export a job for an operator

Prepare a two-site PyTorch job and submit it with a secure FLARE API session in the notebook. You can inspect the package locally without an administrator account.

## Install

Follow the [course setup](../../../README.md) for a virtual environment with the matching NVFlare 2.10 source and notebook kernel. For a standalone run with the corresponding release, install the dependencies from this folder with `python -m pip install -r requirements.txt`.

## Code Structure

```text
job.py              # Recipe and execution environment
client.py           # Client API training and evaluation
model.py            # PyTorch network
prepare_data.py     # Reproducible site-specific examples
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

Open [the exercise](../ways_to_interact_with_fl_system.ipynb) and run the cells in order. For a terminal run from this directory, use the activated course environment.

```bash
python job.py
```

## Output

The default summary shows three rounds, the saved model’s accuracy at each site and the result location. Use the notebook to submit the export to separate local services. Follow the assigned ID to completion and find the same evaluations under the downloaded workspace.

## Customize the Run

Use `--num-rounds 1` to compare a single round with the default three.

## Export and Deploy

Run `python job.py --export --export-dir ./exports` to create `exports/site-training` without submitting a job. Review its `meta.json` and packaged application before deployment.

## Next Steps

Return to [the exercise](../ways_to_interact_with_fl_system.ipynb) or choose another [system lesson](../../../README.md).
