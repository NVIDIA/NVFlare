# Swarm learning and cross-site evaluation on CIFAR-10

Two sites train a classifier and aggregate updates at a client. Each site then evaluates the global model and both local models. The [notebook](../swarm_learning.ipynb) and terminal commands use the same PyTorch Client API and Recipe API code.

## Install

Keep the lesson folder together. From this `code/` directory, run `python -m pip install -r ../requirements.txt` for a 2.10 release. If you installed NVFlare from an editable checkout, run `python -m pip install -r ../requirements-lesson.txt` to keep that checkout. CPU training works. A CUDA GPU is optional.

## Code Structure

- [download_data.py](download_data.py) downloads and verifies CIFAR-10.
- [model.py](model.py) defines the convolutional network.
- [client.py](client.py) trains, saves the best local weights and evaluates models from other sites.
- [job.py](job.py) configures training and cross-site evaluation.

## Data

Both simulated sites use the full [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) training and test sets. The first download is about 163 MiB. Set `CIFAR10_ROOT` before downloading and training to change the default cache at `/tmp/nvflare/data/cifar10`.

## Model

`Net` uses two convolutional layers and three fully connected layers to classify 32 × 32 color images into ten classes.

## Client Code

After `flare.init()`, [client.py](client.py) receives a model and loads its weights for each training task.

```python
input_model = flare.receive()
```

After training, `flare.is_submit_model()` identifies requests for the best local checkpoint. For `flare.is_evaluate()`, the client returns accuracy on the received weights.

## Job Recipe Code

[job.py](job.py) sets `do_cross_site_eval=True` in `SwarmLearningRecipe` so evaluation follows training.

```python
recipe = create_recipe(args.num_rounds, train_args)
env = SimEnv(num_clients=2, workspace_root=args.workspace, gpu_config=args.gpu, log_config="progress")
run = recipe.execute(env)
```

## Prepare Data

Run `python download_data.py` once before starting either client.

## Run Job

```bash
python job.py
```

Both sites train for two local epochs per round with batches of four images. The default is three rounds. For a shorter CPU run, add `--num_rounds 1 --local_epochs 1 --batch_size 256`.

## Output

In the printed results directory, open `server/simulate_job/cross_site_val/result_shareables/`. Expect six files, one for each combination of two evaluators and three models.

## Export and Deploy

Run `python job.py --export --export-dir ./exports` to inspect the packaged client, model and configuration without starting training.

## Next Steps

Return to the [notebook](../swarm_learning.ipynb) to follow the model transfers and evaluation results.
