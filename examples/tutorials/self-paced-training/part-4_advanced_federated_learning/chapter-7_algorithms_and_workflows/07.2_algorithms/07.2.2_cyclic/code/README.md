# Cyclic weight transfer on CIFAR-10

Compare two ways to pass a model between sites. The server directs the first run. In the second, the clients send weights directly to one another. The [notebook](../cyclic_weight_transfer_example.ipynb) and terminal commands use the same PyTorch Client API and Recipe API code.

## Install

Keep the lesson folder together. From this `code/` directory, run `python -m pip install -r ../requirements.txt` for a 2.10 release. If you installed NVFlare from an editable checkout, run `python -m pip install -r ../requirements-lesson.txt` to keep that checkout. CPU training works. A CUDA GPU is optional.

## Code Structure

- [download_data.py](download_data.py) downloads and verifies CIFAR-10.
- [model.py](model.py) defines the convolutional network.
- [client.py](client.py) trains on the received weights and returns the update.
- [job.py](job.py) creates either cyclic workflow.

## Data

Both simulated sites use the full [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) training and test sets. The first download is about 163 MiB. Set `CIFAR10_ROOT` before downloading and training to change the default cache at `/tmp/nvflare/data/cifar10`.

## Model

`Net` uses two convolutional layers and three fully connected layers to classify 32 × 32 color images into ten classes.

## Client Code

After `flare.init()`, [client.py](client.py) receives a model and loads its weights for each training task.

```python
input_model = flare.receive()
```

The client sends the trained weights back with `flare.send(output_model)`. Both workflows run the same training loop.

## Job Recipe Code

[job.py](job.py) uses `CyclicRecipe` by default. The `client-cyclic` option uses `ClientControlledCyclicRecipe` to configure the peer transfers.

```python
recipe = create_recipe(args.workflow, args.num_rounds, train_args)
log_config = "progress" if args.workflow == "cyclic" else None
env = SimEnv(num_clients=2, workspace_root=args.workspace, gpu_config=args.gpu, log_config=log_config)
run = recipe.execute(env)
```

## Prepare Data

Run `python download_data.py` once before starting either client. Both workflows check the local training and test sets before starting the simulator. Export works without the dataset.

## Run Job

```bash
python job.py
python job.py --workflow client-cyclic
```

Both sites train for two local epochs per round with batches of four images. The default is three rounds. For a shorter CPU run, add `--num_rounds 1 --local_epochs 1 --batch_size 256`.

## Output

The server-controlled run shows round summaries. In the client-controlled run, the clients pass the model directly to each other, so the server has no round metrics to display. The default log shows each client’s accuracy after training and loss every 2,000 mini-batches within an epoch. The shorter CPU run above finishes each epoch before the first loss report.

After a successful run, open the printed results directory. Find `FL_global_model.pt` under `server/simulate_job/app_server/` for server control and under the result clients’ `simulate_job/app_site-*/` directories for client control.

The server can save a checkpoint even when training stops early. For server-controlled training, the command checks that `server/simulate_job/metrics/round_metrics.jsonl` contains every requested round. If the command fails, check the site logs before using the model.

## Export and Deploy

Run `python job.py --export --export-dir ./exports` to inspect the packaged client, model and configuration without starting training. Add `--workflow client-cyclic` to export the other workflow.

## Next Steps

Return to the [notebook](../cyclic_weight_transfer_example.ipynb) to compare where the final weights are saved.
