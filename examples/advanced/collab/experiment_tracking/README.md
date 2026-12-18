# Track experiments with the Collab API

Use the Collab and Recipe APIs to compare two clients' losses with their
mean in TensorBoard, MLflow or offline Weights & Biases (W&B). This CPU
simulation needs no dataset, GPU or account.

## Install

In a fresh virtual environment, install NVFlare and download the example.

```bash
python -m pip install "nvflare[TRACKING]"
nvflare examples get collab-experiment-tracking
cd collab-experiment-tracking
```

For a source checkout, start at the repository root.

```bash
python -m pip install -e ".[TRACKING]"
cd examples/advanced/collab/experiment_tracking
```

## Code Structure

- [workload.py](workload.py) defines the trainer and coordinator.
- [job.py](job.py) configures the receivers and starts the simulator.

## Data

[job.py](job.py) sets the synthetic target to **1** at `site-1` and **5** at `site-2`.

## Model

Starting from zero, each client moves a shared prediction halfway toward
its target. The coordinator averages the two updates each round.

## Client Code

[Trainer.train](workload.py) logs settings once, then records squared error
before each update. It returns both the updated prediction and the loss.

```python
loss = (prediction - target) ** 2
collab.log_scalar("train/loss", loss, step=step)
return (prediction + target) / 2, loss
```

## Server-Side Workflow

[Coordinator.run](workload.py) calls both trainers for six rounds.
It computes and logs the mean and range from their replies.

```python
losses = [loss for _, loss in updates]
collab.log_metric("federated/mean_loss", sum(losses) / len(losses), step=step)
collab.log_metrics({"min_loss": min(losses), "max_loss": max(losses)}, step=step)
```

## Job Recipe Code

[job.py](job.py) passes `--client-metrics` directly to the tracking helper.

```python
add_experiment_tracking(recipe, args.tracker, tracking_config=config, client_metrics=args.client_metrics)
run = recipe.execute(SimEnv(clients=recipe.configured_sites()))
```

| `--client-metrics` | Records saved by this example |
| --- | --- |
| `server` (default) | One server receiver records both clients and the coordinator separately. |
| `client` | Each client's receiver records its own data. There is no server receiver. |

Either receiver can use a remote service. Server forwarding includes all
standard analytics events, even text and parameters from other writers.
Existing routes stay active. Both modes return losses to the coordinator
in training replies.

## Run Job

Run the TensorBoard default or choose another backend and receiver location.

```bash
python job.py
python job.py --tracker mlflow --client-metrics server
python job.py --tracker mlflow --client-metrics client
python job.py --tracker wandb
```

## Output

The simulator prints its workspace, normally
`/tmp/nvflare/simulation/collab_<tracker>_<client_metrics>`.

- **TensorBoard** — Run the printed `tensorboard --logdir=...` command.
  In Scalars, compare the two `train/loss` series. With a server receiver,
  look for the coordinator's mean and the `metrics_min_loss` and
  `metrics_max_loss` runs. In Text, open `notes/method.txt`.
- **MLflow** — Run the printed `mlflow ui --backend-store-uri ...` command.
  Open the experiment and check each run's parameters, metrics, `role` tag
  and `notes/method.txt` artifact. The server choice produces three runs in
  one database. The client choice produces one database per client.
- **W&B** — The example prints the offline run directories. W&B records
  parameters and metrics in the history. Its FLARE receiver skips text and
  MLflow tags. Leave `WANDB_DIR` unset to separate the sites' outputs.

At step 0 the two losses are **1 and 25**, so the mean is **13**. By step 5
the mean is about **4.009**.

## Customize the Run

Run `python job.py --help` for all options. Change `target_value` in
[job.py](job.py) to compare different loss curves.

## Export and Deploy

Run `python job.py --export --export-dir ./fl_job` to inspect the generated
apps. Match the configured site names to the deployment. Each site must
authorize bring-your-own-code (BYOC). Install the selected backend at each
receiver and follow the [deployment guide](https://nvflare.readthedocs.io/en/main/real_world_fl.html)
for an existing FLARE project. Keep credentials out of the exported job.

## Next Steps

See the [Collab tracking guide](https://nvflare.readthedocs.io/en/main/programming_guide/experiment_tracking/experiment_tracking_collab.html)
for supported record types and the [Recipe API](https://nvflare.readthedocs.io/en/main/user_guide/data_scientist_guide/recipe_api.html#recipe-tracking-options)
for receiver settings.
