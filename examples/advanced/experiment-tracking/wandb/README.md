# Hello PyTorch with Weights & Biases

Example of using [NVIDIA FLARE](https://nvflare.readthedocs.io/en/main/index.html) to train an image classifier
using federated averaging ([FedAvg](https://arxiv.org/abs/1602.05629)) and [PyTorch](https://pytorch.org/)
with **Weights & Biases (WandB)** experiment tracking.

> **_NOTE:_** This example uses the [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) dataset and will load its data within the trainer code.

## Overview

This example demonstrates Weights & Biases tracking. Clients stream their metrics to the server, which logs them to W&B:

```python
from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.recipe import SimEnv
from nvflare.recipe.utils import add_experiment_tracking

# Create FedAvg recipe
from model import Net  # Your model definition

recipe = FedAvgRecipe(
    name="fedavg_wandb",
    min_clients=2,
    num_rounds=5,
    # Model can be class instance or dict config:
    model=Net(),
    # Alternative: model={"class_path": "model.Net", "args": {}},
    # For pre-trained weights: initial_ckpt="/server/path/to/pretrained.pt",
    train_script="client.py",
)

# Configure WandB settings
wandb_config = {
    "mode": "online",
    "wandb_args": {
        "project": "wandb-experiment",
        "name": "federated-learning",
        "tags": ["baseline", "cifar10"],
        "config": {"architecture": "CNN", "optimizer": "SGD"},
    }
}

# Stream client metrics to the server
add_experiment_tracking(recipe, "wandb", tracking_config=wandb_config)

env = SimEnv(num_clients=2)
run = recipe.execute(env)
```

## Setup and Running

### 1. Install Requirements

```bash
cd examples/advanced/experiment-tracking/wandb
python -m pip install -r requirements.txt
```

### 2. Download Data

```bash
cd examples/advanced/experiment-tracking
./prepare_data.sh
```

### 3. Login to Weights & Biases

**IMPORTANT**: You must login before running:

```bash
python3
>>> import wandb
>>> wandb.login()
```

Provide your API key when prompted. Get your key from https://wandb.ai/authorize

For a self-hosted backend, the receiving site's operator can set `WANDB_BASE_URL`
before starting NVFlare. When it is unset, the receiver uses the operator's saved
global W&B host, with the SDK's cloud endpoint as the final default. Jobs selecting
another `wandb_args.settings.base_url` require that complete URL in `wandb_base_urls` in the receiver site's
`local/resources.json` (or `resources.json.default` when the main file is absent):

```json
{"wandb_base_urls": ["https://tracking.example.org"]}
```

Apply the setting at the server, which runs the receiver. Job-local
resources cannot grant approval. Only approve backends trusted with the site's
W&B key and tracking data. Configure proxies in the site process environment;
job settings cannot override proxies or disable TLS verification.

### 4. Run the Experiment

```bash
python job.py
```

---

## Accessing Results

### View on WandB Dashboard

1. Visit https://wandb.ai/
2. Login with your credentials
3. Navigate to your project ("wandb-experiment" by default)
4. View your runs with metrics, charts, and system info

### Local Files

WandB also creates a local `wandb` directory:
```bash
ls /tmp/nvflare/jobs/workdir/server/wandb/
```

With `mode: "online"`, these files sync automatically to the WandB cloud.

---

## How It Works

### Logging Metrics (in `client.py`)

Your training script logs metrics using NVFlare's tracking API:

```python
from nvflare.client.tracking import WandBWriter

wandb = WandBWriter()
wandb.log({"train/loss": loss, "train/accuracy": accuracy}, step=epoch)
```

This creates a **local event** (`analytix_log_stats`) on the **NVFlare Client** side.

### Streaming to the Server

```python
# All clients stream to server, server logs to WandB
add_experiment_tracking(recipe, "wandb", tracking_config=wandb_config)
```

**Event Flow**:
1. User's training script (`client.py`) logs metrics via `WandBWriter`
2. NVFlare Client creates local event: `analytix_log_stats`
3. `ConvertToFedEvent` widget converts event to federated event: `fed.analytix_log_stats`
4. Federated event sent to NVFlare Server
5. `WandBReceiver` on server listens for `fed.analytix_log_stats`
6. Receiver writes to WandB

**Result**: Single centralized WandB run with all clients' metrics combined.

### Key Terminology

To avoid confusion:
- **`client.py`**: Your training script (user code that logs metrics)
- **NVFlare Client**: The FL client runtime that executes your training script
- **NVFlare Server**: The FL server that coordinates training
- **Receiver**: Component on the NVFlare Server that listens for `fed.analytix_log_stats`

---

## Configuration Options

### Change Project/Run Name

```python
wandb_config = {
    "mode": "online",
    "wandb_args": {
        "project": "my-fl-project",
        "name": "experiment-001",
        "tags": ["production", "v2"],
        "notes": "Testing new architecture",
        "config": {
            "learning_rate": 0.001,
            "batch_size": 32,
        }
    }
}
```

### Offline Mode

For environments without internet:

```python
wandb_config = {
    "mode": "offline",  # Logs locally, sync later
    "wandb_args": {...}
}
```

Then sync later:
```bash
wandb sync /tmp/nvflare/jobs/workdir/server/wandb/
```

### CLI Arguments

The example supports several CLI arguments:

```bash
python job.py \
    --n_clients 3 \
    --num_rounds 10 \
    --script client.py
```

- `--n_clients`: Number of clients (default: 2)
- `--num_rounds`: Training rounds (default: 5)
- `--script`: Training script path (default: client.py)
- `--launch_external_process`: Run training in external process

To export the Recipe job without running it:

```bash
python job.py --export --export-dir /tmp/nvflare/jobs/job_config
```

---

## Client Code Integration

In your training script:

```python
from nvflare.client.tracking import WandBWriter

# Create writer
wandb = WandBWriter()

# Log metrics
for epoch in range(num_epochs):
    loss = train_one_epoch()
    accuracy = evaluate()

    # Log to WandB (through NVFlare)
    wandb.log({
        "train/loss": loss,
        "train/accuracy": accuracy,
        "epoch": epoch,
    }, step=global_step)

# Log artifacts
wandb.log_artifact("/path/to/model.pth", "model", "checkpoint")
```

**Note**: Uses `WandBWriter` instead of native `wandb.log()` for NVFlare integration.

---

## Advanced: Custom WandB Configuration

### Add Custom Metrics

```python
from nvflare.client.tracking import WandBWriter

writer = WandBWriter()

# Log metrics
writer.log({"metrics/accuracy": accuracy}, step=step)

# Log multiple metrics at once
writer.log({
    "metrics/accuracy": accuracy,
    "metrics/f1_score": f1,
    "metrics/precision": precision
}, step=step)
```

**Note**: For advanced WandB visualizations (like `wandb.plot.*`), use the native WandB API directly in your script alongside WandBWriter for basic metrics.

### Log System Metrics

WandB automatically tracks:
- GPU utilization
- CPU usage
- Memory consumption
- Network I/O

View in the "System" tab of your run.

---

## Troubleshooting

### "Not logged in" Error

Make sure to run `wandb.login()` before starting the job:
```bash
python3 -c "import wandb; wandb.login()"
```

### Metrics Not Appearing

Check that WandB mode is "online":
```python
wandb_config = {"mode": "online", ...}
```

---

## Additional Resources

- [Weights & Biases Documentation](https://docs.wandb.ai/)
- [WandB Python Library](https://docs.wandb.ai/ref/python/)
- [Experiment Tracking Guide](https://nvflare.readthedocs.io/en/main/programming_guide/experiment_tracking.html)
- [Recipe API Documentation](https://nvflare.readthedocs.io/en/main/user_guide/data_scientist_guide/job_recipe.html)
