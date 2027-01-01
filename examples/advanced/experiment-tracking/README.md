# Experiment Tracking Overview

This section demonstrates how NVIDIA FLARE supports flexible experiment tracking through various backends such as MLflow, TensorBoard, and Weights & Biases.

## Overview

These examples use the Recipe API with the `add_experiment_tracking()` utility for simplified configuration:

```python
from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.recipe import SimEnv
from nvflare.recipe.utils import add_experiment_tracking

# Create your training recipe
recipe = FedAvgRecipe(
    name="my_job",
    min_clients=2,
    num_rounds=5,
    # Model can be class instance or dict config:
    model=MyModel(),
    # Alternative: model={"class_path": "mymodule.MyModel", "args": {}},
    # For pre-trained weights: initial_ckpt="/server/path/to/pretrained.pt",
    train_script="train.py",
)

# Add experiment tracking with ONE line!
add_experiment_tracking(recipe, "mlflow")  # or "tensorboard" or "wandb"

env = SimEnv(num_clients=2)
run = recipe.execute(env)
```

## How Metric Tracking Works

Understanding the flow from logging metrics in your training code to viewing them in tracking tools:

### 1. Logging Metrics (in `client.py`)

Your training script logs metrics using NVFlare's tracking API:

```python
from nvflare.client.tracking import SummaryWriter

summary_writer = SummaryWriter()
summary_writer.add_scalar("train_loss", loss_value, step=epoch)
```

This creates a **local event** called `analytix_log_stats` on the **NVFlare Client** side.

### 2. Event Flow

Clients stream their metrics to the server:

**Flow**:
1. User's training script (`client.py`) logs metrics via `SummaryWriter`
2. NVFlare Client creates local event: `analytix_log_stats`
3. `ConvertToFedEvent` widget converts event to federated event: `fed.analytix_log_stats`
4. Federated event sent to NVFlare Server
5. Receiver on server listens for `fed.analytix_log_stats`
6. Receiver writes to tracking backend (MLflow/TensorBoard/WandB)

**Result**: All client metrics collected in one central location.

### 3. Key Terminology

To avoid confusion:

- **`client.py`**: Your training script (user code that logs metrics)
- **NVFlare Client**: The FL client runtime that executes your training script
- **NVFlare Server**: The FL server that coordinates training
- **Receiver**: Component on the NVFlare Server that listens for `fed.analytix_log_stats`

### 4. Benefits

**Pluggable Backends**: Your training script (`client.py`) doesn't change when switching between MLflow, TensorBoard, or WandB. Only the receiver configuration changes.

---

## Examples

All examples use the Recipe API for simplified configuration. Choose your preferred tracking framework:

---

### Prerequisites

Create and activate a virtual environment. Each backend's requirements
include NVFlare, PyTorch and the selected tracking package.

This folder contains examples for [experiment tracking](https://nvflare.readthedocs.io/en/main/programming_guide/experiment_tracking.html)
using [NVIDIA FLARE](https://nvflare.readthedocs.io/en/main/index.html) to
train an image classifier using federated averaging ([FedAvg](https://arxiv.org/abs/1602.05629)) and
[PyTorch](https://pytorch.org/) as the deep learning training framework.

---

### TensorBoard

The `tensorboard` folder contains the [TensorBoard Streaming](./tensorboard/README.md) example
showcasing centralized TensorBoard streaming from clients to server using the Recipe API.

**Key Features**:
- Simple one-line integration: `add_experiment_tracking(recipe, "tensorboard")`
- Automatic server-side aggregation of client metrics
- View all client metrics in a single TensorBoard dashboard

### MLflow

The `mlflow` folder contains [two examples](./mlflow/README.md) demonstrating different MLflow configurations:

1. **`hello-pt-mlflow`**: PyTorch with MLflow
2. **`hello-lightning-mlflow`**: PyTorch Lightning integration with MLflow

**Key Features**:
- Experiment and run management
- Automatic metric logging and artifact storage

### Weights and Biases

The `wandb` folder contains the [Hello PyTorch with Weights and Biases](./wandb/README.md) example
showing how to use W&B for experiment tracking.

**Key Features**:
- Online/offline mode support
- Rich experiment dashboards
- One view of all client metrics

---

## Quick Start Guide

Run these commands from the downloaded `experiment-tracking` directory.

### 1. Choose and configure a tracking backend

Run the command for the backend you want to use.

**MLflow**

```bash
python -m pip install -r mlflow/requirements.txt
```

**TensorBoard**

```bash
python -m pip install -r tensorboard/requirements.txt
```

**Weights & Biases**

```bash
python -m pip install -r wandb/requirements.txt
wandb login
```

See the backend READMEs for configuration and results.

- [MLflow](./mlflow/README.md)
- [TensorBoard](./tensorboard/README.md)
- [Weights & Biases](./wandb/README.md)

### 2. Download Data

```bash
./prepare_data.sh
```

### 3. Run Example

**TensorBoard**:

```bash
cd tensorboard
python job.py
```

**Weights & Biases**:

```bash
cd wandb
python job.py
```

**MLflow**:

Choose `hello-pt-mlflow` or `hello-lightning-mlflow`, then run:

```bash
cd mlflow/<example-name>
python job.py
```

### 4. View Results

**TensorBoard**:
```bash
tensorboard --logdir=/tmp/nvflare/jobs/workdir/server/simulate_job/tb_events
```

**MLflow**: Locate `mlflow.db` in the job-result directory of the site
running the receiver. Use the absolute path printed by `find` to open the UI.

```bash
find /tmp/nvflare/jobs/workdir -type f -name mlflow.db
mlflow ui --backend-store-uri sqlite:////absolute/path/to/mlflow.db
```

**Weights & Biases**:
Visit your W&B dashboard at https://wandb.ai

---

## Adding Tracking to Your Own Recipe

The receiving site sets one external MLflow endpoint per study in
`mlflow_study_tracking_uris` in `local/resources.json`. The receiver uses that
endpoint automatically and otherwise writes to job-local SQLite. See the
[tracking configuration guide](../../../docs/programming_guide/experiment_tracking/experiment_tracking_apis.rst)
for deployment and upgrade details.

```python
from nvflare.recipe.utils import add_experiment_tracking

# After creating your recipe
add_experiment_tracking(recipe, "mlflow", tracking_config={
    "kw_args": {
        "experiment_name": "my-experiment",
        "run_name": "my-run",
    }
})
```

To record metrics at each site instead, configure the receiver in the client
job configuration. See
[Streaming metrics to FL clients](https://nvflare.readthedocs.io/en/main/programming_guide/experiment_tracking/experiment_tracking_apis.html#streaming-metrics-to-fl-clients).

---

## Additional Resources

- [Experiment Tracking Programming Guide](https://nvflare.readthedocs.io/en/main/programming_guide/experiment_tracking.html)
- [Recipe API Documentation](https://nvflare.readthedocs.io/en/main/user_guide/data_scientist_guide/job_recipe.html)
- [Client Tracking APIs](https://nvflare.readthedocs.io/en/main/programming_guide/experiment_tracking/experiment_tracking_apis.html)
