# Experiment Tracking Overview

This section demonstrates how NVIDIA FLARE supports flexible experiment tracking through various backends such as MLflow, TensorBoard, and Weights & Biases.

## Overview

The examples below use FedAvg and the Client API. The
[Collab example](https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/collab/experiment_tracking) uses the same
receivers to record client and coordinator experiments.

Use the Recipe API to choose where to handle client records. In this
example, FedAvg already forwards analytics. The default call installs a
server receiver that uses those routes.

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

# Use "tensorboard" for TensorBoard. For W&B, see the configuration below.
add_experiment_tracking(recipe, "mlflow")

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
summary_writer.add_scalar("train_loss", loss_value, global_step=epoch)
```

With the default in-process trainer, this creates a local `analytix_log_stats`
event on the NVFlare client. External and attached Client API trainers send
analytics directly to the server.

### 2. Event Flow

There are two patterns for metric delivery:

#### Pattern A: Server-Side Tracking (Default, Centralized)

**Flow**:
1. User's training script (`client.py`) logs metrics via `SummaryWriter`
2. NVFlare Client creates local event: `analytix_log_stats`
3. `ConvertToFedEvent` widget converts event to federated event: `fed.analytix_log_stats`
4. Federated event sent to NVFlare Server
5. Receiver on server listens for `fed.analytix_log_stats`
6. Receiver writes to tracking backend (MLflow/TensorBoard/WandB)

**Result**: All client metrics collected in one central location.

#### Pattern B: Client-Side Tracking (Decentralized)

**Flow**:
1. User's training script (`client.py`) logs metrics via `SummaryWriter`
2. NVFlare Client creates local event: `analytix_log_stats`
3. A receiver on each client listens for `analytix_log_stats`.
4. The receiver writes to that site's configured tracking backend.

Each client has its own receiver. The FedAvg recipe also forwards these
events to the FL server through `ConvertToFedEvent`, even when the job has
no server receiver. Check the forwarding routes and tracking destinations
before logging sensitive metrics.

### 3. Key Terminology

To avoid confusion:

- **`client.py`**: Your training script (user code that logs metrics)
- **NVFlare Client**: The FL client runtime that executes your training script
- **NVFlare Server**: The FL server that coordinates training
- **Server-Side Tracking**: Receiver deployed on NVFlare Server (listens for `fed.analytix_log_stats`)
- **Client-Side Tracking**: Receiver deployed on NVFlare Client (listens for `analytix_log_stats`)

### 4. Benefits

**Pluggable Backends**: Your training script (`client.py`) doesn't change when switching between MLflow, TensorBoard, or WandB. Only the receiver configuration changes.

**Flexible Deployment**: Choose centralized (server-side) or decentralized (client-side) tracking based on your privacy and operational needs.

## Configuration Flexibility

Choose where to install receivers and which tracking backend they use
without changing the training code. A client receiver can write to local
storage or to a remote service such as online W&B.

---

## Examples

All examples use the Recipe API for simplified configuration. Choose your preferred tracking framework:

---

### Prerequisites

Set up a virtual environment with NVFlare, PyTorch, and the tracking backend you intend to use: MLflow,
TensorBoard, or Weights & Biases. The tracking backend is not installed by `nvflare examples get`.
When using a downloaded example, keep the NVFlare distribution that supplied the example instead of replacing it
with another NVFlare version from an example requirements file.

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
- Separate client series at the server
- View all client metrics in a single TensorBoard dashboard

### MLflow

The `mlflow` folder contains [three examples](./mlflow/README.md) demonstrating different MLflow configurations:

1. **`hello-pt-mlflow`**: Server-side centralized tracking
2. **`hello-pt-mlflow-client`**: Site-specific decentralized tracking
3. **`hello-lightning-mlflow`**: PyTorch Lightning integration with MLflow

**Key Features**:
- Flexible server-side or client-side tracking
- Experiment and run management
- Automatic metric logging and artifact storage

### Weights and Biases

The [Hello PyTorch with Weights and Biases](./wandb/README.md) example
shows how to set the required `wandb_args` and choose server or client receivers.

**Key Features**:
- Online/offline mode support
- Rich experiment dashboards
- Configurable server or client-side tracking

---

## Quick Start Guide

Run these commands from the downloaded `experiment-tracking` directory.

### 1. Choose and configure a tracking backend

Install only the selected tracking package. These commands leave the installed NVFlare distribution unchanged:

**MLflow**:

```bash
python -m pip install mlflow
```

The `hello-lightning-mlflow` variant also requires PyTorch Lightning:

```bash
python -m pip install pytorch-lightning
```

**TensorBoard**:

```bash
python -m pip install tensorboard
```

**Weights & Biases**:

```bash
python -m pip install wandb
wandb login
```

The backend READMEs provide configuration and result-viewing details. When using a downloaded example, skip their
**Install Requirements** steps because those requirements may name a different NVFlare version:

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

Choose `hello-pt-mlflow`, `hello-pt-mlflow-client`, or `hello-lightning-mlflow`, then run:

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

Choose `client_metrics="client"` to install receivers at the clients or
`client_metrics="server"` to install a server receiver and add or reuse
forwarding. Forwarding carries all standard analytics records, including
text, parameters and tags from other writers. Both choices preserve
existing routes. Review the routes and storage destinations before logging
sensitive information.

The receiving site sets one external MLflow endpoint per study in
`mlflow_study_tracking_uris` in `local/resources.json`. The receiver uses that
endpoint automatically and otherwise writes to job-local SQLite. See the
[tracking configuration guide](../../../docs/programming_guide/experiment_tracking/experiment_tracking_apis.rst)
for deployment and upgrade details.

### Server-Side Tracking (Centralized)

```python
from nvflare.recipe import add_experiment_tracking

add_experiment_tracking(
    recipe,
    "mlflow",
    client_metrics="server",
    tracking_config={
        "kw_args": {"experiment_name": "my-experiment", "run_name": "my-run"},
    },
)
```

### Client-Side Tracking (Decentralized)

```python
# Add the receiver to every client, with no server-side receiver.
add_experiment_tracking(
    recipe,
    "mlflow",
    tracking_config={
        "kw_args": {"experiment_name": "local-client-experiment"},
    },
    client_metrics="client",
)
```

If sites need different experiment names, call
`set_per_site_config(recipe, {"site-1": {}, "site-2": {}})` immediately
after recipe construction to create per-site client apps, then call
`add_experiment_tracking()` once per configuration with `clients=[site_name]`.
The `clients` argument requires that per-site topology; it intentionally rejects a
recipe whose client app is deployed through the default `@ALL` target.

---

## Additional Resources

- [Experiment Tracking Programming Guide](https://nvflare.readthedocs.io/en/main/programming_guide/experiment_tracking.html)
- [Recipe API Documentation](https://nvflare.readthedocs.io/en/main/user_guide/data_scientist_guide/job_recipe.html)
- [Client Tracking APIs](https://nvflare.readthedocs.io/en/main/programming_guide/experiment_tracking/experiment_tracking_apis.html)
