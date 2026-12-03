# Hello PyTorch with MLflow: Client-Side Metric Streaming

This example demonstrates **site-specific (decentralized) MLflow tracking** using the Recipe API. Each client tracks its own metrics locally, enabling privacy-preserving metric collection without centralized server aggregation.

## Key Differences from Server-Side Tracking

**Server-Side** (`hello-pt-mlflow`):
- All client metrics stream to the server
- Centralized view in one MLflow instance
- Server handles MLflow authentication

**Client-Side** (this example):
- Each client has its own MLflow instance
- Site-specific metric tracking
- Each site manages its own MLflow server

## Overview

This example shows how to configure per-client MLflow tracking:

```python
from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.recipe import SimEnv
from nvflare.recipe.utils import add_experiment_tracking
from model import SimpleNetwork

# Create recipe WITHOUT default server-side tracking
recipe = FedAvgRecipe(
    name="fedavg_mlflow_client",
    min_clients=2,
    num_rounds=5,
    # Model can be class instance or dict config:
    model=SimpleNetwork(),
    # Alternative: model={"class_path": "model.SimpleNetwork", "args": {}},
    # For pre-trained weights: initial_ckpt="/server/path/to/pretrained.pt",
    train_script="client.py",
)

# Add one job-local receiver at each client; no server-side receiver.
add_experiment_tracking(
    recipe,
    "mlflow",
    tracking_config={"kw_args": {"experiment_name": "client-experiment"}},
    client_side=True,
    server_side=False,
)

env = SimEnv(num_clients=2)
run = recipe.execute(env)
```

**Key points**:
- `server_side=False` leaves metric handling on the clients.
- The helper configures receivers for local events (not `fed.` events).
- Each client writes to its own job-local SQLite database unless its administrator configures a study backend.

## Setup

### 1. Install Requirements

```bash
cd examples/advanced/experiment-tracking/mlflow
python -m pip install -r requirements.txt
```

### 2. Download Data

```bash
cd examples/advanced/experiment-tracking
./prepare_data.sh
```

### 3. Run the Experiment

```bash
cd examples/advanced/experiment-tracking/mlflow/hello-pt-mlflow-client
python job.py
```

---

## Accessing Results

Each client has a separate `mlflow.db` under its job-result directory. On each
site, locate that database and launch the UI using its absolute path:

```bash
find /tmp/nvflare/jobs/workdir -type f -name mlflow.db
mlflow ui --backend-store-uri sqlite:////absolute/path/to/mlflow.db
```

Open `http://localhost:5000` on that site.

---

## How It Works

This example demonstrates **client-side tracking** where each client keeps its own metrics locally.

### Step 1: Logging Metrics (in `client.py`)

Your training script logs metrics using NVFlare's tracking API:

```python
from nvflare.client.tracking import MLflowWriter

mlflow = MLflowWriter()
mlflow.log_metric("accuracy", acc, step=epoch)
```

This creates a **local event** (`analytix_log_stats`) on the **NVFlare Client** side.

### Step 2: Local Event Handling

Unlike server-side tracking, there is **no event conversion** to federated events:

1. **`MLflowReceiver`** (deployed to each NVFlare Client)
   - Listens for **local event**: `analytix_log_stats` (NOT `fed.analytix_log_stats`)
   - Writes metrics to a job-local SQLite database by default
   - Sends metrics to a remote backend only when the site approves one for the study

2. **No `ConvertToFedEvent` widget**
   - Local events stay local
   - Server never receives metrics

### Result

Each client has a separate MLflow store by default. A configured study backend
receives that site's metrics.

### Key Terminology

To avoid confusion:
- **`client.py`**: Your training script (user code that logs metrics)
- **NVFlare Client**: The FL client runtime that executes your training script
- **Client-Side Tracking**: Receiver deployed on NVFlare Client (this example)
- **Local Event**: `analytix_log_stats` - stays on the client
- **Federated Event**: `fed.analytix_log_stats` - sent to server (NOT used in this example)

---

## Comparison: Server vs Client Tracking

| Aspect | Server-Side | Client-Side (This Example) |
|--------|-------------|----------------------------|
| **Metrics Location** | Centralized on server | Distributed per site |
| **Event Type** | `fed.analytix_log_stats` | `analytix_log_stats` |
| **Receiver Location** | Server | Each client |
| **MLflow UI** | Single instance | One per site |
| **Privacy** | Server sees all metrics | Sites use local stores by default |
| **Use Case** | Centralized monitoring | Site-specific analysis |

---

## Customization

### Configure the Tracking Backend

Each site's administrator can configure an external MLflow URL for the study in
`mlflow_study_tracking_uris` in the site's `local/resources.json`. Otherwise,
the receiver creates a job-local SQLite database. A job-supplied URI can only
select a SQLite database inside that same job-result directory.

### Add Experiment Tags

```python
add_experiment_tracking(
    recipe,
    "mlflow",
    tracking_config={"kw_args": {"experiment_name": "client-experiment", "run_name": "client-run"}},
    client_side=True,
    server_side=False,
)
```

### Remote MLflow Server

Set the study's endpoint in `mlflow_study_tracking_uris` in each receiving site's
`local/resources.json`, then enable client-side tracking in the recipe.

The receiver selects that approved endpoint automatically. Configure MLflow
credentials in the receiving site's environment.

---

## Additional Resources

- [MLflow Documentation](https://www.mlflow.org/docs/latest/index.html)
- [Experiment Tracking Guide](https://nvflare.readthedocs.io/en/main/programming_guide/experiment_tracking.html)
- [Recipe API Documentation](https://nvflare.readthedocs.io/en/main/user_guide/data_scientist_guide/job_recipe.html)
