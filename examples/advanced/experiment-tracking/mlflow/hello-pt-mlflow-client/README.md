# Hello PyTorch with MLflow: Client-Side Metric Streaming

This example uses the Recipe API to install an MLflow receiver on each client.
The FedAvg recipe also forwards analytics to the FL server, even when there is
no MLflow receiver there.

## Key Differences from Server-Side Tracking

**Server-Side** (`hello-pt-mlflow`):
- All client metrics stream to the server
- Centralized view in one MLflow instance
- Server handles MLflow authentication

**Client-Side** (this example):
- Each client has its own MLflow receiver
- Site-specific metric tracking
- Each site can optionally point at its own MLflow server

## Overview

This example shows how to configure per-client MLflow tracking:

```python
from model import SimpleNetwork

from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.recipe import SimEnv, add_experiment_tracking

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

# Install MLflow receivers only on the clients.
add_experiment_tracking(
    recipe,
    "mlflow",
    client_side=True,
    server_side=False,
)

env = SimEnv(num_clients=2)
run = recipe.execute(env)
```

The example uses the existing placement flags. In a new recipe,
`add_experiment_tracking(recipe, "mlflow", client_metrics="client")`
installs the same client receivers. For server-side MLflow tracking on
this FedAvg recipe, use the default call with its existing forwarding routes.

```python
add_experiment_tracking(recipe, "mlflow")
```

**Key points**:
- `client_side=True, server_side=False` installs a receiver on each client.
- Each receiver listens for local events and uses the site's configured study
  endpoint or a job-local SQLite database.
- The default `experiment_name` and configured run-name suffix are
  `fedavg_mlflow_client-experiment` and `fedavg_mlflow_client-Client`; the
  receiver adds site and job identifiers to the final run name.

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

Without a configured study endpoint, each receiver creates
`<site-workspace>/<job-id>/mlflow.db`. Use `find` to locate each database
in the example's default simulation workspace.

### View Site-1 Metrics:
```bash
find /tmp/nvflare/jobs/workdir/fedavg_mlflow_client/site-1 -type f -name mlflow.db
mlflow ui --backend-store-uri sqlite:////absolute/path/to/site-1/mlflow.db
```

Open browser to `http://localhost:5000`

### View Site-2 Metrics:
```bash
find /tmp/nvflare/jobs/workdir/fedavg_mlflow_client/site-2 -type f -name mlflow.db
mlflow ui --backend-store-uri sqlite:////absolute/path/to/site-2/mlflow.db --port 5001
```

Open browser to `http://localhost:5001`

---

## How It Works

### Step 1: Logging Metrics (in `client.py`)

Your training script logs metrics using NVFlare's tracking API:

```python
from nvflare.client.tracking import MLflowWriter

mlflow = MLflowWriter()
mlflow.log_metric("accuracy", acc, step=epoch)
```

This creates a **local event** (`analytix_log_stats`) on the **NVFlare Client** side.

### Step 2: Local Event Handling

1. Each client's `MLflowReceiver` listens for `analytix_log_stats` and writes
   the site's metrics to its configured MLflow backend.
2. The FedAvg recipe's `ConvertToFedEvent` also sends the record to the server
   as `fed.analytix_log_stats`. Other server components subscribed to that event
   can receive it.

Check the event routes and MLflow destinations before logging sensitive data.

### Key Terminology

To avoid confusion:
- **`client.py`**: Your training script (user code that logs metrics)
- **NVFlare Client**: The FL client runtime that executes your training script
- **Client-Side Tracking**: Receiver deployed on NVFlare Client (this example)
- **Local event** — `analytix_log_stats` originates on the client.
- **Federated event** — `fed.analytix_log_stats` travels to the server.

---

## Comparison: Server vs Client Tracking

| Aspect | Server-Side | Client-Side (This Example) |
|--------|-------------|----------------------------|
| **Default SQLite location** | Server workspace | Each client's workspace |
| **Event Type** | `fed.analytix_log_stats` | `analytix_log_stats` |
| **Receiver Location** | Server | Each client |
| **MLflow UI with SQLite** | Single instance | One per site |
| **FedAvg forwarding** | Enabled | Enabled |
| **Use Case** | Centralized monitoring | Site-specific analysis |

---

## Customization

### Configure the Tracking Backend

Each site's administrator can configure an external MLflow URL for the study in
`mlflow_study_tracking_uris` in the site's `local/resources.json`. Otherwise,
each receiver creates its own job-local SQLite database.

For different configuration at each site, create per-site client apps before
targeting each site explicitly:

```python
from nvflare.recipe import set_per_site_config

sites = ["site-1", "site-2"]
recipe = FedAvgRecipe(...)
set_per_site_config(recipe, {site: {} for site in sites})

for site in sites:
    add_experiment_tracking(
        recipe,
        "mlflow",
        tracking_config={
            "kw_args": {"experiment_name": f"{site}-experiment"},
        },
        client_side=True,
        server_side=False,
        clients=[site],
    )
```

Targeted `clients=[...]` placement requires per-site configuration when the recipe is
constructed; it cannot split an existing `@ALL` client app after the fact.

### Add Experiment Tags

```python
add_experiment_tracking(
    recipe,
    "mlflow",
    tracking_config={
        "tracking_uri": None,
        "kw_args": {
            "experiment_name": "local-client-experiment",
            "run_name": "client-run-001",
            "experiment_tags": {"receiver": "client"},
        },
    },
    client_side=True,
    server_side=False,
)
```

### Remote MLflow Server

Set the study's endpoint in `mlflow_study_tracking_uris` in each receiving site's
`local/resources.json`, then enable client-side tracking in the recipe.

```python
add_experiment_tracking(recipe, "mlflow", client_side=True, server_side=False)
```

Each client uses its own site configuration and MLflow credentials.

---

## Additional Resources

- [MLflow Documentation](https://www.mlflow.org/docs/latest/index.html)
- [Experiment Tracking Guide](https://nvflare.readthedocs.io/en/main/programming_guide/experiment_tracking.html)
- [Recipe API Documentation](https://nvflare.readthedocs.io/en/main/user_guide/data_scientist_guide/job_recipe.html)
