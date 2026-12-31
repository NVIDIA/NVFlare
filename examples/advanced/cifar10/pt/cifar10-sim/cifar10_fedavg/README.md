# FedAvg Example

This directory implements [Federated Averaging (FedAvg)](https://arxiv.org/abs/1602.05629) for CIFAR-10 classification using NVFlare's FL simulator.

## Overview

FedAvg is the foundational federated learning algorithm that trains models across multiple clients by:
1. Broadcasting the global model to selected clients
2. Each client performs local training on their private data
3. Server aggregates client model updates by weighted averaging
4. Process repeats for multiple rounds

**Key Features:**
- Simple and efficient federated learning baseline
- Weighted aggregation based on client dataset sizes
- Supports various data heterogeneity levels (controlled by `alpha` parameter)
- Uses NVFlare's `FedAvgRecipe` for easy configuration

## Usage

### Basic Usage

Follow the [simulator setup and dataset preparation](../README.md) first. From the `cifar10_fedavg` directory,
run FedAvg with 8 clients, 50 rounds and α = 1.0.

```bash
python job.py --n_clients 8 --num_rounds 50 --alpha 1.0
```

### Command-line Arguments

#### Federated Learning Parameters
- `--n_clients` - Number of FL clients (default: `8`)
- `--num_rounds` - Number of FL rounds (default: `50`)
- `--partition_seed` - Seed for the Dirichlet split (default: `0`)
- `--alpha` - Data heterogeneity parameter (default: `0.5`)
  - Higher values (e.g., 1.0) tend to give clients more similar class distributions
  - Lower values (e.g., 0.1) = more heterogeneous/non-IID distribution

#### Training Parameters
- `--aggregation_epochs` - Local epochs per round (default: `4`)
- `--lr` - Initial learning rate (default: `0.05`)
- `--training_seed` - Optional base seed for shuffling, augmentation and dropout
- `--max_grad_norm` - Positive limit on the joint L2 norm of local gradients (default: `10`)
- `--no_grad_clip` - Disable clipping to reproduce the original optimizer settings
- `--batch_size` - Training batch size (default: `64`)
- `--num_workers` - Data loading workers (default: `2`)

#### Other Options
- `--name` - Custom job name (default: auto-generated)

### Reproducibility and numerical checks

The model initializes with seed 42. By default each client continues from the random state left by initialization.
Setting `--training_seed` starts a new random sequence for each client without changing the initial model or partition.
For example, the following command gives sites 1 through 8 training seeds 143 through 150.

```bash
python job.py --alpha 0.1 --partition_seed 1 --training_seed 143
```

The simulator assigns site 1 the base seed and adds one for each subsequent site. Zero is a valid base seed.
Even with fixed seeds, GPU algorithms and the order in which the server receives updates can affect results.

With heterogeneous data, a large gradient on one client can trigger a sequence of increasingly large
SGD updates and eventually a NaN loss (see [issue #5890](https://github.com/NVIDIA/NVFlare/issues/5890)).
By default each client clips gradients to a joint L2 norm of 10 after backpropagation and before each
SGD step. The initial learning rate stays at 0.05. Use `--no_grad_clip` for the original settings, or
`--max_grad_norm` to set a different limit.

If a loss or gradient becomes nonfinite, the client stops before the optimizer step and reports the site,
round, local epoch, batch and learning rate. Round, epoch and batch indices start at zero.

The cosine schedule spans `num_rounds × aggregation_epochs` local epochs and ends at 1% of the initial rate.
Reducing the round count also changes the early learning rates.

## Examples

### Lower heterogeneity (α=1.0)

```bash
python job.py --n_clients 8 --num_rounds 50 --alpha 1.0
```

Historical validation accuracy was about 89.4%.

### Moderate Heterogeneity (α=0.5)

```bash
python job.py --n_clients 8 --num_rounds 50 --alpha 0.5
```

Historical validation accuracy was about 88.5%.

### High Heterogeneity (α=0.1)

```bash
python job.py --n_clients 8 --num_rounds 50 --alpha 0.1
```

Historical validation accuracy was about 80.7%.

### Custom Learning Rate

```bash
python job.py --n_clients 8 --num_rounds 50 --alpha 0.1 --lr 0.03
```

### More Clients, Shorter Rounds

```bash
python job.py --n_clients 16 --num_rounds 100 --alpha 0.5 --aggregation_epochs 2
```

## Implementation Details

### Algorithm

FedAvg performs weighted averaging of client model updates:

```
# Server side (each round):
1. Send global model w_t to selected clients
2. Receive model updates Δw_i from each client i
3. Aggregate: w_{t+1} = w_t + Σ(n_i / n_total) * Δw_i
   where n_i is the number of training samples at client i
```

### Client Training

Each client (`client.py`):
- Loads the global model from the server
- Trains locally for `aggregation_epochs` epochs
- Computes model difference: Δw = w_local - w_global
- Sends Δw back to the server with metadata (number of training steps)

### Server Aggregation

The server uses NVFlare's default Aggregator:
- Weights each client's contribution by their training steps
- Applies weighted average to all model parameters
- Broadcasts the updated global model

### Data Heterogeneity

The `alpha` parameter controls data heterogeneity via Dirichlet sampling:
- **α = 1.0**: Lower heterogeneity
- **α = 0.5**: Moderate non-IID distribution
- **α = 0.3**: High non-IID distribution
- **α = 0.1**: Very high non-IID distribution

Lower alpha values make the federated learning task more challenging.

## Historical Performance Comparison

| Alpha | Val Accuracy | Description |
|-------|-------------|-------------|
| 1.0 | 89.4% | Lower heterogeneity |
| 0.5 | 88.5% | Moderate heterogeneity |
| 0.3 | 85.1% | High heterogeneity |
| 0.1 | 80.7% | Very high heterogeneity, challenging |

*These historical results predate default gradient clipping. They used 8 clients, 50 rounds and 4 local epochs per round.*

## Viewing Results

After running a job, view the training curves with TensorBoard:

```bash
tensorboard --logdir=/tmp/nvflare/simulation
```

Then open `http://localhost:6006` in your browser.

## Comparison with Other FL Algorithms

For highly heterogeneous data (α=0.1), consider more advanced algorithms:
- **[FedProx](../cifar10_fedprox/README.md)**: Adds proximal regularization
- **[FedOpt](../cifar10_fedopt/README.md)**: Server-side adaptive optimization
- **[SCAFFOLD](../cifar10_scaffold/README.md)**: Control variates for variance reduction

See the [main README](../README.md) for detailed comparisons.

## References

- [FedAvg Paper](https://arxiv.org/abs/1602.05629) - McMahan et al., 2017
- [NVFlare Documentation](https://nvflare.readthedocs.io/)
- [Dirichlet Distribution for Non-IID Data](https://arxiv.org/abs/2002.06440) - Wang et al., 2020

