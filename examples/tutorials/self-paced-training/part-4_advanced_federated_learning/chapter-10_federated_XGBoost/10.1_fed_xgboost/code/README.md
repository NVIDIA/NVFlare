# Compare federated XGBoost training schedules

Grow trees at three banks and compare both final ensembles on a common test set. This Recipe API example runs on a CPU without downloading data or requiring credentials.

## Install

Use a fresh Python 3.11 or newer virtual environment. On macOS use a separate environment from PyTorch and install `libomp` with Homebrew if needed. For a 2.10 release, run `python -m pip install -r requirements.txt` from this folder.

For a source checkout, start at the repository root and install the matching revision.

```bash
example=examples/tutorials/self-paced-training/part-4_advanced_federated_learning/chapter-10_federated_XGBoost/10.1_fed_xgboost/code
NVFL_BASE_VERSION=2.10.0 python -m pip install -e . "numpy>=1.23" "xgboost>=3.1,<3.4"
cd "$example"
```

## Code Structure

- [job.py](job.py) parses the options and runs the recipe.
- [client.py](client.py) loads training and validation data.
- [prepare_data.py](prepare_data.py) splits an optional local credit card fraud dataset.
- [evaluate.py](evaluate.py) compares both server models with a pooled reference.
- [requirements.txt](requirements.txt) lists the dependencies.

## Data

Each bank generates 300 training and 100 validation payments. The three columns are amount, distance and a new-device flag. The top fifth by a noisy risk score is labeled for review.

## Model

A binary logistic XGBoost classifier grows trees on the CPU. The uniform bagging mode divides the base learning rate by three. Cyclic uses the full rate.

## Client Code

`PaymentLoader` uses the client identity to select a seed or a folder of CSV files and returns a pair of XGBoost matrices. The built-in executor trains one tree per task.

## Job Recipe Code

[XGBBaggingRecipe](https://github.com/NVIDIA/NVFlare/blob/main/nvflare/app_opt/xgboost/recipes/bagging.py) provides the server workflow. Bagging appends the three sets of new trees after each round. Cyclic training passes the updated ensemble from one bank to the next. [job.py](job.py) configures the site loaders and starts the simulator.

```python
recipe = XGBBaggingRecipe(
    name=f"payments-{args.mode}",
    min_clients=len(SITES),
    training_mode=args.mode,
    num_rounds=args.rounds,
    learning_rate=0.3,
    max_depth=3,
    local_subsample=1.0,
    nthread=1,
)
folder = str(args.data_root.resolve() / "horizontal_xgb_data") if args.data_root else None
config = {site: {"data_loader": PaymentLoader(folder=folder)} for site in SITES}
set_per_site_config(recipe, config)
env = SimEnv(clients=list(config), workspace_root=args.workspace, log_config="progress")
run = recipe.execute(env)
```

## Run Job

```bash
python job.py
```

| Setting | Default |
| --- | --- |
| Clients | 3 |
| Mode | `bagging` |
| Rounds | 3 |
| Base learning rate | 0.3 |
| Maximum depth | 3 |
| Local subsample | 1.0 |

Use `python job.py --help` for all options. Set `--workspace` to choose a different root. The `NVFLARE_SIMULATOR_WORKSPACE_ROOT` environment variable takes precedence if set.

## Output

The default result folder is `/tmp/nvflare/simulation/payments-bagging`. Open `server/log.txt` and `site-1/log.txt` there to follow one task.

The final ensemble is `server/simulate_job/app_server/xgboost_model.json`. Each round adds three trees. The training summary shows local validation AUC. Use the comparison below to score the final server models.

## Customize the Run

Run the two schedules with the same round count and workspace root. These commands assume `NVFLARE_SIMULATOR_WORKSPACE_ROOT` is unset.

```bash
work=$(mktemp -d)
python job.py --workspace "$work" --mode bagging
python job.py --workspace "$work" --mode cyclic
python evaluate.py "$work"
python evaluate.py "$work" --threshold 0.3
```

The evaluation script also recreates the 900 synthetic training rows to fit a pooled reference. With the defaults, each model contains nine trees. The common test set has 500 payments, including 100 positives. The highest score shows whether any payment can reach the cutoff. A payment is flagged if its score reaches the cutoff. A hit is a flagged payment that is also labeled for review. Lowering the cutoff can increase the number flagged while leaving the ROC AUC unchanged.

Both modes require at least one round. Try `--rounds 1` for both jobs. Use a new workspace for each pair so an earlier checkpoint cannot affect the comparison.

### Optional credit card fraud experiment

Download and extract [the ULB dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) to a local folder. Replace the input path below. Use a fresh workspace with enough space for the split CSV copies. The preparation step creates a new data directory and refuses to overwrite an existing one.

```bash
work=$(mktemp -d)
python prepare_data.py /path/to/creditcard.csv "$work/data"
python job.py --workspace "$work" --mode bagging --data-root "$work/data"
python job.py --workspace "$work" --mode cyclic --data-root "$work/data"
python evaluate.py "$work" --data-root "$work/data"
```

Here the positive label means confirmed fraud. Both tree jobs use the horizontal training files. The pooled model uses the original training rows and all three models use the same held-out test set. The vertical files illustrate how a label owner and two other sites would divide the columns. See [the notebook](../fed_xgboost.ipynb) for the split sizes and the separate histogram experiments.

## Export and Deploy

```bash
python job.py --export --export-dir ./jobs
```

Inspect `jobs/payments-bagging/meta.json` and the application configurations before [deployment](https://github.com/NVIDIA/NVFlare/blob/main/docs/user_guide/data_scientist_guide/poc.rst). The job includes custom Python code. Each site must allow it and have the dependencies installed.

## Next Steps

Open [the walkthrough](../fed_xgboost.ipynb) or continue to [Secure Federated XGBoost with Homomorphic Encryption](../../10.2_secure_fed_xgboost/secure_fed_xgboost.ipynb).
