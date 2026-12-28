# Agent Skills: Convert a PyTorch Lightning Project

This example demonstrates using the NVFLARE Convert Lightning Agent Skill with
Codex or Claude Code. The starting project is a standalone, CPU-first Lightning
classifier inspired by AMES mutagenicity prediction. A coding agent converts
it to a two-site NVFLARE FedAvg job.

## Install

Use Codex or Claude Code with a Python virtual environment. Install Node.js
22.20.0 or later with `npx` to run the skill setup commands.

- A Git checkout or source ZIP requires NVFLARE 2.9.0 or later.
- A standalone download requires NVFLARE 2.10.0 or later for
  `nvflare examples get` and `nvflare examples revision`. Keep the environment
  you used to download the example active during setup.

With your agent's Python environment active, run this command from the
example directory to install NVFLARE and the example dependencies.

```bash
python -m pip install -r requirements.txt
```

### One-time skill setup

Choose the command that matches how you obtained the example.

**Git checkout** — Run once from the NVFLARE repository root for all five
examples, then return to this directory.

```bash
npx skills add ./skills --skill '*' -a codex -a claude-code -y
```

**Source ZIP** — Run once in this example directory so Codex can find the
skills when you open it.

```bash
npx skills add ../../../../skills --skill '*' -a codex -a claude-code -y
```

**Standalone download** — If you used `nvflare examples get`, run this
command in the example directory to use its recorded revision.

```bash
NVFLARE_REVISION=$(nvflare examples revision) &&
npx skills add "https://github.com/NVIDIA/NVFlare/tree/${NVFLARE_REVISION}/skills" --skill '*' -a codex -a claude-code -y
```

## Code Structure

```text
lightning-conversion/
├── prompt.md               # prompt for the coding agent
├── README.md
├── requirements.txt        # NVFLARE and source dependencies
└── source/
    ├── data/
    │   ├── train.csv       # synthetic training records
    │   ├── valid.csv       # synthetic validation records
    │   └── test.csv        # synthetic held-out records
    ├── model.py            # Lightning character-level CNN and metrics
    ├── train.py            # standalone Trainer workflow
    └── requirements.txt    # source-project dependencies
```

## Data

The CSV files contain small, deterministic SMILES-like strings and synthetic
binary labels. They exercise molecular-string preprocessing without claiming
chemical validity or redistributing records from the AMES dataset. A fixed
character vocabulary keeps token IDs consistent across future federated sites,
and stable `record_id` values support partition auditing.

Every split is balanced and includes 25% hard counterexamples to the dominant
motif-label association. The converted simulation must deterministically
partition the train, validation, and test records into site-local files. It
must not pool records across sites.

## Model and Training

`source/model.py` defines `LitSmilesCNN`, including its AdamW optimizer,
training step, validation and test steps, and epoch-level accuracy and AUROC
metrics through `self.log`.

Standalone training runs for two epochs with a native Lightning `Trainer` and
selects `best_model.ckpt` by `val_auroc`. The conversion must preserve the
two-local-epoch budget and Lightning-native evaluation. It should report
`val_auroc` to the federated workflow for global model selection instead of
reloading a site-specific best checkpoint before model exchange.

## Run Agent Conversion

Review [prompt.md](prompt.md). It lets the agent download required public model
files that are missing from the cache and proceed without further confirmation.

Open this example directory in Codex or Claude Code and choose one option.

- **Paste the prompt.** Copy the full text of `prompt.md`, paste it into the
  chat, and send it.
- **Let the agent read the file.** Send `Follow the instructions in ./prompt.md`.

## Run the Starting Project

Run the starting standalone project with:

```bash
python source/train.py
```

The run writes `best_model.ckpt` and `metrics.json` under `source/outputs/`.
Expected Lightning setup messages and harmless small-loader warnings are
suppressed so the console shows one metrics line per epoch and a short final
summary. `MPLCONFIGDIR` defaults to the platform temporary directory (`/tmp` on
Linux and macOS) when it is not already set. Errors remain visible.

## Output Summary

The coding agent reports the validation result and artifact paths. Review its
changes before using the pattern with real data.
