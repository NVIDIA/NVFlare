# Agent Skills: Convert a Hugging Face Trainer Project

This example demonstrates using the NVFLARE Convert Hugging Face Agent Skill
with Codex or Claude Code. The standalone Transformers `Trainer` project is
converted to a two-site NVFLARE FedAvg job.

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
huggingface-conversion/
├── prompt.md               # prompt for the coding agent
├── README.md
├── requirements.txt        # NVFLARE and source dependencies
└── source/
    ├── train.py            # standalone Transformers Trainer workflow
    ├── train.jsonl         # synthetic training records
    ├── valid.jsonl         # synthetic validation records
    └── requirements.txt    # source-project dependencies
```

## Data

The JSONL files contain synthetic text classification records. The tiny public
model is downloaded on first run, so running the source workload requires
Internet access or a pre-populated Hugging Face cache.

The training file contains four records and the validation file contains two.
The prompt asks the agent to split each file deterministically between the
two clients without overlap. Each client gets two training records and one
validation record so both can evaluate the global model before training.

## Model

`source/train.py` constructs a Transformers `Trainer` with an accuracy metric
and trains for one epoch. The federated job keeps that budget of one local
epoch per client in each of the two rounds.

## Run Agent Conversion

Review [prompt.md](prompt.md). It lets the agent download required public model
files that are missing from the cache and proceed without further confirmation.

Open this example directory in Codex or Claude Code and choose one option.

- **Paste the prompt.** Copy the full text of `prompt.md`, paste it into the
  chat, and send it.
- **Let the agent read the file.** Send `Follow the instructions in ./prompt.md`.

## Run the Starting Project

Run the standalone source project with:

```bash
cd source
python train.py
```

## Output Summary

The coding agent reports the validation result and artifact paths. Review its
changes before using the pattern with real data.
