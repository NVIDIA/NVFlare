# Agent Skills: Federated Statistics for Tabular Data

This example demonstrates using the NVFLARE Federated Statistics Agent Skill
with Codex or Claude Code. The coding agent creates and validates an NVFLARE
statistics job from per-site synthetic CSV files.

## Install

Use Codex or Claude Code with a Python virtual environment. Install Node.js
22.20.0 or later with `npx` to run the skill setup commands.

- A Git checkout or source ZIP requires NVFLARE 2.10.x for shared histogram edges.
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
fedstats-tabular/
├── prompt.md               # prompt for the coding agent
├── README.md
├── generate_data.py        # creates deterministic per-site CSV files
├── requirements.txt
└── data/                   # generated site-1/ and site-2/ CSV inputs
```

## Data

Generate two site-local synthetic CSV files. Each site has 110 rows so a
10-bin histogram is valid with the recipe's default data-cleaning rules.

```bash
python generate_data.py
```

## Run Agent Workflow

Review [prompt.md](prompt.md). It lets the agent analyze the generated data and
validate the results without further confirmation.

Open this example directory in Codex or Claude Code and choose one option.

- **Paste the prompt.** Copy the full text of `prompt.md`, paste it into the
  chat, and send it.
- **Let the agent read the file.** Send `Follow the instructions in ./prompt.md`.

## Output Summary

The coding agent reports aggregate statistics and the result location. Review
the results and the proposed changes before using the workflow with real data.
