# NVFLARE Agent Skills: Runnable Examples

These examples are starting projects for a coding agent, not pre-built
NVFLARE jobs. Each directory contains an intentionally standalone workload
and a simple, goal-oriented prompt. This makes the agent-assisted behavior
easy to try before using it with a real project or data.

## One-time setup

Use Codex or Claude Code with a Python virtual environment. Install Node.js
22.20.0 or later with `npx` to run the skill setup commands.

- For a Git checkout or source ZIP, the training examples require NVFLARE
  2.9.0 or later. Both FedStats examples require NVFLARE 2.10.x for shared
  histogram edges.
- A standalone download requires NVFLARE 2.10.0 or later for
  `nvflare examples get` and `nvflare examples revision`. Keep the environment
  you used to download the example active during setup.

**Git checkout** — Run this command once from the NVFLARE repository root
for all five examples.

```bash
npx skills add ./skills --skill '*' -a codex -a claude-code -y
```

**Source ZIP** — Codex cannot discover skills installed only at the root of
an extracted ZIP. Run this command once in each example directory you use,
such as `examples/hello-world/agent-skills/pytorch-conversion`.

```bash
npx skills add ../../../../skills --skill '*' -a codex -a claude-code -y
```

**Standalone download** — If you used `nvflare examples get`, follow the
downloaded example's README to install the skills from its recorded revision.

## Run an example

1. Choose an example below. From its directory, run
   `python -m pip install -r requirements.txt` in the environment your agent
   uses. If you're following the self-paced course, reuse your NVFLARE 2.10
   environment.
   For either FedStats example, also run `python generate_data.py`.
2. Review the example's `prompt.md` and edit it if you want to change the task
   or permissions.
3. Open the example directory in Codex or Claude Code and choose one option.
   - **Paste the prompt.** Copy the full text of `prompt.md`, paste it into the
     chat, and send it.
   - **Let the agent read the file.** Send `Follow the instructions in ./prompt.md`.

The agent selects the appropriate NVFLARE skill from the task and the example files.

| Example | Workflow | Prompt |
| --- | --- | --- |
| [pytorch-conversion](pytorch-conversion) | Convert a plain PyTorch loop | [prompt.md](pytorch-conversion/prompt.md) |
| [lightning-conversion](lightning-conversion) | Convert a Lightning `Trainer` | [prompt.md](lightning-conversion/prompt.md) |
| [huggingface-conversion](huggingface-conversion) | Convert a Transformers `Trainer` | [prompt.md](huggingface-conversion/prompt.md) |
| [fedstats-tabular](fedstats-tabular) | Compute statistics from per-site CSV files | [prompt.md](fedstats-tabular/prompt.md) |
| [fedstats-image](fedstats-image) | Compute statistics from per-site PNG files | [prompt.md](fedstats-image/prompt.md) |

All data in these directories is synthetic. Review the agent's proposed changes
before accepting them. Do not use generated simulation settings or privacy
defaults as an approval to apply the same choices to production data.
