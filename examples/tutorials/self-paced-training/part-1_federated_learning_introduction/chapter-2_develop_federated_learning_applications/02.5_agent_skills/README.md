# Develop Federated Applications with Agent Skills

This optional lesson uses the standalone
[Agent Skills examples](../../../../../hello-world/agent-skills/README.md)
to convert local training code or compute federated statistics. Describe your
goal to a coding agent such as Codex or Claude Code; the agent selects the
appropriate NVFLARE skill and creates a job using the Client and Recipe APIs.

Start with the PyTorch conversion example, or choose the framework or data
type you already use. Each example contains synthetic inputs and its own
setup, prompt, and validation instructions.

| Example | What you give the agent | Goal |
| --- | --- | --- |
| [PyTorch](../../../../../hello-world/agent-skills/pytorch-conversion/README.md) | A local PyTorch training project | Convert it to federated learning and validate it locally |
| [PyTorch Lightning](../../../../../hello-world/agent-skills/lightning-conversion/README.md) | A Lightning Trainer project | Convert the trainer to a federated workflow |
| [Hugging Face](../../../../../hello-world/agent-skills/huggingface-conversion/README.md) | A Transformers Trainer project | Convert the trainer to a federated workflow |
| [Tabular statistics](../../../../../hello-world/agent-skills/fedstats-tabular/README.md) | Per-site CSV files | Calculate and validate federated statistics |
| [Image statistics](../../../../../hello-world/agent-skills/fedstats-image/README.md) | Per-site PNG files | Calculate and validate federated image statistics |

## Try an example

1. Use the NVFLARE 2.10 environment from the course setup. Install Node.js 22.20.0 or later with npm and `npx` for the skill setup commands.
   - **Git checkout** — Follow the [one-time skill setup](../../../../../hello-world/agent-skills/README.md#one-time-setup)
     at the repository root.
   - **Source ZIP** — Run the following command in each example directory
     you use, such as `examples/hello-world/agent-skills/pytorch-conversion`,
     so Codex can find the skills.

     ```bash
     npx skills add ../../../../skills --skill '*' -a codex -a claude-code -y
     ```

2. In the selected example directory, run `python -m pip install -r requirements.txt`.
   For either FedStats example, run `python generate_data.py` to prepare the data.
3. Review the example's `prompt.md`. You can edit it to describe your goal
   in your own words. Open the example directory in your coding agent.
   Either paste the full text of `prompt.md` into the chat or send
   `Follow the instructions in ./prompt.md` to have the agent read the file.
4. Review the generated client and job code and the local validation results.
   Inspect the reported metrics or statistics and ask the agent to explain
   how the generated code uses the Client and Recipe APIs.

For skill installation details and the supported workflows, see the
[Agent Skills guide](../../../../../../skills/README.md).

The Collab API lesson covers custom coordination algorithms. If you only
need the Client API, you can go straight to the [application development recap](../02.7_recap/recap.ipynb).

← [Survival analysis](../02.4_convert_machine_learning_to_federated_learning/02.4.3_convert_survival_analysis_to_federated_learning/convert_survival_analysis_to_fl.ipynb) · [Chapter guide](../README.md) · [Collab API](../02.6_collab_api/collab_api.ipynb) →
