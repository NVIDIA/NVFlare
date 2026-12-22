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

1. Follow the selected example's README to install its dependencies and the
   NVFLARE skills, and prepare its data when required. Use the NVFLARE checkout
   and environment selected for this course.
2. Open the example directory in your coding agent and use the prompt from
   its README. You can edit the prompt to describe your goal in your own words.
3. Review the generated client and job code, then follow the example's local
   validation instructions. Inspect the reported metrics or statistics and
   ask the agent to explain how the generated code uses the Client and Recipe APIs.

For skill installation details and the supported workflows, see the
[Agent Skills guide](../../../../../../skills/README.md).

## Continue the course

Return to the [application development introduction](../02.0_introduction/introduction.ipynb)
or continue with the [recap](../02.5_recap/recap.ipynb).
