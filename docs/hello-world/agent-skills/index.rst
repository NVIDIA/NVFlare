Hello Agent Skills
==================

Use Codex or Claude Code to build and test an NVFlare job on your computer.
Each example starts with standalone training code or synthetic data for two
sites. You give the agent a prompt, then review the code it generates and the
results of a local simulation.

Choose an example
-----------------

Start with PyTorch to see how a training loop becomes a federated averaging
(FedAvg) job. The two federated statistics (FedStats) examples compute
statistics across sites without training a model.

.. list-table::
   :header-rows: 1

   * - Example
     - Name for ``nvflare examples get``
     - Prompt
   * - :github_nvflare_link:`Convert a PyTorch training loop <examples/hello-world/agent-skills/pytorch-conversion/README.md>`
     - ``skill-pytorch-conversion``
     - :github_nvflare_link:`prompt.md <examples/hello-world/agent-skills/pytorch-conversion/prompt.md>`
   * - :github_nvflare_link:`Convert a Lightning Trainer <examples/hello-world/agent-skills/lightning-conversion/README.md>`
     - ``skill-lightning-conversion``
     - :github_nvflare_link:`prompt.md <examples/hello-world/agent-skills/lightning-conversion/prompt.md>`
   * - :github_nvflare_link:`Convert a Hugging Face Trainer <examples/hello-world/agent-skills/huggingface-conversion/README.md>`
     - ``skill-huggingface-conversion``
     - :github_nvflare_link:`prompt.md <examples/hello-world/agent-skills/huggingface-conversion/prompt.md>`
   * - :github_nvflare_link:`Compute statistics from CSV files <examples/hello-world/agent-skills/fedstats-tabular/README.md>`
     - ``skill-fedstats-tabular``
     - :github_nvflare_link:`prompt.md <examples/hello-world/agent-skills/fedstats-tabular/prompt.md>`
   * - :github_nvflare_link:`Compute statistics from PNG images <examples/hello-world/agent-skills/fedstats-image/README.md>`
     - ``skill-fedstats-image``
     - :github_nvflare_link:`prompt.md <examples/hello-world/agent-skills/fedstats-image/prompt.md>`

Set up the example
------------------

Activate the Python environment your coding agent will use. Choose the
instructions that match how you obtained the example.

**Download with the CLI.** With NVFlare 2.10 or later installed, run these
commands for PyTorch. If you already downloaded it in the Quick Start,
run only the ``cd`` command. For another example, use its name from the table
in both commands.

.. code-block:: bash

   nvflare examples get skill-pytorch-conversion
   cd skill-pytorch-conversion

The :doc:`examples CLI </user_guide/nvflare_cli/examples_command>` downloads
the revision that matches your installation. Follow the downloaded README
to install the matching skills and Python dependencies. Some versions include
the prompt directly in the README.

**Use a Git checkout or source ZIP.** Follow the
:ref:`skill installation instructions <agent_skills_install>` once at the
repository root for a Git checkout, or in each example directory for a ZIP.
To install the PyTorch example's dependencies, start at the NVFlare root.

.. code-block:: bash

   cd examples/hello-world/agent-skills/pytorch-conversion
   python -m pip install -r requirements.txt

**Prepare the data for FedStats.** For either FedStats example, run the
following command from its directory to generate synthetic data for two
sites. The training examples already include their data.

.. code-block:: bash

   python generate_data.py

Run and check the job
---------------------

Open the example directory in Codex or Claude Code. Review the prompt
before sending it. The prompts allow local validation without further
confirmation, and the training prompts allow downloads of public model files.
Edit these permissions if needed.

If your example includes ``prompt.md``, send this message in the agent's chat.

.. code-block:: text

   Follow the instructions in ./prompt.md

If the prompt is in the README, paste it into the chat instead.

Review the generated code and open the results reported by the agent.

- **Training** — Check that both clients participated in two FedAvg rounds
  and inspect the validation metrics.
- **FedStats** — Check that the aggregate statistics include both sites. The
  image example includes one deliberately corrupt PNG. Check that the
  global ``failure_count`` is 1.

See :ref:`Agent Conversion Skills <agent_conversion_skills>` for supported
inputs and validation checks before using your own project or data.
