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
     - :ref:`View prompt <agent-skills-pytorch-conversion-prompt>`
   * - :github_nvflare_link:`Convert a Lightning Trainer <examples/hello-world/agent-skills/lightning-conversion/README.md>`
     - ``skill-lightning-conversion``
     - :ref:`View prompt <agent-skills-lightning-conversion-prompt>`
   * - :github_nvflare_link:`Convert a Hugging Face Trainer <examples/hello-world/agent-skills/huggingface-conversion/README.md>`
     - ``skill-huggingface-conversion``
     - :ref:`View prompt <agent-skills-huggingface-conversion-prompt>`
   * - :github_nvflare_link:`Compute statistics from CSV files <examples/hello-world/agent-skills/fedstats-tabular/README.md>`
     - ``skill-fedstats-tabular``
     - :ref:`View prompt <agent-skills-fedstats-tabular-prompt>`
   * - :github_nvflare_link:`Compute statistics from PNG images <examples/hello-world/agent-skills/fedstats-image/README.md>`
     - ``skill-fedstats-image``
     - :ref:`View prompt <agent-skills-fedstats-image-prompt>`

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

Install your chosen example's dependencies before generating data or running
the agent. From the NVFlare root, replace ``pytorch-conversion`` below with
the name from the table without the ``skill-`` prefix, such as ``fedstats-image``.
If you're already in the example directory, skip the ``cd`` command.

.. code-block:: bash

   cd examples/hello-world/agent-skills/pytorch-conversion
   python -m pip install -r requirements.txt

**Prepare the data for FedStats.** For either FedStats example, run the
following command from its directory to generate synthetic data for two
sites. The training examples already include their data.

.. code-block:: bash

   python generate_data.py

Review and send the prompt
--------------------------

Open the example directory in Codex or Claude Code. Use the copy button
on the matching prompt below and paste it into the chat. Review the text
before sending it. Each prompt allows local validation without further
confirmation. The training prompts also allow downloads of public model
files. Edit these permissions as needed.

Each prompt comes from the example's ``prompt.md``. You can also review
that file locally and ask the agent to read it. If you downloaded a
different version of the example, use the prompt that came with it.

.. _agent-skills-pytorch-conversion-prompt:

PyTorch
~~~~~~~

.. literalinclude:: ../../../examples/hello-world/agent-skills/pytorch-conversion/prompt.md
   :language: text

.. _agent-skills-lightning-conversion-prompt:

Lightning
~~~~~~~~~

.. literalinclude:: ../../../examples/hello-world/agent-skills/lightning-conversion/prompt.md
   :language: text

.. _agent-skills-huggingface-conversion-prompt:

Hugging Face
~~~~~~~~~~~~

.. literalinclude:: ../../../examples/hello-world/agent-skills/huggingface-conversion/prompt.md
   :language: text

.. _agent-skills-fedstats-tabular-prompt:

FedStats for CSV files
~~~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../../../examples/hello-world/agent-skills/fedstats-tabular/prompt.md
   :language: text

.. _agent-skills-fedstats-image-prompt:

FedStats for PNG images
~~~~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../../../examples/hello-world/agent-skills/fedstats-image/prompt.md
   :language: text

Check the results
-----------------

Review the generated code and open the results reported by the agent.

- **Training** — Check that both clients participated in two FedAvg rounds
  and inspect the validation metrics.
- **FedStats** — Check that the aggregate statistics include both sites. The
  image example includes one deliberately corrupt PNG. Check that the
  global ``failure_count`` is 1.

See :ref:`Agent Conversion Skills <agent_conversion_skills>` for supported
inputs and validation checks before using your own project or data.
