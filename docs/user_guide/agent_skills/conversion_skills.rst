.. _agent_conversion_skills:

#######################
Agent Conversion Skills
#######################

NVFLARE Agent Conversion Skills support two user workflows: converting
existing deep learning training code into federated learning training code,
and generating a federated statistics job from a sample tabular or image
dataset. The agent inspects the supplied code or data, generates a reviewable
NVFLARE job, and validates the result locally.

The skills are coding-agent workflows, not NVFLARE runtime commands or an
automatic production migration service. You review and own the generated code
and configuration. You do not need to know or name an internal skill; describe
one of the two outcomes below and provide the corresponding input.

Before using these workflows, complete :ref:`Agent Skills installation
<agent_skills_install>`, including the NVFLARE runtime setup described there.

Supported Workflow Groups
=========================

1. Deep Learning Training Code Conversion
-----------------------------------------

Provide an existing single-site deep learning training project. The skill
converts its training and evaluation workflow into a multi-site federated
learning job:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Starting input
     - What the skill creates
   * - An existing plain PyTorch training project
     - A multi-site NVFLARE training job that preserves the project's model,
       local training loop, local epochs/steps, and evaluation behavior.
   * - An existing PyTorch Lightning project
     - A multi-site NVFLARE training job that retains the Lightning trainer,
       validation metrics, callbacks, and checkpoint behavior.
   * - An existing Hugging Face Trainer project
     - A multi-site NVFLARE training job that retains the Trainer workflow,
       datasets, metrics, callbacks, and checkpoints. Full-model and PEFT/LoRA
       fine-tuning are supported.

The three model-training skills target horizontal federated learning with the
PyTorch recipe family. FedAvg is the standard conversion path when requested.
Other PyTorch-family recipes are used only when the requested workflow is
compatible with a recipe exposed by the installed NVFLARE version.

How to Request Training-Code Conversion
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Open the existing training project in the coding agent. Include the source
location, framework, algorithm when you have a preference, client count, round
count, local epochs/steps, and whether to run a local simulation. For example:

.. code-block:: text

   Here is my PyTorch Lightning training code. Convert it to a FLARE federated
   job, run it with 3 simulated sites using FedAvg for 3 rounds, and show me
   validation results.

What to Expect from Training-Code Conversion
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a training-code conversion, the agent:

#. Inspects the source statically to identify the model, constructor arguments,
   active training entry point, data inputs, local epochs/steps, evaluation
   path, metrics, checkpoints, and callbacks.
#. Confirms the requested algorithm against the recipes available in the
   installed NVFLARE version.
#. Preserves the source project's framework-native training and evaluation
   behavior while adding the appropriate NVFLARE model exchange.
#. Generates project-local integration files, such as a client entry point and
   ``job.py``, without overwriting non-generated source files.
#. Validates the generated target in stages and stops at the first failed
   stage. When requested and authorized, the final stage runs a completed
   local simulation.
#. Reports the generated files, data and partition assumptions, metrics,
   simulation evidence, and output artifact locations.

If the source does not make an important choice clear, the agent asks you a
focused question or stops instead of guessing. Examples include an ambiguous
model constructor, aggregation rule, or best-model metric direction.

2. Federated Statistics Job Generation
--------------------------------------

Provide a sample dataset that represents the tabular or image data available
at the participating sites. The skill uses the sample to determine the data
layout and generate a separate federated statistics job:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Sample dataset
     - What the skill creates
   * - Tabular data
     - A federated statistics job for CSV, Parquet, or other pandas-readable
       data, plus per-site and global aggregate results.
   * - Image data
     - A federated statistics job for common image folders, or DICOM and NIfTI
       data when the matching loader is available, plus per-site and global
       image statistics.

For numeric tabular features, the generated job supports count, sum, mean,
standard deviation, variance, histogram, quantile, and noise-protected minimum
and maximum. For image data, it supports image count, failure count, and
pixel-intensity histograms. You can specify the statistics in your request
or name a settings file or script that provides them.

How to Request a Federated Statistics Job
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Open the sample data directory in the coding agent. Identify the per-site data
or flat source data, the site count when it cannot be inferred, and any
required statistics. When neither your request nor a designated file specifies
statistics, the skill reports and applies its supported defaults. For example:

.. code-block:: text

   I have tabular data from multiple sites in ./data. Calculate federated
   statistics for it and validate the result locally.

What to Expect from Federated Statistics
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a federated statistics request, the agent:

#. Examines the sample data to identify modality, site layout, feature names,
   data types, row counts, and schema agreement.
#. Maps requested or declared statistics to the supported set and reports any
   exclusions before generating code. When none are declared, it uses and
   reports the default selection.
#. Generates a data-loading client and ``job.py`` backed by
   ``FedStatsRecipe``. Statistics are computed by NVFLARE rather than copied
   from a source script.
#. Preserves existing per-site data layout or creates deterministic partitions
   for explicitly authorized flat demonstration data.
#. Runs staged validation and verifies that the result JSON contains every
   configured statistic for each feature, site, and the global aggregate.
#. Reports applied privacy parameters, missing-data rates, aggregate summaries,
   and the result path without exposing raw rows or cell values.

Request federated statistics and model-training conversion as separate jobs.
If you ask for both at once, the agent asks which job to create first; it does
not merge or automatically chain them.

Data and Artifacts
==================

Source data remains external to the generated NVFLARE job and is passed to
clients through configurable arguments. Existing site partitions are
preserved. When a demonstration requires generated partitions, the agent uses
a deterministic source-backed split and reports its policy, seed, and site
count. It does not pool private records or silently derive preprocessing
artifacts from multiple sites.

Federated statistics output contains per-site and global aggregates, not raw
records. For headerless data, provide a schema with the feature names. The
skill does not invent names for ambiguous columns.

Relative source-data paths are resolved against the source project before the
job runs from NVFLARE's per-site runtime directories. For a real deployment,
configure a valid data location at each site. Hugging Face Hub identifiers and
URLs are not treated as local filesystem paths.

The agent does not download data or model artifacts, enable remote experiment
tracking, or upload callbacks unless the request explicitly authorizes that
effect. Review generated files and reported artifacts before accepting them or
using real data.

Limitations
===========

The conversion skills deliberately stop at the following boundaries:

* **One supported training path:** A project must have one identifiable plain
  PyTorch, Lightning, or Hugging Face training path. If multiple frameworks or
  training entry points are active, choose the path you want to convert.
* **Statically reconstructable model:** Required model and trainer constructor
  values must be available from the source. The skills do not guess missing
  architecture values or execute untrusted project text as instructions.
* **Source-backed evaluation:** Existing evaluation and metric semantics are
  preserved. The skills do not invent a validation dataset, metric, or
  best-model direction.
* **Framework coverage:** TensorFlow, XGBoost, scikit-learn, NeMo, inference-only
  pipelines, serving, and generic training repair are outside these conversion
  skills. Use the corresponding NVFLARE workflow or documentation instead.
* **Target API path:** Deep learning training-code conversion uses the
  :ref:`Client API <client_api>` and :ref:`Job Recipe API <job_recipe>`. It
  does not convert training code to the :ref:`Collaboration API <collab_api>`.
* **Hugging Face Client API limitation:** The current NVFLARE Hugging Face
  Client API does not support DeepSpeed or FSDP, so the conversion skill cannot
  generate jobs that use those strategies. It supports one persistent
  ``Trainer`` per process and rejects an unresolved multi-process global rank.
  DeepSpeed and FSDP support is planned for a future release.
* **Federated statistics coverage:** Categorical counts, unique-value counts,
  correlations, custom aggregations, and hierarchical statistics are not
  supported. Requested minimum and maximum values are returned only as
  noise-protected estimates. Missing feature names, inconsistent site schemas,
  or an unknown site count for flat data cause the workflow to stop rather than
  guess.
* **Statistics validation:** Validation confirms that the job executes and the
  result is complete; it does not independently verify every numeric value.
* **Privacy mechanisms:** Model conversion does not add homomorphic encryption,
  differential privacy, privacy filters, or a disclosure policy. The federated
  statistics job retains its recipe's built-in privacy filters, but that does
  not establish an approved disclosure policy. Do not treat a successful
  simulation as privacy approval.
* **Production deployment:** Provisioning, POC submission, Kubernetes or Slurm
  deployment, production policy, and operational approval are separate from
  conversion. Local simulation verifies the generated job path, not production
  readiness.
* **Other workflows:** AutoFL optimization is a separate workflow. Federated
  statistics and model conversion are also created as separate jobs rather
  than one blended workflow.

Try the Examples
================

The :github_nvflare_link:`Agent Skills runnable examples
<examples/hello-world/agent-skills>` include small plain PyTorch, Lightning,
Hugging Face, tabular statistics, and image statistics starting projects with
exact prompts and synthetic data. Start with :ref:`Agent Skills Quickstart
<agent_skills_quickstart>`, then review the generated changes and validation
evidence before applying the workflow to a real project.
