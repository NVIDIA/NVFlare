# Advanced federated learning

Start with [the introduction](part-4_introduction.ipynb), or go straight to [the optimizer comparison](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.1_advanced_algos/advanced_fl_algorithms.ipynb). Follow one image classifier through different training workflows. Then measure which parts of a language model need to travel between sites.

These two groups of lessons use the **NVFlare 2.10 Recipe API**. They run on CPU with synthetic data. Once the dependencies are installed they need no model downloads, service accounts or GPUs. Allow several minutes for the longer comparisons. The low-level API and XGBoost lessons at the end use their own earlier environments.

## Install the example dependencies

Use Linux or macOS with Python 3.11–3.13. The PSI dependency limits the full set of exercises to these Python versions. From the root of the matching NVFlare checkout or extracted source archive, create a virtual environment.

```bash
python3 -m venv .venv-advanced
source .venv-advanced/bin/activate
python -m pip install --upgrade pip
course=examples/tutorials/self-paced-training/part-4_advanced_federated_learning
```

For **development notebooks**, install the checkout together with the [course dependencies](requirements.txt). `NVFL_BASE_VERSION` supplies package metadata for a source archive without Git tags.

```bash
NVFL_BASE_VERSION=2.10.0 python -m pip install -e . -r "$course/requirements.txt"
```

For the **published 2.10 release**, use the matching notebooks and run `python -m pip install -r "$course/requirements.txt"` in place of the development install. To run a single lesson, install its own requirements instead of the whole set.

## Optional notebook setup

Select the environment above as your notebook kernel. For a new JupyterLab session, run the following commands in the same terminal.

```bash
python -m pip install jupyterlab
python -m jupyterlab "$course/part-4_introduction.ipynb"
```

Open each notebook in its own folder and run the cells in order. Run one simulation at a time on a trusted host with local process and loopback access. Each exercise prints a fresh folder for its results. Remove it when you have finished inspecting the files.

For terminal use, enter the folder containing the lesson’s `job.py`. Run `python job.py` to simulate or `python job.py --export --export-dir ./exports` to package a job without training. Keep all files in that folder together. Each exercise runs independently.

## Algorithms and workflows

| Lesson | What you will investigate |
| --- | --- |
| [Algorithms and workflows](chapter-7_algorithms_and_workflows/07.0_introduction/introduction.ipynb) | See how training in parallel or taking turns changes the final model. |
| [Trace the messages](chapter-7_algorithms_and_workflows/07.1_workflows/different_workflow_patterns.ipynb) | Trace a broadcast, a relay and a client-controlled round. |
| [Compare optimizers](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.1_advanced_algos/advanced_fl_algorithms.ipynb) · [Code](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.1_advanced_algos/code/README.md) | Compare FedAvg, FedProx, FedOpt and SCAFFOLD under label skew. |
| [Cyclic transfer](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.2_cyclic/cyclic_weight_transfer_example.ipynb) · [Code](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.2_cyclic/code/README.md) | Trace one bias from the first site to the next. |
| [Swarm learning](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.3_swarm_learning/swarm_learning.ipynb) · [Code](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.3_swarm_learning/code/README.md) | Find the client that aggregated each round and inspect cross-site evaluation. |
| [Private set intersection](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.4_split_learning/federated_private_set_intersection.ipynb) · [Code](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.4_split_learning/code/psi/README.md) | Match synthetic records held at two sites. |
| [Split learning](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.4_split_learning/split_learning.ipynb) · [Code](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.4_split_learning/code/split/README.md) | Train two halves of a network across a site boundary. |
| [Workflow recap](chapter-7_algorithms_and_workflows/07.3_recap/recap.ipynb) | Diagnose a misleading comparison and a misaligned training batch. |

## Federated language models

| Lesson | What you will investigate |
| --- | --- |
| [Language models](chapter-8_federated_LLM_training/08.0_introduction/introduction.ipynb) | Estimate the payload and decide what each site needs to keep. |
| [BERT token tagging](chapter-8_federated_LLM_training/08.1_fed_bert/federated_nlp_with_bert.ipynb) · [Code](chapter-8_federated_LLM_training/08.1_fed_bert/code/README.md) | Align word labels with model inputs and inspect a held-out prediction. |
| [Supervised fine-tuning](chapter-8_federated_LLM_training/08.2_llm_sft/LLM_SFT.ipynb) · [Code](chapter-8_federated_LLM_training/08.2_llm_sft/code/README.md) | Mask a prompt and inspect loss before and after aggregation. |
| [LoRA adapters](chapter-8_federated_LLM_training/08.3_llm_peft/LLM_PEFT.ipynb) · [Code](chapter-8_federated_LLM_training/08.3_llm_peft/code/README.md) | Compare trainable weights and transmitted adapter tensors. |
| [Message quantization](chapter-8_federated_LLM_training/08.4_llm_quantization/LLM_quantization.ipynb) · [Code](chapter-8_federated_LLM_training/08.4_llm_quantization/code/README.md) | Measure the size and rounding error of an FP16 message. |
| [Tensor streaming](chapter-8_federated_LLM_training/08.5_llm_streaming/LLM_streaming.ipynb) · [Code](chapter-8_federated_LLM_training/08.5_llm_streaming/code/README.md) | Compare streamed tensors received in memory and on disk. |
| [Language model recap](chapter-8_federated_LLM_training/08.6_recap/recap.ipynb) | Choose a communication strategy under a memory budget. |

The [workflow videos](chapter-7_algorithms_and_workflows/video.md) and [language model videos](chapter-8_federated_LLM_training/video.md) accompany an earlier edition. Follow the current notebooks for APIs, data and commands.

## Earlier lessons

The [low-level API](chapter-9_flare_low_level_apis/09.0_introduction/introduction.ipynb) and [XGBoost](chapter-10_federated_XGBoost/10.0_introduction/introduction.ipynb) lessons still use earlier APIs. Consult the [archived course](https://github.com/NVIDIA/NVFlare/tree/2.6.0/examples/tutorials/self-paced-training) for the original release.

[Full course outline](../README.md)
