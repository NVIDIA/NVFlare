# Advanced federated learning

[Introduction](part-4_introduction.ipynb) · [Algorithms and workflows](chapter-7_algorithms_and_workflows/07.0_introduction/introduction.ipynb) · [Federated LLM training](chapter-8_federated_LLM_training/08.0_introduction/introduction.ipynb) · [Full course outline](../README.md)

Train an image classifier with [different federated algorithms](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.1_advanced_algos/advanced_fl_algorithms.ipynb) and workflows. Then train a language model across two sites and measure how much data each site sends.

These exercises use the **NVFlare 2.10 Recipe API** and synthetic data. They run on your CPU without model downloads, service accounts or GPUs. Allow several minutes for the longer comparisons.

## Set up your environment

Use Linux or macOS with Python 3.11–3.13 for the full set of exercises, including private set intersection (PSI).

### Create a virtual environment

Open a terminal at the root of the matching NVFlare checkout or extracted source archive.

```bash
python3 -m venv .venv-advanced
source .venv-advanced/bin/activate
python -m pip install --upgrade pip
course=examples/tutorials/self-paced-training/part-4_advanced_federated_learning
```

### Install the example dependencies

Choose **one** of the following commands for your copy of the notebooks.

**Development notebooks** — Install the checkout and [course dependencies](requirements.txt) together. `NVFL_BASE_VERSION` supplies package metadata for a source archive without Git tags.

```bash
NVFL_BASE_VERSION=2.10.0 python -m pip install -e . -r "$course/requirements.txt"
```

**Published 2.10 release** — Use the notebooks from the matching release.

```bash
python -m pip install -r "$course/requirements.txt"
```

To run a single lesson, you can install its own requirements instead of the full set.

## Run the exercises

Run one simulation at a time on a trusted host with local process and loopback access. Each exercise prints a fresh folder for its results. Remove it when you have finished inspecting the files.

### In JupyterLab

Select the environment above as your notebook kernel. To start a new JupyterLab session, run these commands in the same terminal.

```bash
python -m pip install jupyterlab
python -m jupyterlab "$course/part-4_introduction.ipynb"
```

Open each notebook in its own folder and run the cells in order.

### In a terminal

Open the folder containing the lesson’s `job.py` and keep the files together. Each exercise runs independently.

- **Run the simulation** with `python job.py`.
- **Export the job without training** with `python job.py --export --export-dir ./exports`.

## Algorithms and workflows

- **[Algorithms and workflows](chapter-7_algorithms_and_workflows/07.0_introduction/introduction.ipynb)**\
  Compare FedAvg and cyclic training using a model with one weight.

- **[Training workflows](chapter-7_algorithms_and_workflows/07.1_workflows/different_workflow_patterns.ipynb)**\
  See who trains the model and who combines updates in FedAvg, cyclic training and Swarm learning.

- **[Compare federated algorithms](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.1_advanced_algos/advanced_fl_algorithms.ipynb)** · [Code](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.1_advanced_algos/code/README.md)\
  Compare FedAvg, FedProx, FedOpt and SCAFFOLD when sites have different proportions of each class.

- **[Cyclic weight transfer](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.2_cyclic/cyclic_weight_transfer_example.ipynb)** · [Code](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.2_cyclic/code/README.md)\
  Check that site 2 starts with the model site 1 just trained.

- **[Swarm learning](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.3_swarm_learning/swarm_learning.ipynb)** · [Code](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.3_swarm_learning/code/README.md)\
  Find the client that combined the updates in each round and check where it saved the model.

- **[Private set intersection](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.4_split_learning/federated_private_set_intersection.ipynb)** · [Code](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.4_split_learning/code/psi/README.md)\
  Find the record IDs that two sites have in common.

- **[Split learning](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.4_split_learning/split_learning.ipynb)** · [Code](chapter-7_algorithms_and_workflows/07.2_algorithms/07.2.4_split_learning/code/split/README.md)\
  Train a neural network when one site has the inputs and the other has the labels.

- **[Compare training results](chapter-7_algorithms_and_workflows/07.3_recap/recap.ipynb)**\
  Compare final models fairly and check for mismatched records.

## Federated language models

- **[Federated LLM Training](chapter-8_federated_LLM_training/08.0_introduction/introduction.ipynb)**\
  Train a shared language model and estimate how much data each site sends.

- **[Place name recognition with BERT](chapter-8_federated_LLM_training/08.1_fed_bert/federated_nlp_with_bert.ipynb)** · [Code](chapter-8_federated_LLM_training/08.1_fed_bert/code/README.md)\
  Train BERT to recognize place names and check its predictions word by word.

- **[Supervised fine-tuning](chapter-8_federated_LLM_training/08.2_llm_sft/LLM_SFT.ipynb)** · [Code](chapter-8_federated_LLM_training/08.2_llm_sft/code/README.md)\
  Teach Llama to translate color names and check that the loss scores only the answer.

- **[LoRA adapters](chapter-8_federated_LLM_training/08.3_llm_peft/LLM_PEFT.ipynb)** · [Code](chapter-8_federated_LLM_training/08.3_llm_peft/code/README.md)\
  Train a small adapter and compare its size with the full model.

- **[FP16 quantization](chapter-8_federated_LLM_training/08.4_llm_quantization/LLM_quantization.ipynb)** · [Code](chapter-8_federated_LLM_training/08.4_llm_quantization/code/README.md)\
  Send each weight using half as many bytes and measure the rounding error.

- **[Tensor streaming](chapter-8_federated_LLM_training/08.5_llm_streaming/LLM_streaming.ipynb)** · [Code](chapter-8_federated_LLM_training/08.5_llm_streaming/code/README.md)\
  Compare the final models when the server stores updates in memory or on disk.

- **[Compare LLM training methods](chapter-8_federated_LLM_training/08.6_recap/recap.ipynb)**\
  Choose a method based on upload size, server memory and model accuracy.

## Earlier course materials

- The [workflow videos](chapter-7_algorithms_and_workflows/video.md) and [language model videos](chapter-8_federated_LLM_training/video.md) accompany an earlier edition. Follow the current notebooks for APIs, data and commands.
- The [low-level API](chapter-9_flare_low_level_apis/09.0_introduction/introduction.ipynb) and [XGBoost](chapter-10_federated_XGBoost/10.0_introduction/introduction.ipynb) lessons still use earlier APIs. Consult the [archived course](https://github.com/NVIDIA/NVFlare/tree/2.6.0/examples/tutorials/self-paced-training) for the original release.
