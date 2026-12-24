# Advanced federated learning

[Introduction](part-4_introduction.ipynb) · [Full course outline](../README.md)

Choose a topic and open its introduction. Each chapter folder contains the notebooks and supporting files. Use the setup instructions for your checkout. The [original recordings and course materials](https://github.com/NVIDIA/NVFlare/tree/2.6.0/examples/tutorials/self-paced-training) follow NVFlare 2.6.

| Topic | What you will do | Chapter folder |
| --- | --- | --- |
| [Algorithms and workflows](chapter-7_algorithms_and_workflows/07.0_introduction/introduction.ipynb) | Compare algorithms on CIFAR-10. Complete private set intersection before split learning. | [Algorithms](chapter-7_algorithms_and_workflows/) |
| [Federated language models](chapter-8_federated_LLM_training/08.0_introduction/introduction.ipynb) | Train BERT, fine-tune GPT-Neo and compare model transfers. | [Language models](chapter-8_federated_LLM_training/) |
| [Low-level APIs](chapter-9_flare_low_level_apis/09.0_introduction/introduction.ipynb) | Build a controller and executor, exchange tasks and implement peer communication. | [Components](chapter-9_flare_low_level_apis/) |
| [Federated XGBoost](chapter-10_federated_XGBoost/10.0_introduction/introduction.ipynb) | Compare horizontal and vertical training and examine how encryption protects intermediate results. | [XGBoost](chapter-10_federated_XGBoost/) |

## Before you run

- Check the training lesson's GPU, memory and data requirements first. Keep TensorFlow and PyTorch in separate environments.
- The low-level API and XGBoost exercises for NVFlare 2.10 run on a CPU with synthetic records. Open each chapter folder for setup commands. Use separate environments for PyTorch and XGBoost to avoid conflicting OpenMP libraries on macOS.
