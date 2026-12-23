# Advanced federated learning

Start with [the overview](part-4_introduction.ipynb). The default NVFlare 2.10 exercises run on a CPU with synthetic records. No accounts or dataset downloads are needed.

## Run an exercise with NVFlare 2.10

- [Low-level APIs and peer communication](chapter-9_flare_low_level_apis/README.md) covers the component lifecycle, tasks, replies, peer messages and a synchronous averaging algorithm.
- [Federated XGBoost](chapter-10_federated_XGBoost/README.md) compares horizontal and vertical training, runs bagging and cyclic jobs, and examines how homomorphic encryption protects intermediate results.

Each guide includes setup instructions. Use a separate virtual environment for each chapter. On macOS, PyTorch and XGBoost can load conflicting OpenMP libraries in the same process.

## Earlier lessons

[Algorithms and workflows](chapter-7_algorithms_and_workflows/07.0_introduction/introduction.ipynb) and [federated language models](chapter-8_federated_LLM_training/08.0_introduction/introduction.ipynb) still use the earlier course workflow. See the [matching 2.6 course](https://github.com/NVIDIA/NVFlare/tree/2.6.0/examples/tutorials/self-paced-training) for those exercises and the original recordings.

[Full course outline](../README.md)
