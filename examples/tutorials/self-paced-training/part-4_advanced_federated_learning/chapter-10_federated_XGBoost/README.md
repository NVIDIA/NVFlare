# Federated XGBoost

Train two tree ensembles on three banks, compare them on unseen payments and inspect the statistics that travel with a tree. All exercises use a CPU and synthetic data. Each lesson can be run independently.

- [Federated XGBoost](10.0_introduction/introduction.ipynb)
- [Compare bagging and cyclic training](10.1_fed_xgboost/fed_xgboost.ipynb) · [Run from the terminal](10.1_fed_xgboost/code/README.md)
- [Inspect the contents of a shared tree](10.2_secure_fed_xgboost/secure_fed_xgboost.ipynb)
- [Federated XGBoost results and privacy](10.3_recap/recap.ipynb)

## Set up a Python environment

Start at the NVFlare repository root with Python 3.11 or newer. The commands below use a POSIX shell. Use standard CPU XGBoost. On macOS install the OpenMP runtime with `brew install libomp` if needed. Keep this environment separate from PyTorch to avoid loading two OpenMP runtimes.

```bash
chapter=examples/tutorials/self-paced-training/part-4_advanced_federated_learning/chapter-10_federated_XGBoost
python -m venv .venv-xgboost
source .venv-xgboost/bin/activate
```

For a development checkout, install the matching source and the chapter dependencies together.

```bash
NVFL_BASE_VERSION=2.10.0 python -m pip install -e . -r "$chapter/requirements.txt"
```

For a 2.10 release checkout, install from the requirements file.

```bash
python -m pip install -r "$chapter/requirements.txt"
```

## Open the notebooks

If you already use Jupyter, select the Python interpreter from `.venv-xgboost` for these notebooks. To start JupyterLab in this environment, run the following optional commands from the repository root.

```bash
python -m pip install jupyterlab
python -m jupyterlab examples/tutorials/self-paced-training
```

Open [the introduction](10.0_introduction/introduction.ipynb) and follow the links. Run the cells in order. The notebook launches each job with the kernel's Python and prints the path to its temporary results. Remove the printed workspace when you are finished with it.

## Related material

NVFlare 2.10 [deprecates the custom federated histogram and encryption integrations](https://github.com/NVIDIA/NVFlare/blob/main/docs/user_guide/data_scientist_guide/federated_xgboost/federated_xgboost.rst). The current jobs use supported horizontal tree training. The privacy lesson inspects a local model and explains what the older encryption plugins protected.

The [recordings](video.md) accompany the [earlier course](https://github.com/NVIDIA/NVFlare/tree/2.6.0/examples/tutorials/self-paced-training). Use the notebooks here for current commands.

[Advanced topics](../README.md)
