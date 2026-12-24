# Federated XGBoost

Compare horizontal and vertical training, train two tree ensembles on three banks and examine what homomorphic encryption protects. Each notebook runs independently on a CPU with synthetic data. The optional credit card fraud experiment takes a local CSV file.

- [Federated XGBoost](10.0_introduction/introduction.ipynb)
- [Federated XGBoost without encryption](10.1_fed_xgboost/fed_xgboost.ipynb) · [Run from the terminal](10.1_fed_xgboost/code/README.md)
- [Secure Federated XGBoost with Homomorphic Encryption](10.2_secure_fed_xgboost/secure_fed_xgboost.ipynb)
- [Federated XGBoost results and privacy](10.3_recap/recap.ipynb)

## Set up a Python environment

Start at the NVFlare repository root with Python 3.11 or newer. The commands below use a POSIX shell. Use standard CPU XGBoost. The chapter requirements include TensorBoard because the histogram recipes import its metrics components during export. On macOS install the OpenMP runtime with `brew install libomp` if needed. Keep this environment separate from PyTorch to avoid loading two OpenMP runtimes.

```bash
chapter=examples/tutorials/self-paced-training/part-4_advanced_federated_learning/chapter-10_federated_XGBoost
python -m venv .venv-xgboost
source .venv-xgboost/bin/activate
```

For a development checkout, install the matching source and the chapter dependencies together.

```bash
NVFL_BASE_VERSION=2.10.0 python -m pip install -e . "numpy>=1.23" "xgboost>=3.1,<3.4" tensorboard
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

NVFlare 2.10 [deprecates the custom federated histogram and encryption integrations](https://github.com/NVIDIA/NVFlare/blob/main/docs/user_guide/data_scientist_guide/federated_xgboost/federated_xgboost.rst). The default exercises train supported horizontal tree models, export four histogram configurations and examine the original study results. Running the [custom histogram training jobs](https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/xgboost/fedxgb_secure) requires a separate compatible XGBoost build and, for encryption, plugins.

The [recordings](video.md) accompany the [earlier course](https://github.com/NVIDIA/NVFlare/tree/2.6.0/examples/tutorials/self-paced-training). Use the notebooks here for current commands.

[Advanced topics](../README.md)
