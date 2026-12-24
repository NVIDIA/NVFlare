# Low-level APIs and peer communication

Build a custom controller and executor, trace the lifecycle events and exchange tasks, data and replies. Use those components to count payments across three sites and implement peer-to-peer averaging. All exercises use a CPU and synthetic data. Each lesson can be run independently.

- [NVFlare low-level APIs](09.0_introduction/introduction.ipynb)
- [Building custom components](09.1_building_custom_components/building_custom_components.ipynb) · [Run from the terminal](09.1_building_custom_components/code/README.md)
- [Sending and receiving tasks and data](09.2_tasks_and_data_share/tasks_and_data_share.ipynb) · [Run from the terminal](09.2_tasks_and_data_share/code/README.md)
- [Implementing peer-to-peer (P2P) communication](09.3_p2p_communication/p2p_communication.ipynb) · [Run from the terminal](09.3_p2p_communication/code/README.md)
- [Implementing peer-to-peer algorithms](09.4_implementing_p2p_algorithms/implementing_p2p_algorithms.ipynb) · [Run from the terminal](09.4_implementing_p2p_algorithms/code/README.md)
- [Server tasks and peer messages](09.5_recap/recap.ipynb)

## Set up a Python environment

Start at the NVFlare repository root with Python 3.11 or newer. The commands below use a POSIX shell. The first three jobs need only NVFlare. The consensus lesson also uses NetworkX, NumPy, SciPy and PyTorch to explore the network and Matplotlib for the plot.

```bash
chapter=examples/tutorials/self-paced-training/part-4_advanced_federated_learning/chapter-9_flare_low_level_apis
python -m venv .venv-components
source .venv-components/bin/activate
```

For a development checkout, install the matching source and the chapter dependencies together.

```bash
NVFL_BASE_VERSION=2.10.0 python -m pip install -e . torch matplotlib networkx numpy scipy
```

For a 2.10 release checkout, install from the requirements file.

```bash
python -m pip install -r "$chapter/requirements.txt"
```

## Open the notebooks

If you already use Jupyter, select the Python interpreter from `.venv-components` for these notebooks. To start JupyterLab in this environment, run the following optional commands from the repository root.

```bash
python -m pip install jupyterlab
python -m jupyterlab examples/tutorials/self-paced-training
```

Open [the introduction](09.0_introduction/introduction.ipynb) and follow the links. Run the cells in order. The notebook launches each job with the kernel's Python and prints the path to its temporary results. Remove the printed workspace when you are finished with it.

## Related material

The [recordings](video.md) accompany the [earlier course](https://github.com/NVIDIA/NVFlare/tree/2.6.0/examples/tutorials/self-paced-training). Use the notebooks here for current commands.

[Advanced topics](../README.md)
