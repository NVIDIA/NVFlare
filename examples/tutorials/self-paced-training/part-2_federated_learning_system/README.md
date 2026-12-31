# Federated learning system

Learn how to run, inspect and deploy a two-site federation with the **NVFlare 2.10 Recipe API**. Start with the [introduction](part-2_introduction.ipynb), or go straight to [the first local run](chapter-3_federated_computing_platform/03.2_deployment_simulation/simulate_real_world_deployment.ipynb).

The local exercises use synthetic images, a CPU and two clients. You can complete them without an external dataset, GPU or cloud account. The optional monitoring stack needs Docker Compose. The three deployment walkthroughs link to maintained examples and explain what to inspect before using real infrastructure.

## Install the example dependencies

Use Linux or macOS with Python 3.11 or later and a compatible PyTorch build. The course was tested with Python 3.13. Open a terminal at the root of the NVFlare checkout or extracted source archive containing these lessons.

```bash
python3 -m venv .venv-systems
source .venv-systems/bin/activate
python -m pip install --upgrade pip
course=examples/tutorials/self-paced-training/part-2_federated_learning_system
```

For **development notebooks**, install the local source with the PyTorch and monitoring extras. `NVFL_BASE_VERSION` supplies fallback metadata for source archives. Git checkouts use their own version metadata.

```bash
NVFL_BASE_VERSION=2.10.0 python -m pip install -e ".[PT,MONITORING]"
```

An editable install can print a setuptools `BuildBackendWarning`. If pip finishes successfully and [the kernel check in the introduction](part-2_introduction.ipynb) finds the expected versions, you can continue.

For a **published 2.10 release**, use the matching release notebooks and run `python -m pip install -r "$course/requirements.txt"` in place of the development install. The requirements include NVFlare. Keep the matching source and package together when switching versions.

Each training section includes its own `code/job.py`, `client.py`, `model.py`, `prepare_data.py` and `requirements.txt`. Keep the files together. From a training section’s `code/` directory, run `python job.py` for simulation or `python job.py --export --export-dir ./exports` to build the job package. Both commands work without Jupyter.

## Optional notebook setup

If you use Jupyter or VS Code, open [the introduction](part-2_introduction.ipynb) and select the Python environment above as your kernel. Install `ipykernel` in that environment if your editor requests it.

To start a new JupyterLab session, run these commands from the checkout root with the environment active.

```bash
python -m pip install jupyterlab
python -m jupyterlab "$course/part-2_introduction.ipynb"
```

Open a lesson in its own directory and run the cells in order. Allow a few minutes for service startup, training and shutdown. Run one federation at a time on a trusted host with ports 8002 and 8003 free. The notebooks print a private working directory for each run. Remove it after shutdown when you have finished inspecting results.

## Federated computing platform

[Chapter guide](chapter-3_federated_computing_platform/README.md)

| Start here | What you will learn |
|---|---|
| [Follow a round](chapter-3_federated_computing_platform/03.0_introduction/introduction.ipynb) | Trace a task between a controller and a client. |
| [System architecture](chapter-3_federated_computing_platform/03.1_federated_computing_architecture/system_architecture.ipynb) | Distinguish the services that stay online from the processes that train a model. |
| [Simulation and local services](chapter-3_federated_computing_platform/03.2_deployment_simulation/simulate_real_world_deployment.ipynb) | Compare the same recipe in `SimEnv` and `PocEnv`. |
| [Submit and download](chapter-3_federated_computing_platform/03.3_interact_with_federated_computing_system/ways_to_interact_with_fl_system.ipynb) | Export a recipe and manage the job through the FLARE API and CLI. |
| [Monitoring](chapter-3_federated_computing_platform/03.4_system_monitoring/system_monitoring.ipynb) | [Read a job’s resource report](chapter-3_federated_computing_platform/03.4_system_monitoring/job_example.ipynb) and explore optional live metrics. |
| [Recap](chapter-3_federated_computing_platform/03.5_recap/recap.ipynb) | Diagnose a site that registers but never returns an update. |

## Set up a federated system

[Chapter guide](chapter-4_setup_federated_system/README.md)

| Start here | What you will learn |
|---|---|
| [Plan a federation](chapter-4_setup_federated_system/04.0_introduction/introduction.ipynb) | Identify participants, credentials and [who owns each key](chapter-4_setup_federated_system/04.0_introduction/provision.ipynb). |
| [Provision startup kits](chapter-4_setup_federated_system/04.1_provision_via_cli/provision_via_cli.ipynb) | Try centralized provisioning and enroll a site with its own private key. |
| [Preflight and submit](chapter-4_setup_federated_system/04.3_preflight_check/preflight_check.ipynb) | Test each kit and submit a recipe with `ProdEnv` to local services. |
| [Docker](chapter-4_setup_federated_system/04.4_provision_and_run_with_docker/deploy_with_docker.ipynb) | Identify parent and job containers. |
| [Kubernetes](chapter-4_setup_federated_system/04.5_deployment_in_kubernetes/deployment_in_kubernetes.ipynb) | Trace one recipe across two clusters. |
| [HPC with Slurm](chapter-4_setup_federated_system/04.6_deployment_on_slurm/deployment_on_slurm.ipynb) | Follow one client across multiple compute nodes. |
| [Recap](chapter-4_setup_federated_system/04.7_recap/recap.ipynb) | Plan a mixed deployment and verify completion. |

The original [platform videos](chapter-3_federated_computing_platform/video.md) and [deployment videos](chapter-4_setup_federated_system/video.md) cover an earlier release. Use the notebooks for current commands.

[All course topics](../README.md)
