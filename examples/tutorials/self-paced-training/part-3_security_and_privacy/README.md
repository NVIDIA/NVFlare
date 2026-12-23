# Security and privacy with NVIDIA FLARE

Start with the [introduction](part-3_introduction.ipynb) or open any lab below. The notebooks use NVFlare 2.10. Each job uses the Recipe API and keeps its supporting code beside its notebook. The security exercises let you inspect a decision locally before making changes to a deployment.

## Set up a notebook kernel

Use Linux or macOS and Python 3.11–3.13 for the full set of exercises. The HE extra provides TenSEAL through Python 3.13. The examples run on CPU with synthetic data. Use a disposable development environment with local process and loopback access.

From the root of the checkout or extracted source tree containing this course, create a virtual environment.

```bash
python3 -m venv .venv-privacy
source .venv-privacy/bin/activate
python -m pip install --upgrade pip
NVFL_BASE_VERSION=2.10.0 python -m pip install -e '.[PT,HE]'
python -m pip install jupyterlab ipykernel matplotlib -r examples/tutorials/self-paced-training/part-3_security_and_privacy/chapter-5_Privacy_In_Federated_Learning/05.2_differential_privacy/code/requirements.txt
python -m ipykernel install --user --name flare-privacy --display-name 'FLARE Security and Privacy'
python -m jupyterlab
```

`NVFL_BASE_VERSION` supplies package metadata for a development source archive. It does not select a source revision. With matching published 2.10 notebooks you can use `python -m pip install 'nvflare[PT,HE]>=2.10.0,<2.11'` in place of the editable install. For just the security exercises, base NVFlare, JupyterLab and ipykernel suffice.

Select **FLARE Security and Privacy**. Open a notebook in its own folder and run the cells in order. Job cells use the kernel's Python interpreter and print the command output on completion. A failure stops the cell. Each notebook creates its own temporary output directory when needed. Keep that directory while exploring results. Delete only the directories you created when you finish.

## Privacy in federated learning

Begin with [Privacy in federated learning](chapter-5_Privacy_In_Federated_Learning/05.0_introduction/introduction.ipynb) and finish with [Privacy recap](chapter-5_Privacy_In_Federated_Learning/05.4_recap/recap.ipynb).

| Lab | What to observe | Local requirements |
| --- | --- | --- |
| [Filtering client updates](chapter-5_Privacy_In_Federated_Learning/05.1_privacy_filter/privacy_filtering.ipynb) | Remove a diagnostic key before transmission and inspect the aggregate. | NumPy and two simulator clients |
| [Differential privacy](chapter-5_Privacy_In_Federated_Learning/05.2_differential_privacy/privacy_with_differential_privacy.ipynb) | Compare ordinary SGD, an SVT filter and DP-SGD. | PyTorch and Opacus |
| [Encrypted model aggregation](chapter-5_Privacy_In_Federated_Learning/05.3_homomorphic_encryption/05.3.1_privacy_with_homormorphic_encryption.ipynb) | Inspect HE filters and run two training rounds. | PyTorch, TenSEAL and free local ports 18126 and 18127 |
| [Federated survival analysis](chapter-5_Privacy_In_Federated_Learning/05.3_homomorphic_encryption/05.3.2_kaplan_meier_survival_analysis_with_he.ipynb) | Compare the reference curve with plaintext and encrypted count aggregation. | TenSEAL and Matplotlib |

The encrypted FedAvg exercise starts a local `PocEnv` with its own project. If a command-line POC is active in the configured workspace, wait for it to finish or use an isolated host. Changing ports alone will not allow the two deployments to run together. Let the job finish so the recipe can stop its services. The survival exercise uses `SimEnv` with temporary contexts on one machine. Use both exercises only with demonstration data.

## Security in federated systems

Begin with [Security in federated systems](chapter-6_Security_in_federated_compute_system/06.0_introduction/introduction.ipynb). The following checks use disposable credentials or constructed event contexts. They require no online account or running Keycloak service.

| Lab | What to observe |
| --- | --- |
| [Identity and authorization](chapter-6_Security_in_federated_compute_system/06.1_identity_security/identity_security.ipynb) | Provision startup kits and identify the job CA. |
| [Site policies](chapter-6_Security_in_federated_compute_system/06.2_site_security_privacy_policy/site_policy.ipynb) | Check a role and compare five exported scopes with a site's privacy policy. |
| [Custom site security](chapter-6_Security_in_federated_compute_system/06.3_customized_site_security/customized_site_security.ipynb) | Try [Server registration](chapter-6_Security_in_federated_compute_system/06.3_customized_site_security/custom_server_side_authentication/server_side_security_plugin.ipynb), [Job authorization](chapter-6_Security_in_federated_compute_system/06.3_customized_site_security/custom_client_side_job_level_authorization/client_side_security_check.ipynb) and [Keycloak integration](chapter-6_Security_in_federated_compute_system/06.3_customized_site_security/custom_client_side_auth_system_integration/keycloak_integration.ipynb). |
| [Communication security](chapter-6_Security_in_federated_compute_system/06.4_communication_security/communication_security.ipynb) | Trace TLS termination, peer verification and message authentication. |
| [Message serialization](chapter-6_Security_in_federated_compute_system/06.5_message_serialization/fobs.ipynb) | Round-trip a custom value with FOBS. |
| [Federated Confidential Computing](chapter-6_Security_in_federated_compute_system/06.6_trust_based_security/confidential_federated_ai.ipynb) | Distinguish attestation, workload approval and key release. This design exercise requires no TEE hardware. |
| [Security recap](chapter-6_Security_in_federated_compute_system/06.7_recap/recap.ipynb) | Diagnose a job that one site declined. |

For a terminal run, enter the folder containing the lesson's `job.py`. Run `python job.py` to execute or `python job.py --export --export-dir ./exported` to inspect the job without starting services. The site-policy and job-authorization scripts simulate ordinary training. The notebooks separately demonstrate policy checks. Each links to the corresponding deployment example.

## Course resources

The [privacy videos](chapter-5_Privacy_In_Federated_Learning/video.md) and [security videos](chapter-6_Security_in_federated_compute_system/video.md) follow the [archived course](https://github.com/NVIDIA/NVFlare/tree/2.6.0/examples/tutorials/self-paced-training). Use the current notebooks for code and setup.

[Full course outline](../README.md) · [Security documentation](https://nvflare.readthedocs.io/en/main/system_architecture/security_overview.html) · [Recipe API](https://nvflare.readthedocs.io/en/main/user_guide/data_scientist_guide/recipe_api.html)
