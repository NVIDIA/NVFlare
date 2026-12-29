# Security and privacy with NVIDIA FLARE

Two hospitals want to train a model together. What leaves each hospital, who can start a process there, and what can the service operator see? Start with the [introduction](part-3_introduction.ipynb) or go straight to [the first filter experiment](chapter-5_Privacy_In_Federated_Learning/05.1_privacy_filter/privacy_filtering.ipynb).

The local exercises use the NVFlare 2.10 Recipe API, synthetic data and a CPU. You can read the walkthroughs without installing anything. The security labs use disposable credentials and local policy checks. They require no online account, running Keycloak service or confidential computing hardware.

## Install the example dependencies

Use Linux or macOS and Python 3.11–3.13 for the full set of exercises. The HE extra provides TenSEAL through Python 3.13. Use a trusted development host with permission to start local processes and use loopback connections. Start in the NVFlare checkout or extracted source tree containing these lessons.

```bash
python3 -m venv .venv-privacy
source .venv-privacy/bin/activate
python -m pip install --upgrade pip
course=examples/tutorials/self-paced-training/part-3_security_and_privacy
```

For **development notebooks**, install the local source with the PyTorch and HE extras, plus Opacus and Matplotlib. `NVFL_BASE_VERSION` supplies fallback metadata for source archives. Git checkouts use their own version metadata.

```bash
NVFL_BASE_VERSION=2.10.0 python -m pip install -e ".[PT,HE]" "opacus>=1.5,<2" matplotlib
```

For a **published 2.10 release**, use its matching notebooks and run `python -m pip install -r "$course/requirements.txt"` in place of the development install. The requirements include NVFlare.

For **one example**, keep the contents of its code directory together. Each project includes its own `requirements.txt`. From the folder containing `job.py`, use `python job.py` to run the default job or `python job.py --export --export-dir ./exported` to inspect the package without starting services. See the project's README for variants and prerequisites.

## Optional notebook setup

If you already use Jupyter or VS Code, open the [introduction](part-3_introduction.ipynb) and select the Python environment above as the kernel. Install `ipykernel` in that environment if your editor requests it.

To start a new JupyterLab session, run these commands from the checkout root with the environment active.

```bash
python -m pip install jupyterlab
python -m jupyterlab "$course/part-3_introduction.ipynb"
```

Open a lesson in its own directory and run cells in order. The notebooks launch jobs with the kernel's Python and stop on a failed command. Allow a few minutes for local training and shutdown. Keep each printed lab folder while inspecting the results. Remove it when you finish.

## Privacy in federated learning

Begin with [Privacy in federated learning](chapter-5_Privacy_In_Federated_Learning/05.0_introduction/introduction.ipynb) or choose a lesson from the [chapter guide](chapter-5_Privacy_In_Federated_Learning/README.md). Finish with the [privacy recap](chapter-5_Privacy_In_Federated_Learning/05.4_recap/recap.ipynb).

| Lab | What to observe | Local requirements |
| --- | --- | --- |
| [Filtering client updates](chapter-5_Privacy_In_Federated_Learning/05.1_privacy_filter/privacy_filtering.ipynb) | Keep a test value at the client and check the model saved by the server. | NumPy and two simulator clients |
| [Differential privacy](chapter-5_Privacy_In_Federated_Learning/05.2_differential_privacy/privacy_with_differential_privacy.ipynb) | Compare ordinary SGD, an SVT filter and DP-SGD. | PyTorch and Opacus |
| [Encrypted model aggregation](chapter-5_Privacy_In_Federated_Learning/05.3_homomorphic_encryption/05.3.1_privacy_with_homormorphic_encryption.ipynb) | Inspect HE filters and run two training rounds. | PyTorch, TenSEAL and free local ports 18126 and 18127 |
| [Federated survival analysis](chapter-5_Privacy_In_Federated_Learning/05.3_homomorphic_encryption/05.3.2_kaplan_meier_survival_analysis_with_he.ipynb) | Compare the reference curve with plaintext and encrypted count aggregation. | TenSEAL and Matplotlib |

The encrypted FedAvg exercise starts a local `PocEnv` with its own project. The notebook uses a separate temporary home so the POC leaves your personal examples and startup kits alone. When running from the terminal, wait for any active CLI POC in the configured workspace to finish. Let the job finish so the recipe can stop its services. The survival exercise uses `SimEnv` with temporary contexts on one machine. Use both exercises only with demonstration data.

## Security in federated systems

Begin with [Security in federated systems](chapter-6_Security_in_federated_compute_system/06.0_introduction/introduction.ipynb) or choose a lesson from the [chapter guide](chapter-6_Security_in_federated_compute_system/README.md). The policy and job authorization labs use exported jobs and constructed event contexts. Their simulator runs demonstrate training. Follow the linked deployment examples to verify an installed site policy.

| Lab | What to observe |
| --- | --- |
| [Identity and authorization](chapter-6_Security_in_federated_compute_system/06.1_identity_security/identity_security.ipynb) | Provision startup kits and identify the job CA. |
| [Site policies](chapter-6_Security_in_federated_compute_system/06.2_site_security_privacy_policy/site_policy.ipynb) | Check a role and compare five exported scopes with a site's privacy policy. |
| [Custom site security](chapter-6_Security_in_federated_compute_system/06.3_customized_site_security/customized_site_security.ipynb) | Try [Server registration](chapter-6_Security_in_federated_compute_system/06.3_customized_site_security/custom_server_side_authentication/server_side_security_plugin.ipynb), [Job authorization](chapter-6_Security_in_federated_compute_system/06.3_customized_site_security/custom_client_side_job_level_authorization/client_side_security_check.ipynb) and [Keycloak integration](chapter-6_Security_in_federated_compute_system/06.3_customized_site_security/custom_client_side_auth_system_integration/keycloak_integration.ipynb). |
| [Communication security](chapter-6_Security_in_federated_compute_system/06.4_communication_security/communication_security.ipynb) | Trace TLS termination, peer verification and message authentication. |
| [Message serialization](chapter-6_Security_in_federated_compute_system/06.5_message_serialization/fobs.ipynb) | Round-trip a custom value with FOBS. |
| [Federated Confidential Computing](chapter-6_Security_in_federated_compute_system/06.6_trust_based_security/confidential_federated_ai.ipynb) | Distinguish attestation, workload approval and key release. This design exercise requires no TEE hardware. |
| [Security recap](chapter-6_Security_in_federated_compute_system/06.7_recap/recap.ipynb) | Explain why one site declined the job and how the other could still train. |

## Course resources

The [privacy videos](chapter-5_Privacy_In_Federated_Learning/video.md) and [security videos](chapter-6_Security_in_federated_compute_system/video.md) follow the [archived course](https://github.com/NVIDIA/NVFlare/tree/2.6.0/examples/tutorials/self-paced-training). Use the current notebooks for code and setup.

[Full course outline](../README.md) · [Security documentation](https://nvflare.readthedocs.io/en/main/system_architecture/security_overview.html) · [Recipe API](https://nvflare.readthedocs.io/en/main/user_guide/data_scientist_guide/recipe_api.html)
