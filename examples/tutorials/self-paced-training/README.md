# Federated Learning with NVIDIA FLARE

Welcome to the five-part course on Federated Learning with NVIDIA FLARE!  
This course covers everything from the fundamentals to advanced applications, system deployment, privacy, security, and real-world industry use cases.

> [Running Federated Learning Applications](part-1_federated_learning_introduction/chapter-1_running_federated_learning_applications/README.md) and [Federated Learning System](part-2_federated_learning_system/README.md) use the NVFlare 2.10 Recipe API. The remaining lessons are being updated incrementally. Check each section’s setup instructions.

> Follow the **NVFlare 2.10 notebooks** for setup, commands and code. Use the [archived videos (NVFlare 2.6)](#archived-videos) to review concepts.

---

## What You'll Learn

- **Fundamentals:**  
  Understand federated learning and decentralized training concepts.
- **System Architecture:**  
  Learn about NVIDIA FLARE system architecture, deployment, and user interactions.
- **Privacy & Security:**  
  Explore privacy and security challenges, solutions, and enterprise-grade protections.
- **Advanced Topics:**  
  Dive into algorithms (FedOpt, FedProx, etc.), workflows (cyclic, split, swarm), LLM training, and XGBoost.
- **Industry Applications:**  
  Discover real-world use in healthcare, life sciences, and finance.
- **Practical Skills:**  
  Transition from standard ML code to federated workflows; customize client/server logic, job structure, and configuration.
- **Course materials** include more than 100 notebooks.

> **Tip:**  
> Follow each chapter's setup and prerequisites. Each revised hands-on application lesson has its own runnable code and variation beside the notebook. Follow the learning sequence, or open a section independently after completing its prerequisites.

---

## Course Outline

### [Introduction to Federated Learning](./part-1_federated_learning_introduction/part-1_introduction.ipynb)

This section provides a hands-on introduction to federated learning using NVIDIA FLARE. You will learn how to run and develop federated learning applications, with practical examples and clear guidance for both beginners and experienced practitioners.

#### What You'll Learn

- The basics of federated learning and its advantages
- How to use NVIDIA FLARE to train and deploy federated learning models
- Transitioning from standard ML code to federated learning workflows
- Customizing client and server logic in NVIDIA FLARE
- Understanding job structure, configuration, and statistics

#### Running Federated Learning Applications [[Open notebooks](./part-1_federated_learning_introduction/chapter-1_running_federated_learning_applications/01.0_introduction/introduction.ipynb)]
- Run a CPU-only PyTorch application with `FedAvgRecipe` and `SimEnv`
- Convert local PyTorch training with the Client API
- Implement custom server aggregation and configure per-site training through recipes
- Track metrics, evaluate the saved global model, and inspect recipe exports

#### Developing Federated Learning Applications [[Open notebooks](./part-1_federated_learning_introduction/chapter-2_develop_federated_learning_applications/02.0_introduction/introduction.ipynb)]
- Perform federated statistics for both image and tabular data
- Convert PyTorch Lightning and traditional ML code to federated learning workflows with NVIDIA FLARE
- Use the NVIDIA FLARE Client API for advanced customization
- Run and export Recipe API examples with progress logging
- [Explore Agent Skills examples](./part-1_federated_learning_introduction/chapter-2_develop_federated_learning_applications/02.5_agent_skills/README.md) to convert PyTorch, Lightning and Hugging Face training code and generate federated statistics jobs (optional)
- Build custom workflows with the [Collab API](./part-1_federated_learning_introduction/chapter-2_develop_federated_learning_applications/02.6_collab_api/collab_api.ipynb)

### [Federated Learning System](./part-2_federated_learning_system/part-2_introduction.ipynb)

[Set up the course kernel and choose a lesson](./part-2_federated_learning_system/README.md). The hands-on exercises use local CPU training with two sites.

#### [Federated Computing Platform](./part-2_federated_learning_system/chapter-3_federated_computing_platform/03.0_introduction/introduction.ipynb)

- Trace a training task and compare `SimEnv` with `PocEnv`.
- Submit an exported recipe through the FLARE API and retrieve its model and final evaluations.
- Inspect resource reports and explore optional live monitoring with StatsD, Prometheus and Grafana.

#### [Set Up a Federated System](./part-2_federated_learning_system/chapter-4_setup_federated_system/04.0_introduction/introduction.ipynb)

- Try centralized and distributed provisioning, check the kits and submit a recipe with `ProdEnv` on a local system.
- Follow the maintained deployment examples for Docker, Kubernetes and HPC clusters with Slurm.

### [Security and Privacy](./part-3_security_and_privacy/part-3_introduction.ipynb)

Use the [NVFlare 2.10 setup and lab guide](part-3_security_and_privacy/README.md) for these lessons.

#### Privacy in Federated Learning [[Open notebooks](part-3_security_and_privacy/chapter-5_Privacy_In_Federated_Learning/05.0_introduction/introduction.ipynb)]
- Follow an update through client filters and compare SVT accounting with DP-SGD.
- Run encrypted FedAvg and compare plaintext and encrypted survival estimates.

#### Security in Federated Systems [[Open notebooks](part-3_security_and_privacy/chapter-6_Security_in_federated_compute_system/06.0_introduction/introduction.ipynb)]
- Inspect site and job identities, evaluate authorization and trace privacy scopes.
- Explore communication security, FOBS and Federated Confidential Computing.

### [Advanced Topics in Federated Learning](./part-4_advanced_federated_learning/part-4_introduction.ipynb)

Explore training algorithms and language models, then build custom workflows and train federated XGBoost models. The [setup and lesson guide](./part-4_advanced_federated_learning/README.md) covers hardware, environments and the archived NVFlare 2.6 videos.

#### What You'll Learn

- Advanced federated learning algorithms: FedOpt, FedProx, and more
- Workflows: cyclic, split learning, swarm learning
- Training and fine-tuning large language models (LLMs) with NVIDIA FLARE
- Federated XGBoost with tree and histogram exchange, including homomorphic encryption
- High-level vs. low-level APIs in NVIDIA FLARE

#### Federated Learning Algorithms and Workflows [[Open notebooks](./part-4_advanced_federated_learning/chapter-7_algorithms_and_workflows/07.0_introduction/introduction.ipynb)]
- Explore various federated learning algorithms and workflow strategies with NVIDIA FLARE

#### Federated LLM Training [[Open notebooks](./part-4_advanced_federated_learning/chapter-8_federated_LLM_training/08.0_introduction/introduction.ipynb)]
- Learn how to train and fine-tune large language models in a federated setting with NVIDIA FLARE

#### NVIDIA FLARE Low-level APIs [[Open notebooks](./part-4_advanced_federated_learning/chapter-9_flare_low_level_apis/09.0_introduction/introduction.ipynb)]
- Build controllers and executors, exchange tasks and data, then implement a synchronous peer-to-peer algorithm

#### Federated XGBoost [[Open notebooks](./part-4_advanced_federated_learning/chapter-10_federated_XGBoost/10.0_introduction/introduction.ipynb)]
- Compare horizontal and vertical training, run bagging and cyclic jobs and examine how homomorphic encryption protects intermediate results

### [Federated Learning Applications in Industries](./part-5_federated_learning_applications_in_industries/part-5_introduction.ipynb)
This section demonstrates how NVIDIA FLARE is applied in real-world industry settings, focusing on healthcare, life sciences, and financial services. Learn how federated learning enables collaboration, privacy, and innovation across organizations.

#### What You'll Learn

- How NVIDIA FLARE powers collaborative machine learning in healthcare and life sciences, including:
  - Medical image analysis (e.g., cancer detection, radiology)
  - Survival analysis (e.g., Kaplan-Meier)
  - Genomics and multi-institutional research
  - Drug discovery (if specifically covered)
- Financial services applications, such as:
  - Fraud detection
  - Anomaly detection in transactions
 

#### Federated Learning in Healthcare and Life Sciences [[Open notebooks](./part-5_federated_learning_applications_in_industries/chapter-11_federated_learning_in_healthcare_lifescience/11.0_introduction/introduction.ipynb)]
- Use cases for NVIDIA FLARE in medical research, diagnostics, and drug discovery
- How to train robust, privacy-preserving models across hospitals and research centers

#### Federated Learning in Financial Services [[Open notebooks](./part-5_federated_learning_applications_in_industries/chapter-12_federated_learning_in_financial_services/12.0_introduction/introduction.ipynb)]
- Collaborative model training for fraud detection, credit risk, and regulatory compliance

---

## Getting Started

- Start with the [Running Federated Learning Applications guide](part-1_federated_learning_introduction/chapter-1_running_federated_learning_applications/README.md) for the Recipe API and 2.10 environment setup.
- Check each other section's migration status before using its notebooks with 2.10.
- Refer to the official [NVIDIA FLARE documentation](https://nvflare.readthedocs.io/) for deeper dives and troubleshooting.

---

## Archived videos

These recordings accompany the [original NVFlare 2.6 course](https://github.com/NVIDIA/NVFlare/tree/2.6.0/examples/tutorials/self-paced-training). The examples and commands may differ from the NVFlare 2.10 notebooks.

- [Running applications](part-1_federated_learning_introduction/chapter-1_running_federated_learning_applications/video.md) · [Developing applications](part-1_federated_learning_introduction/chapter-2_develop_federated_learning_applications/video.md)
- [Computing platform](part-2_federated_learning_system/chapter-3_federated_computing_platform/video.md) · [System deployment](part-2_federated_learning_system/chapter-4_setup_federated_system/video.md)
- [Privacy](part-3_security_and_privacy/chapter-5_Privacy_In_Federated_Learning/video.md) · [Security](part-3_security_and_privacy/chapter-6_Security_in_federated_compute_system/video.md)
- [Algorithms and workflows](part-4_advanced_federated_learning/chapter-7_algorithms_and_workflows/video.md) · [Language models](part-4_advanced_federated_learning/chapter-8_federated_LLM_training/video.md) · [Low-level APIs](part-4_advanced_federated_learning/chapter-9_flare_low_level_apis/video.md) · [XGBoost](part-4_advanced_federated_learning/chapter-10_federated_XGBoost/video.md)
- [Healthcare and life sciences](part-5_federated_learning_applications_in_industries/chapter-11_federated_learning_in_healthcare_lifescience/video.md) · [Financial services](part-5_federated_learning_applications_in_industries/chapter-12_federated_learning_in_financial_services/video.md)

Happy learning!
