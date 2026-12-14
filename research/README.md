# Research with NVIDIA FLARE

<img src="../docs/resources/researcher.svg" alt="Researcher Icon" width="100">

Browse the [NVIDIA FLARE Research Catalog](https://nvidia.github.io/NVFlare/research/)
to explore research highlights and find papers and implementations by topic. This
directory lists the projects and includes shared resources and a contribution template.

Research projects in this directory do not all use the same layout. Some provide
NVFlare jobs under `jobs/`, some use a `job.py` recipe, and others include
scripts, notebooks, or links to external reference code. Start with the project's
local or upstream README for setup, data, and run instructions.

## Published and Reference Implementations

| Project | Description |
| --- | --- |
| [MemCo: Memory-Centric Collaboration](./memco/README.md) | Two Collab API clients share Wilson-selected PDDL experience and retrieve memory before each action on held-out tasks. |
| [FedMoSA: Federated Medical Image Segmentation under Modality Heterogeneity via Specialized Adapters](https://github.com/obedjamir/FedMoSA/tree/main/nvflare) | Externally maintained example of federated SAM adaptation across clients with different modalities (CT/MR): modality-specialized and shared adapters, modality-restricted and modality-balanced aggregation and prototype alignment, using a custom `ModelController` and the Client API (MICCAI 2026; [validation](https://github.com/obedjamir/FedMoSA/tree/main/nvflare#validation)). |
| [decent-vla: Federated Fine-Tuning of Vision-Language-Action Models](./decent-vla/README.md) | Federated fine-tuning of SmolVLA, π0.5 and GR00T N1.7 on LIBERO with FedAvg, FedProx and FedAdam, using the NVFlare simulator and the settings of the authors' paper ([arXiv 2026](https://arxiv.org/abs/2609.22973)). |
| [TRAP: experimental memorization reduction](./memorization-reduction/README.md) | Reference-based token penalty and report-only model audits ([arXiv 2026](https://arxiv.org/abs/2609.32293)), with a [Hugging Face GPU workflow](./memorization-reduction/huggingface/README.md), an optional CPU smoke example, and completed [benchmark](./memorization-reduction/TRAP_DP_RESULTS.md) and [SDK validation](./memorization-reduction/SDK_VALIDATION_GB300.md) reports. |
| [BreastG-FCL: Graph-Conditioned Federated Continual Learning for Breast Cancer Radiogenomics](./breastg-fcl/README.md) | TCGA-BRCA classification with TCIA spatial/temporal graph context, generative replay, and NVFlare Collab API execution ([IEEE HealthCom 2026](https://ryougish1k1.github.io/assets/pdf/qiangyang2026healthcom.pdf)). |
| [FedRevive: Reviving Stale Updates with Data-Free Knowledge Distillation](./fedrevive/README.md) | CollabAPI implementation of FedAvg, FedBuff, and FedRevive under reproducible asynchronous arrival schedules ([arXiv 2025](https://arxiv.org/abs/2511.00655)). |
| [Auto-FL-Research](./auto-fl-research/README.md) | Coding agents propose and evaluate federated learning algorithms under a fixed evaluation protocol ([arXiv 2026](https://arxiv.org/abs/2607.01366)). |
| [FedCoRe: Federated Cross-Modal Representation Completion](./fedcore/README.md) | Missing-image completion with Qwen3-VL, valid-supervision aggregation, and an MNIST public quickstart ([arXiv 2026](https://arxiv.org/abs/2608.18311)). |
| [Privacy-Preserving Federated Fraud Detection in Payment Transactions with NVIDIA FLARE](./fsi-fraud-detection/README.md) | Payment fraud detection across heterogeneous financial institutions ([arXiv 2026](https://arxiv.org/abs/2603.13617)). |
| [FedUMM: Federated Learning for Unified Multimodal Models](./fedumm/README.md) | Federated unified multimodal model training with parameter-efficient updates ([arXiv 2026](https://arxiv.org/abs/2601.15390)). |
| [FedNCA - Equitable Federated Learning with NCA](./FedNCA/README.md) | Equitable federated learning with NCA ([MICCAI 2025](https://arxiv.org/abs/2506.21735)). |
| [FedHCA2: Towards Hetero-Client Federated Multi-Task Learning](./fedhca2/README.md) | Heterogeneous-client federated multi-task learning ([CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Lu_FedHCA2_Towards_Hetero-Client_Federated_Multi-Task_Learning_CVPR_2024_paper.html), [arXiv](https://arxiv.org/abs/2311.13250)). |
| [FedBPT: Efficient Federated Black-box Prompt Tuning for Large Language Models](./fed-bpt/README.md) | Black-box prompt tuning for federated language model adaptation ([ICML 2024](https://arxiv.org/abs/2310.01467)). |
| [ConDistFL: Conditional Distillation for Federated Learning from Partially Annotated Data](./condist-fl/README.md) | Conditional distillation for partially annotated medical image segmentation ([DeCaF 2023](https://arxiv.org/abs/2308.04070)). |
| [FedOBD: Opportunistic Block Dropout for Efficiently Training Large-scale Neural Networks through Federated Learning](./fedobd/README.md) | Communication-efficient block dropout for large-scale federated models ([IJCAI 2023](https://www.ijcai.org/proceedings/2023/0394.pdf), [arXiv](https://arxiv.org/abs/2208.05174)). |
| [FedCE: Fair Federated Learning via Client Contribution Estimation](./fed-ce/README.md) | Fair federated medical image segmentation via contribution estimation ([CVPR 2023](https://arxiv.org/abs/2303.16520)). |
| [One-shot Vertical Federated Learning with CIFAR-10](./one-shot-vfl/README.md) | Communication-efficient vertical federated learning with limited overlapping samples ([ICCV 2023](https://arxiv.org/abs/2303.16270)). |
| [Personalized Federated Learning with FedSM Algorithm](./fed-sm/README.md) | Personalized federated medical image segmentation ([CVPR 2022](https://arxiv.org/abs/2203.10144)). |
| [Quantifying Data Leakage in Federated Learning](./quantifying-data-leakage/README.md) | Gradient inversion attacks and data leakage analysis ([IEEE Transactions on Medical Imaging](https://arxiv.org/abs/2202.06924)). |
| [Auto-FedRL](./auto-fed-rl/README.md) | Federated hyperparameter optimization for medical image segmentation ([ECCV 2022](https://arxiv.org/abs/2203.06338)). |
| [FedBN: Federated Learning on Non-IID Features via Local Batch Normalization](./fed-bn/README.md) | Local batch normalization for feature-shifted federated learning ([ICLR 2021](https://arxiv.org/abs/2102.07623)). |
| [Privacy-preserving Federated Brain Tumour Segmentation](./brats18/README.md) | Federated brain tumor segmentation with privacy-preserving training ([MLMI 2019](https://arxiv.org/abs/1910.00962)). |
| [telltale: cross-round client drift monitoring](https://github.com/rybrennan/telltale/tree/main/examples/nvflare) | Externally maintained experimental example of cross-round client drift monitoring, with measured detection delay and false-alarm rates ([results](https://github.com/rybrennan/telltale/blob/main/examples/nvflare/README.md#results)). |
| [FDS: Federated Dataset Simulation](https://github.com/siomvas/fds/tree/main/examples/nvflare) | Externally maintained. Label-free partitioning of centralized datasets into heterogeneous clients for classification, segmentation and detection, trained with the Recipe and Client APIs ([NeurIPS 2026](https://openreview.net/forum?id=oIgrH55uFj)). |

## Agent-Assisted Research Workflow

- [Auto-FL Research with NVFlare](./auto-fl-research/README.md) provides
  an autoresearch-style control plane, CIFAR-10 simulation harness, bounded
  mutation workflow, and reporting tools for agent-assisted FL experiments.

## Shared Data and Task Support

- [Prostate multi-source data preparation](./prostate/README.md) contains
  shared data preparation instructions used by prostate segmentation research
  projects such as FedCE and FedSM.

## Contributor Template

- [Sample Research Project](./sample-research/README.md) is a flexible README
  template for new research contributions. It shows the common information
  contributors should provide while allowing each project to use the code,
  job, notebook, or external-reference layout that best fits the work.

## Contributing

You can contribute a link to an external NVFlare research example or a full
implementation under `research/`. If your project already has an author-maintained
repository, we encourage linking to it. Both paths call for a meaningful, working
NVFlare example, clear public documentation, and evidence of a successful run.
A paper or preprint is encouraged but not required.

Follow the [research contribution guide](./CONTRIBUTING.md) for submission and
validation expectations. For implementations hosted here, start with the
[sample research template](./sample-research/README.md); link-only submissions do
not require a local project directory or copy of the template.
