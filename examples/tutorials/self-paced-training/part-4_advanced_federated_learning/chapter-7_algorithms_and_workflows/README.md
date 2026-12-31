# Federated learning algorithms and workflows

Use CIFAR-10 to compare training algorithms and explore how sites exchange model updates. Complete private set intersection before split learning. The two lessons share the same record IDs.

[Setup and hardware requirements](../training.md) · [Archived videos (NVFlare 2.6)](video.md)

To try FedProx in the TensorFlow algorithms lesson, run `python job.py --algo fedprox` in the lesson directory. Each site penalizes drift from the received model with `--fedprox_mu` (default 0.01). Use `--algo fedavg` for the comparison without the penalty.

## Lessons

- [Algorithms and workflows](07.0_introduction/introduction.ipynb)
- [Workflows and controllers](07.1_workflows/different_workflow_patterns.ipynb)
- [FedAvg, FedOpt and SCAFFOLD](07.2_algorithms/07.2.1_advanced_algos/advanced_fl_algorithms.ipynb)
- [Cyclic weight transfer](07.2_algorithms/07.2.2_cyclic/cyclic_weight_transfer_example.ipynb)
- [Swarm learning and cross-site evaluation](07.2_algorithms/07.2.3_swarm_learning/swarm_learning.ipynb)
- [Private set intersection](07.2_algorithms/07.2.4_split_learning/federated_private_set_intersection.ipynb)
- [Split learning](07.2_algorithms/07.2.4_split_learning/split_learning.ipynb)
- [Algorithms and workflows recap](07.3_recap/recap.ipynb)

[Advanced federated learning](../part-4_introduction.ipynb)
