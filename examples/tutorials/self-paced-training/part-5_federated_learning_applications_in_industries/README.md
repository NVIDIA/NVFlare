# Federated Learning Applications in Industries

Start with the [introduction notebook](./part-5_introduction.ipynb). For the full course outline, see the [self-paced-training README](../README.md).

## Run the applications with NVFlare 2.10

For a Recipe API introduction, see [Running Federated Learning Applications](../part-1_federated_learning_introduction/chapter-1_running_federated_learning_applications/README.md). For each application, follow its notebook’s setup instructions and select the corresponding Jupyter kernel. Use a separate Python 3.11 environment for each local exercise. BioNeMo and Holoscan use their own containers.

- [Healthcare and life sciences](chapter-11_federated_learning_in_healthcare_lifescience/11.0_introduction/introduction.ipynb) covers MONAI classification and segmentation, BioNeMo, AMPLIFY and Holoscan analytics. The training and device exercises retain their dataset, model, container and hardware requirements.
- [Financial services](chapter-12_federated_learning_in_financial_services/12.0_introduction/introduction.ipynb) follows ten banks through feature enrichment, preprocessing, optional GraphSAGE embeddings and horizontal XGBoost. The [federated XGBoost wheel](chapter-12_federated_learning_in_financial_services/12.1_end_to_end_federated_fraud_detection/requirements.txt) targets Linux x86_64. The optional GNN training requires CUDA.

The [healthcare videos](chapter-11_federated_learning_in_healthcare_lifescience/video.md) and [finance video](chapter-12_federated_learning_in_financial_services/video.md) show earlier job commands. Use the notebooks for the current API calls. The [archived 2.6 course](https://github.com/NVIDIA/NVFlare/tree/2.6.0/examples/tutorials/self-paced-training) remains available.
