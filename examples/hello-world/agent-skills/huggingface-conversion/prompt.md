I have an existing Hugging Face Trainer project in ./source. Convert it to
federated learning using FedAvg and validate it locally with 2 clients and
2 rounds of training. Preserve the original training budget of one local
epoch per client per round. Split the training and validation data
deterministically without overlap, with two training records and one
validation record per client.

You may download any required public model artifacts,
including tokenizer and configuration files, if they are not already cached.
Proceed without asking for additional confirmation.
