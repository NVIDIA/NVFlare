# Fine-tune Llama with LoRA adapters

Run two simulated sites on your CPU with the NVFlare 2.10 Recipe API. The example generates its own data and runs offline after installation.

## Install

Follow the [course setup](../../../README.md) to install the matching checkout in a virtual environment. With the corresponding published release, run `python -m pip install -r requirements.txt` from this folder.

## Code Structure

```text
job.py              # Recipe and local simulator
client.py           # Client implementation
model.py            # Model definition
prepare_data.py     # Synthetic examples
requirements.txt    # Runtime dependencies
```

## Data

Each site has two English–French word pairs. The evaluation prompt adds “please”. Only the answer contributes to the training loss.

## Model

[model.py](model.py) defines the network. Both sites start with the same one-layer Llama model trained on four public word pairs. They share a vocabulary of 12 tokens. A rank-four LoRA adapter targets query and value projections.

## Client Code

In [client.py](client.py), each site tests the model it receives. For a training task, the site takes four steps with the AdamW optimizer. For an evaluation task, it reports the results without updating the model. Each site trains and sends only the adapter weights.

## Job Recipe Code

Open [job.py](job.py) to inspect the configuration. `FedAvgRecipe` averages adapter weights for three rounds. Clients must use the same base weights and vocabulary.

## Run Job

```bash
python job.py
```

## Output

The simulator prints the result folder. Inspect `server/simulate_job/app_server/FL_global_model.pt` in the result folder. The model state contains four adapter tensors with 448 values.

## Export and Deploy

Run `python job.py --export --export-dir ./exports` to inspect `exports/peft` without training. Review the code, site names and dependencies before submitting to a federation.

## Next Steps

[Open the exercise](../LLM_PEFT.ipynb) · [Choose another lesson](../../../README.md)
