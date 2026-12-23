# Exchange low-rank adapters

Run a two-site NVFlare 2.10 Recipe API exercise on CPU. No dataset, model download or account is needed.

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

Each site has two English–French word pairs. The evaluation prompt adds “please”. The response is the only supervised token.

## Model

[model.py](model.py) defines the network. A one-layer Hugging Face Llama decoder warms up on four public word pairs. The 12-token vocabulary is shared. A rank-four LoRA adapter targets query and value projections.

## Client Code

The Client API loop in [client.py](client.py) scores incoming weights, performs four AdamW steps on a training task and returns only scores on an evaluation task. Only the adapter participates in training and transmission.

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
