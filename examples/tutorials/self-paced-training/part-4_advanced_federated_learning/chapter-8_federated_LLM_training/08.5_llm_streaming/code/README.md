# Tensor streaming and server memory use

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

[model.py](model.py) defines the network. Both sites start with the same one-layer Llama model trained on four public word pairs. They share a vocabulary of 12 tokens.

## Client Code

In [client.py](client.py), each site tests the model it receives. For a training task, the site takes four steps with the AdamW optimizer. For an evaluation task, it reports the results without updating the model.

## Job Recipe Code

Open [job.py](job.py) to inspect the configuration. `FedAvgRecipe` transfers PyTorch tensors in groups with a target size of 4,096 bytes. Individual tensors can exceed this size. The server stores received tensors temporarily on disk. Use a private local disk with enough free space.

## Run Job

```bash
python job.py
```

## Output

The simulator prints the result folder. Compare final model values with the in-memory run. Temporary files may be deleted before the run ends.

## Customize the Run

Run `python job.py --in-memory --workspace-root ./memory` to retain streaming and disable disk offload.

## Export and Deploy

Run `python job.py --export --export-dir ./exports` to inspect `exports/stream` without training. Review the code, site names and dependencies before submitting to a federation.

## Next Steps

[Open the exercise](../LLM_streaming.ipynb) · [Choose another lesson](../../../README.md)
