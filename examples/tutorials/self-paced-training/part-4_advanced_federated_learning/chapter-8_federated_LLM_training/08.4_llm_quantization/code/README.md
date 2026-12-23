# Quantize training messages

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

[model.py](model.py) defines the network. A one-layer Hugging Face Llama decoder warms up on four public word pairs. The 12-token vocabulary is shared.

## Client Code

The Client API loop in [client.py](client.py) scores incoming weights, performs four AdamW steps on a training task and returns only scores on an evaluation task.

## Job Recipe Code

Open [job.py](job.py) to inspect the configuration. `FedAvgRecipe` pairs an FP16 output filter with a dequantizer at the receiver in each direction. Only training messages use these filters.

## Run Job

```bash
python job.py
```

## Output

The simulator prints the result folder. Look for `Before quantization` in `server/log.txt`. Compare raw tensor sizes with the change in final loss.

## Customize the Run

Run `python job.py --full-precision --workspace-root ./fp32` for a comparison without quantization.

## Export and Deploy

Run `python job.py --export --export-dir ./exports` to inspect `exports/quant` without training. Review the code, site names and dependencies before submitting to a federation.

## Next Steps

[Open the exercise](../LLM_quantization.ipynb) · [Choose another lesson](../../../README.md)
