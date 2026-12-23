# Federated MedGemma Fine-Tuning

This example adapts Google's centralized [MedGemma fine-tuning notebook](https://github.com/google-health/medgemma/blob/main/notebooks/fine_tune_with_hugging_face.ipynb) into an NVFlare federated workflow. It fine-tunes [MedGemma 4B IT](https://huggingface.co/google/medgemma-4b-it) on the [NCT-CRC-HE-100K](https://zenodo.org/records/1214456) histopathology dataset using Hugging Face `TRL`, [QLoRA](https://arxiv.org/abs/2305.14314), and FedAvg across 3 clients.

The example is self-contained: data download/prep scripts live next to the FL client, model wrapper, and job recipe.

The fine-tuning data follows the official notebook's setup: [NCT-CRC-HE-100K](https://zenodo.org/records/1214456), a dataset of histopathology image patches from human colorectal cancer and normal tissue. The downstream task is a vision classification task framed as multimodal instruction tuning: for each image patch, the model is prompted with a multiple-choice tissue-type question and learns to generate one of nine labels (`adipose`, `background`, `debris`, `lymphocytes`, `mucus`, `smooth muscle`, `normal colon mucosa`, `cancer-associated stroma`, or `colorectal adenocarcinoma epithelium`).

## Before you start: Hugging Face gated model

Weights for [`google/medgemma-4b-it`](https://huggingface.co/google/medgemma-4b-it) are **gated** on Hugging Face. The repo is visible to everyone, but you must accept the license terms and be allowlisted before file downloads work.

1. Sign in at [huggingface.co](https://huggingface.co) and open [`google/medgemma-4b-it`](https://huggingface.co/google/medgemma-4b-it).
2. On the model page, follow **Access MedGemma on Hugging Face**: review and agree to the **Health AI Developer Foundations** terms so your account is authorized (this is often instant after you accept).
3. If you see an error such as *access is restricted and you are not in the authorized list*, you are not allowlisted yet—repeat the access step on the model page while logged into the correct account, or wait if access is pending.
4. On every machine that downloads or trains the model, use that **same** Hugging Face account: run `huggingface-cli login` or set the `HF_TOKEN` environment variable.

## Code structure

| File | Role |
|------|------|
| `data_utils.py` | Shared prompt, class-label mappings, dataset splitting helpers, and response parsing helpers. |
| `lora_utils.py` | Shared LoRA key, rank, and truncation helpers used by the client and custom aggregators. |
| `utils.py` | Shared path, memory, and CUDA runtime helpers used by the client. |
| `model.py` | MedGemma LoRA wrapper used by the server and clients. The server stores a fixed-rank global LoRA bank and exchanges only adapter weights. |
| `client.py` | NVFlare client entry point. Loads MedGemma in 4-bit, truncates the incoming global LoRA bank to the site's local rank, runs local SFT with `SFTTrainer`, and sends back only the active local factors. |
| `custom_aggregators.py` | Server-side max-rank LoRA aggregators for the paper baseline (`naive`) and HLoRA (`hlora`). |
| `job.py` | FedAvg recipe for 3 clients with per-site data paths, configurable local/global LoRA ranks, and selectable LoRA aggregation (`naive` or `hlora`). |
| `download_data.py` | Downloads and extracts `NCT-CRC-HE-100K.zip` from Zenodo. |
| `prepare_data.py` | Discovers image files, builds class-skewed site shards by default, and writes `train.json` / `validation.json` for each client. |
| `run_inference.py` | Runs before/after inference on prepared validation samples using either the base model, an adapter directory, or NVFlare `FL_global_model.pt`. |
| `run_evaluation.py` | Evaluates base vs fine-tuned accuracy, per-class precision/recall/F1, and Macro-F1 on `CRC-VAL-HE-7K`, following the MedGemma notebook's evaluation setup. |

## Prerequisites

- **Hugging Face:** allowlisted access and local auth for [`google/medgemma-4b-it`](https://huggingface.co/google/medgemma-4b-it), as described in [Before you start: Hugging Face gated model](#before-you-start-hugging-face-gated-model).
- Python 3.10+
- A CUDA GPU per client that supports `bfloat16` and has at least 40 GB of memory for MedGemma QLoRA.

## 1. Install dependencies

From this directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

## 2. Download and prepare data

Download and extract the NCT-CRC-HE-100K archive:

```bash
python download_data.py
```

To also download the `CRC-VAL-HE-7K` evaluation dataset used in the notebook's evaluation section:

```bash
python download_data.py --include_eval
```

Then create client splits:

```bash
python prepare_data.py
```

By default, `prepare_data.py` creates 3 client shards with `3333` samples per client and `333` validation samples per client. It now uses a more heterogeneous, class-skewed split by default so the FL setup is less IID and more informative for comparing naive LoRA averaging against HLoRA. With 3 clients, the dominant label groups are:

- `site-1`: `A: adipose`, `B: background`, `C: debris`
- `site-2`: `D: lymphocytes`, `E: mucus`, `F: smooth muscle`
- `site-3`: `G: normal colon mucosa`, `H: cancer-associated stroma`, `I: colorectal adenocarcinoma epithelium`

Output:

```
  site-1: train=3000 -> ./data/site-1/train.json, validation=333 -> ./data/site-1/validation.json
  site-2: train=3000 -> ./data/site-2/train.json, validation=333 -> ./data/site-2/validation.json
  site-3: train=3000 -> ./data/site-3/train.json, validation=333 -> ./data/site-3/validation.json
Wrote label distribution plot to ./data/split_label_distribution.svg
```

`prepare_data.py` also writes a `split_label_distribution.svg` chart so you can quickly inspect how non-IID the client training shards are. The image below is an example of the default 3-client heterogeneous split layout:

![Example client label distribution](assets/default_split_label_distribution.svg)

Useful flags:

- `--split_strategy random` restores the older IID-style random sharding.
- `--dominant_fraction 0.8` controls how strongly each heterogeneous site is biased toward its dominant label group.
- `--plot_path /path/to/split_label_distribution.svg` overrides where the SVG summary plot is written.
- `--samples_per_client 0` uses the full dataset evenly across all clients.
- `--validation_size_per_client 0` disables per-site validation files.
- `--dataset_dir /path/to/NCT-CRC-HE-100K` points to a different extracted dataset location.

## 3. Run the federated job

With data prepared under `./data/site-{1,2,3}`:

```bash
python job.py
```

Important notes:

- The example defaults to pure LoRA-only FL exchange (`modules_to_save` empty). Freezing dense `lm_head` and `embed_tokens` (~1.34B parameters across the two matrices, ~2,560.6 MiB per client per round in `bfloat16`) avoids transferring dense vocabulary weights every round: in 3-round runs (`site-1=4`, `site-2=8`, `site-3=16`, `seed=42`, full `CRC-VAL-HE-7K` `n=7,180`), LoRA-only cuts total 3-round uplink by **60.8x** (`-98.35%`, `385.5 MiB` vs. `23,431.1 MiB`) and bidirectional full-bank traffic by **97.70%** (`1,266.65 MiB` vs. `55,039.77 MiB`) with no accuracy loss for HLoRA (`95.38%` vs. `95.32%` accuracy, `93.46%` vs. `93.33%` Macro-F1, and `97.54%` vs. `96.41%` `site-1` `r=4` `{A, B, C}` mean recall). To opt back into training and exchanging dense embedding/head weights, pass `--modules_to_save lm_head embed_tokens` (only empty or this tied pair is supported because MedGemma ties their weights).
- The server keeps a fixed global LoRA rank bank (`--global_lora_rank`, default `16`). By default, the 3-client example uses distinct local ranks `4,8,16`, and the client truncates the incoming global bank to its local rank before training.
- `job.py` defaults to `--lora_aggregation naive`, which matches the HLoRA paper's baseline by averaging LoRA `A` and `B` factors separately inside that fixed global rank bank.
- `python job.py --lora_aggregation hlora` enables HLoRA-style server aggregation: the server reconstructs each client's LoRA update as `B @ A`, averages those reconstructed updates, and projects the result back to the configured global rank bank. When `--modules_to_save` is specified, those non-LoRA tensors still use ordinary weighted averaging.
- Both aggregation modes weight clients by the number of local training examples reported by the client (`num_examples`), rather than relying on the first received adapter as a template.
- `job.py` defaults to 3 clients and one GPU per client. If needed, override the GPU mapping with `--gpu "[0],[1],[2]"`.
- The client uses the same prompt format, 4-bit quantization, LoRA target modules (`all-linear`, `r`, `lora_alpha=16`), and multimodal collator pattern as the official notebook, except that `modules_to_save` defaults to empty (LoRA-only) rather than training `lm_head` and `embed_tokens`. Pass `--modules_to_save lm_head embed_tokens` to match the notebook's dense head/embedding training.
- When `--lora_aggregation hlora` is used, the default simulator output path changes from `/tmp/nvflare/simulation/medgemma/...` to `/tmp/nvflare/simulation/medgemma-hlora/...`.

Useful flags:

| Option | Description | Example |
|--------|-------------|---------|
| `--workspace` | Override the simulator workspace root. | `python job.py --workspace /data/nvflare/sim` |
| `--n_clients` | Number of federated clients (default: 3). Must match the number of `--gpu` groups and prepared `data/site-*` directories. | `python job.py --n_clients 5` |
| `--num_rounds` | Number of FL rounds. | `python job.py --num_rounds 5` |
| `--max_steps` | Limit local steps per round for quick tests. | `python job.py --max_steps 50` |
| `--learning_rate` | Peak learning rate for local SFT. | `python job.py --learning_rate 1e-4` |
| `--global_lora_rank` | Server-side LoRA bank rank used for aggregation and checkpoint persistence. | `python job.py --global_lora_rank 16` |
| `--site_lora_ranks` | Comma-separated local LoRA ranks per site, e.g. `4,8,16` for three clients. If omitted, the job auto-assigns distinct ranks up to `--global_lora_rank`. | `python job.py --site_lora_ranks 4,8,16` |
| `--lora_aggregation` | LoRA aggregation strategy: `naive` for separate factor averaging in the global bank, `hlora` for reconstructed-update aggregation. | `python job.py --lora_aggregation hlora` |
| `--modules_to_save` | Optional base modules to train and exchange in full alongside LoRA adapters (default: empty / LoRA-only; only empty or the tied pair `lm_head embed_tokens` is supported). | `python job.py --modules_to_save lm_head embed_tokens` |
| `--wandb` | Enable Weights & Biases tracking if `WANDB_API_KEY` is set. | `python job.py --wandb` |

To compare the paper baseline against HLoRA with heterogeneous client ranks, the default 3-client run already uses `site-1=4`, `site-2=8`, and `site-3=16`. You can also set the layout explicitly:

```bash
python job.py --lora_aggregation naive --global_lora_rank 16 --site_lora_ranks 4,8,16
python job.py --lora_aggregation hlora --global_lora_rank 16 --site_lora_ranks 4,8,16
```

In 3-round runs with this heterogeneous-rank layout (`4,8,16`, full `CRC-VAL-HE-7K`, `n = 7,180`), HLoRA consistently outperformed the naive factor-averaging baseline under both the new LoRA-only default and the opt-in dense `--modules_to_save lm_head embed_tokens` setup:

| Exchange mode | Seed / run | Naive | HLoRA | Delta | 3-round uplink |
|---------------|------------|-------|-------|-------|----------------|
| LoRA-only (default) | `seed=42` (B300) | `0.8946` (`6423/7180`, Macro-F1 `0.8729`) | `0.9538` (`6848/7180`, Macro-F1 `0.9346`) | `+0.0592` | `385.5 MiB` |
| `--modules_to_save lm_head embed_tokens` | `seed=42` (B300) | `0.9096` (`6531/7180`, Macro-F1 `0.8760`) | `0.9532` (`6844/7180`, Macro-F1 `0.9333`) | `+0.0436` | `23,431.1 MiB` |
| `--modules_to_save lm_head embed_tokens` | default (H100) | `0.8955` (`6430/7180`) | `0.9414` (`6759/7180`) | `+0.0459` | `23,431.1 MiB` |
| `--modules_to_save lm_head embed_tokens` | alternate (H100) | `0.8961` (`6434/7180`) | `0.9366` (`6725/7180`) | `+0.0405` | `23,431.1 MiB` |

*(Differences between the B300 and H100 `--modules_to_save lm_head embed_tokens` rows reflect hardware/run-to-run variance on the same 3-round setup.)*

Per-site resource logs from H100 runs showed that the impact of local rank depends on how far apart the ranks are. With `4,8,16`, peak memory and round time stayed fairly similar because the shared MedGemma base model (and dense `modules_to_save`, when enabled) still dominate the footprint. With larger heterogeneous ranks such as `16,128,256`, the expected rank-dependent memory growth became clearly visible, while round runtime still changed only modestly.

This example is inspired by the HLoRA paper, but it is not an exact reproduction:

- The paper evaluates text tasks in the Plato FL framework, while this example adapts the idea to MedGemma histopathology fine-tuning in NVFlare.
- The paper discusses estimating suitable client ranks during training. This example uses a fixed server-side LoRA bank plus configured client ranks (`4,8,16` by default for 3 clients) rather than adaptive rank selection.
- The HLoRA logic here is implemented through a custom aggregator plus a rank-aware client while keeping the stock FedAvg controller path.
- HLoRA is applied only to the LoRA `A/B` factors. By default, `modules_to_save` is empty (LoRA-only exchange); if the tied `lm_head` and `embed_tokens` pair is explicitly enabled via `--modules_to_save`, those dense weights are aggregated with ordinary weighted averaging.

## 4. Run inference

Compare the base model against the FL-trained global adapter on prepared validation samples.

Base model:

```bash
python run_inference.py --model_path google/medgemma-4b-it
```

Federated fine-tuned global model:

```bash
python run_inference.py --model_path /tmp/nvflare/simulation/medgemma/server/simulate_job/app_server/FL_global_model.pt
```

`run_inference.py` prints the ground-truth tissue label, the parsed model prediction, and the raw generated text for each sample.

Example output before fine-tuning:

```text
--- Sample 1 ---
Ground truth: A: adipose
Prediction:   G: normal colon mucosa
Raw output:   Based on the image, the most likely tissue type is **G: normal colon mucosa**.

Here's why:

*   The image shows a relatively uniform, pink-ish background with some

--- Sample 2 ---
Ground truth: I: colorectal adenocarcinoma epithelium
Prediction:   I: colorectal adenocarcinoma epithelium
Raw output:   Based on the image, the most likely tissue type is **(I) colorectal adenocarcinoma epithelium**.

Here's why:

*   **Epithelial cells:** The image shows a collection of
```

Global model after fine-tuning:

```text
--- Sample 1 ---
Ground truth: A: adipose
Prediction:   A: adipose
Raw output:   A: adipose

--- Sample 2 ---
Ground truth: I: colorectal adenocarcinoma epithelium
Prediction:   I: colorectal adenocarcinoma epithelium
Raw output:   I: colorectal adenocarcinoma epithelium
```

This qualitative shift suggests that fine-tuning is capturing the downstream task well. Before fine-tuning, the base model often answers in a more open-ended, explanatory style and can miss the target class label. After fine-tuning, the global model responds in the compact label format used during training and aligns more directly with the expected tissue-classification output.

## 5. Evaluate accuracy before and after fine-tuning

The MedGemma [fine-tuning notebook](https://github.com/google-health/medgemma/blob/main/notebooks/fine_tune_with_hugging_face.ipynb) evaluates on the separate [CRC-VAL-HE-7K](https://zenodo.org/records/1214456) dataset rather than on the fine-tuning split. This example includes `run_evaluation.py` to mirror that setup and compute accuracy for the base model and the fine-tuned global model on the same evaluation subset.

First, download the evaluation dataset if you have not already:

```bash
python download_data.py --include_eval
```

Then run:

```bash
python run_evaluation.py \
  --dataset_dir ./CRC-VAL-HE-7K \
  --tuned_model_path /tmp/nvflare/simulation/medgemma/server/simulate_job/app_server/FL_global_model.pt
```

By default, `run_evaluation.py`:

- uses `google/medgemma-4b-it` as the before-fine-tuning baseline,
- evaluates on a shuffled subset of **1000 samples**, matching the notebook's default,
- computes overall accuracy, Macro-Precision, Macro-Recall, Macro-F1, and per-class support/precision/recall/F1 across all 9 tissue classes (`A`–`I`), and reports the delta.

> Note, this can take a while to execute and prints both the overall summary and per-class metric tables:

**Example Evaluation Result (illustrative 1000-sample run with `--modules_to_save lm_head embed_tokens`; see the LoRA-only full-dataset `n=7,180` table above for default-run numbers)**
```
Evaluation summary
Base model:       accuracy=0.4130 (413/1000), macro_f1=..., macro_recall=..., unparsed=0
Fine-tuned model: accuracy=0.9540 (954/1000), macro_f1=..., macro_recall=..., unparsed=0
Delta:            accuracy=+0.5410, macro_f1=..., macro_recall=...
```

Useful flags:

- `--max_samples 0` evaluates the full CRC-VAL-HE-7K dataset.
- `--finetune_only` skips the repeated base-model pass and evaluates only the fine-tuned checkpoint.
- `--output_json /path/to/metrics.json` writes the overall and per-class evaluation metrics to a JSON file.
- `--show_examples 2` prints a couple of qualitative prediction examples per model before the summary.
- `--base_model_path /path/to/model` evaluates a different unfine-tuned checkpoint as the baseline.

## Sources

- Official centralized baseline: [fine_tune_with_hugging_face.ipynb](https://github.com/google-health/medgemma/blob/main/notebooks/fine_tune_with_hugging_face.ipynb)
- MedGemma model: [google/medgemma-4b-it](https://huggingface.co/google/medgemma-4b-it)
- Training data: [NCT-CRC-HE-100K on Zenodo](https://zenodo.org/records/1214456)
- Heterogeneous LoRA reference: [Heterogeneous LoRA for Federated Fine-tuning of On-Device Foundation Models (HetLoRA)](https://research.google/pubs/heterogeneous-lora-for-federated-fine-tuning-of-on-device-foundation-models/)
- HLoRA reference: [HLoRA: Towards Efficient Federated Fine-Tuning of Large Language Models with Heterogeneous LoRA](https://arxiv.org/abs/2503.00813)
