# Agent Skills: Convert a Hugging Face Trainer Project

This example demonstrates using the NVFLARE Convert Hugging Face Agent Skill
with Codex or Claude Code. The standalone Transformers `Trainer` project is
converted to a two-site NVFLARE FedAvg job.

## Setup

Install NVFLARE using the [Installation guide](https://nvflare.readthedocs.io/en/main/installation.html), keeping
the release, local wheel, or editable installation already selected. Then install the example dependencies:

```bash
python -m pip install -r source/requirements.txt
```

For an example downloaded with `nvflare examples get`, install the skills from its recorded source revision:

```bash
NVFLARE_REVISION=$(nvflare examples revision) &&
npx skills add "https://github.com/NVIDIA/NVFlare/tree/${NVFLARE_REVISION}/skills" --skill '*' -a codex -a claude-code -y
```

If you already have NVFLARE cloned at the same revision, use its top-level skills directory instead:

```bash
npx skills add "<nvflare-repo>/skills" --skill '*' -a codex -a claude-code -y
```

## Code Structure

```text
huggingface-conversion/
├── PROMPT.md               # prompt for the coding agent
├── README.md
└── source/
    ├── train.py            # standalone Transformers Trainer workflow
    ├── train.jsonl         # synthetic training records
    ├── valid.jsonl         # synthetic validation records
    └── requirements.txt    # source-project dependencies
```

## Data

The JSONL files contain synthetic text classification records. The tiny public
model is downloaded on first run, so running the source workload requires
Internet access or a pre-populated Hugging Face cache. The conversion must
partition these records site-locally.

## Model

`source/train.py` constructs a Transformers `Trainer` with an accuracy metric
and a one-epoch local training budget.

## Run Agent Conversion

Open this directory in Codex or Claude Code and ask it to follow `PROMPT.md`:

```text
Follow the instructions in PROMPT.md
```

`PROMPT.md` contains this prompt, which you can also paste directly:

```text
I have an existing Hugging Face Trainer project in ./source. Convert it to
federated learning using FedAvg and validate it locally with 2 clients and
2 rounds of training. You may download any required public model artifacts,
including tokenizer and configuration files, if they are not already cached.
Proceed without asking for additional confirmation.
```

## Run the Starting Project

Run the standalone source project with:

```bash
cd source
python train.py
```

## Output Summary

The coding agent reports the validation result and artifact paths. Review its
changes before using the pattern with real data.
