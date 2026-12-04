# Example README Guidelines

These guidelines define the structure of a README for a runnable NVIDIA FLARE
example under `examples/`. They are based on the Hello World examples, most of
which already use this section order under similar headings;
[Hello HuggingFace](hello-world/hello-huggingface/README.md) is the closest
match. New example READMEs, and READMEs being restructured, follow these
guidelines.

## Scope

- **One README per runnable example.** Each folder with its own `job.py` (or
  equivalent entry point) has its own README. Examples that differ only in a
  few files, such as algorithm variants, may share one README with a section
  per variant.
- **Collection READMEs are indexes.** A folder that groups examples, such as
  `examples/advanced/collab`, links to its examples and says which to start
  with. It may show a short start-here command, but it does not repeat each
  example's install, data or run instructions.
- **Job API and infrastructure examples.** An example built with the Job API
  (`FedJob`) describes its job script under **Job Recipe Code**. Deployment and
  infrastructure examples, such as those under `examples/devops`, keep the
  Title, Install, Run Job, Output and Next Steps sections and replace the code
  sections with the setup they describe.
- **Research projects** under `research/` follow
  [research/CONTRIBUTING.md](../research/CONTRIBUTING.md) and its sample
  template instead.

## Principles

- **Write for a user starting in the example folder.** The folder may come from
  `nvflare examples get <id>` or from a source checkout. Every command runs from
  that folder unless the README says otherwise.
- **Show real code.** Code shown in the README is an excerpt of the example's
  source, with a link to the file. Label anything else, such as a simplified
  call, as a sketch.
- **State real defaults.** Values in the README match the defaults in `job.py`
  and the scripts. Update the README when a default changes.
- **Link instead of repeating.** Installation, API, and deployment details
  belong in the documentation; link to them and keep only what this example
  needs.
- **Name the API.** Say which APIs the example uses: Client API
  (`flare.init`, `flare.receive`, `flare.send`), Recipe API, Collab API, or
  FLARE API. The client and server sections depend on this choice.

## Section order

Use these sections in this order, with these `##` headings in new and
restructured READMEs. Omit a conditional section when it does not apply; do not
leave it empty. Example-specific sections, such as comparisons, privacy
trade-offs, results, or limitations, go after **Output** and before
**Next Steps**.

A quickstart whose purpose is the first run, such as
[Hello PyTorch](hello-world/hello-pt/README.md), may put the run and its
output directly after **Install**; the remaining sections keep their order.

| # | Section | Required |
|---|---|---|
| 1 | Title and introduction | Always |
| 2 | Install | Always |
| 3 | Code Structure | Always |
| 4 | Data | When the example uses data |
| 5 | Model | When the example defines or loads a model |
| 6 | Client Code | Always |
| 7 | Server-Side Workflow | When the example has custom server code |
| 8 | Job Recipe Code | Always |
| 9 | Prepare Data | When data or assets must be prepared before the run |
| 10 | Run Job | Always |
| 11 | Output | Always |
| 12 | Customize the Run | When the example has options or variants worth explaining |
| 13 | Export and Deploy | When the job can run outside the simulator |
| 14 | Next Steps | Always |

### 1. Title and introduction

A `#` title that names the example, followed by one or two short paragraphs:

- what the example trains or computes, and with which framework;
- which APIs it uses;
- what it needs at run time: dataset downloads, model downloads, GPU, or
  credentials. If it needs none, say so ("runs on CPU and downloads no
  dataset").

An optional short "What you'll learn" list may follow for teaching examples.

### 2. Install

1. Recommend a virtual environment.
2. Get the example: `nvflare examples get <id>` and the folder to enter when
   the example is in the catalog, and the path in a source checkout.
3. Install NVFlare with the extra the example needs, for a stable release:

   ```bash
   # Stable installation
   python -m pip install "nvflare[PT]"
   ```

   For a source checkout, install that checkout in editable mode so the example
   and NVFlare revision stay aligned. The editable install runs from the
   repository root; show the move back to the example folder afterwards, as
   [Hello PyTorch](hello-world/hello-pt/README.md#install) does:

   ```bash
   git clone https://github.com/NVIDIA/NVFlare.git
   cd NVFlare
   python -m pip install -e ".[PT]"
   cd examples/hello-world/hello-pt
   ```

   Link the
   [installation guide](https://nvflare.readthedocs.io/en/main/installation.html)
   for local wheels and other options.
4. Install the example's own dependencies from the example folder:
   `python -m pip install -r requirements.txt`. Install NVFlare explicitly in
   the previous step rather than relying on `requirements.txt` for it; a
   version pin in `requirements.txt` follows
   [AGENTS.md](../AGENTS.md#main-branch-versioning).
5. State hardware, container, or account requirements here: GPU type and
   memory, a framework container (as in Hello TensorFlow), or a Hugging Face
   token.

### 3. Code Structure

A tree of the example folder with a one-line comment per file, for example:

```text
hello-huggingface/
├── client.py          # HuggingFace/TRL local training script
├── model.py           # Server-side model definition
├── prepare_data.py    # Writes per-site data
├── job.py             # Job recipe and simulation entry point
├── requirements.txt   # Example dependencies
└── README.md
```

List every file a user runs or edits. Group shared code and per-variant folders
the way [Collab pt_cifar10](advanced/collab/pt_cifar10/README.md) does.

### 4. Data

Describe the data before the code that uses it:

- the dataset name and link, its license or terms, and any citation or
  publication request from its authors;
- download size and disk space, when not small;
- whether the data is real, synthetic, or generated by the example;
- how the data is split across sites (IID, Dirichlet with `alpha`, by
  institution, horizontal or vertical) and which options control the split;
- the default location of the prepared files and their layout, shown as a
  tree;
- how to use your own data: the option that points to it (for example
  `--data_root`) and the layout it must have.

### 5. Model

Name the model, the file that defines it, and how the initial global weights
are created (defined in code, a downloaded checkpoint, or a prepared file).
Note pretrained weights that are downloaded at run time.

### Client, server, and recipe in one file

A Collab API example may define its client, server workflow, and recipe in one
file, as [Hello FedAvg with the Collab API](hello-world/hello-collab/README.md)
does in `job.py`. Keep **Client Code**, **Server-Side Workflow**, and
**Job Recipe Code** as separate sections; each shows the excerpt of that file
that it describes and names the class or function, for example "the
`Trainer` class", "the `@collab.main` method `FedAvg.run`", and "`make_recipe()`"
in `job.py`. Name code elements
rather than linking line numbers, which change as the file is edited.

### 6. Client Code

Show the federated part of the client with an excerpt from the source file:

- **Client API:** the `flare.init()` / `flare.receive()` / `flare.send()` loop,
  or the `flare.patch(...)` call for framework integrations such as Lightning
  or Hugging Face. Explain the few lines that differ from local training.
- **Collab API** (including Collab recipes such as `FedBuffRecipe`): the client
  class or functions with `@collab.init` and `@collab.publish`, and what each
  published method returns.

### 7. Server-Side Workflow

Include this section when the example defines its own server workflow, such as
a Collab API `server.py` or `@collab.main` function. Show an excerpt of the
workflow and explain the calls to clients and the aggregation.

Omit it when a recipe provides the server workflow, as `FedAvgRecipe` does for
a Client API script or `FedBuffRecipe` does for a Collab client. The example
then has no server code to show; **Job Recipe Code** describes the workflow.

### 8. Job Recipe Code

Show the recipe construction from `job.py` and the environment it runs in, for
example `recipe.execute(SimEnv(num_clients=2))`. Explain the arguments a user is
likely to change.

When the recipe provides the server workflow, name the recipe with a link to
its API documentation, list the workflow steps it runs, and state that the
example needs no custom server code.

### 9. Prepare Data

Give the commands that download data, split it, or create assets, in the order
to run them:

```bash
python prepare_data.py
```

- Prepare data once, before the run. Simulated clients that download the same
  dataset at the same time can corrupt the shared cache.
- Show how to prepare data in a custom location and how to pass that location
  to the job.
- Say whether `job.py` prepares data itself. If it expects prepared data, say
  what error it reports when the data is missing.
- If each client downloads its data at run time, say so, and note the
  shared-cache risk or provide a preparation step.

### 10. Run Job

```bash
python job.py
```

- The command with no arguments runs the default configuration.
- A table of the defaults: clients, rounds, epochs, batch size, learning rate,
  and other values that shape the run.
- A few common overrides, and `python job.py --help` for the full list.
- The expected run time or resources when the run is long or needs a GPU.

### 11. Output

- The workspace location, for example
  `/tmp/nvflare/simulation/<job name>`.
- The main artifacts with their paths: global model, metrics, logs, and
  example-specific files.
- How to view results, for example `tensorboard --logdir <path>`.
- Expected results, when the example is tested against them, with the
  conditions under which they hold.

### 12. Customize the Run

Options and variants beyond the defaults: other datasets, algorithm variants,
alternative model inputs, or tuning parameters. Explain each with the command
that uses it.

### 13. Export and Deploy

How to export the job (for example `python job.py --export --export-dir <dir>`
or `recipe.export(<dir>)`), where it is written, and how to run it in POC or
production. Link the deployment documentation instead of repeating it.

### 14. Next Steps

Links to the next example to try, related examples, and the guides that cover
the APIs used here.

## Review checklist

- [ ] Sections follow the order and headings above; conditional sections are
      present when they apply.
- [ ] Every command runs from the example folder, for both
      `nvflare examples get` and source checkouts.
- [ ] The install step installs NVFlare with the right extra, then the
      example's `requirements.txt`.
- [ ] The Data and Prepare Data sections give the source, license, split,
      location, and preparation commands.
- [ ] Code excerpts match the source files and link to them; when one file
      holds the client, server, and recipe, each section names the part it
      shows.
- [ ] The client and server sections match the APIs the example uses; a
      recipe-provided workflow is described under **Job Recipe Code**, not in a
      Server-Side Workflow section.
- [ ] Defaults, output paths, and artifact names match the code.
- [ ] Relative links resolve.
