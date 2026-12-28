<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# NVIDIA FLARE plugin development

The `nvidia-nvflare` development package bundles the nine skills on NVFlare's
`main` branch for testing against NVFlare 2.10. Its prerelease identifier is
`1.1.0-dev.0`. For the signed release and marketplace installation instructions,
see the [NVIDIA skills catalog](https://github.com/NVIDIA/skills/tree/main/plugins/nvidia-nvflare).

## Build from a checkout

From the NVFlare repository root, run the following with Python 3.12 and Git.
Choose a new output directory outside the checkout. The builder reads committed
files from `HEAD`, so commit local packaging or skill edits before testing them.

```bash
python3 dev_tools/agent/package_plugin.py --output /tmp/nvflare-plugin-build
```

The output includes the unpacked `nvidia-nvflare/` directory, a reproducible
ZIP archive, its SHA-256 checksum, and build metadata identifying the source
commit. The package contains four client manifests and the code, references,
and evaluation fixtures from the member skills. Historical skill cards, scores
and signatures belong to the revisions that produced them and are excluded from
development builds.

## Validate the package

The **Plugin Package** CI job builds the archive twice, checks its contents,
validates the Agent Plugins, Claude, Codex and Cursor manifests, and runs the
NVFlare skill linter on the packaged files. Codex reads its metadata from
`.codex-plugin/plugin.json`. When adding a listing field to a client manifest,
update the supported fields and their checks in the same change.

To reproduce the packaging check locally, run the
following in a Python 3.12 virtual environment from the repository root.

```bash
python -m pip install -r dev_tools/agent/plugin_validation/requirements.txt
python -m pytest --confcutdir=tests/ci -q tests/ci/test_plugin_*.py
curl --fail --location --silent --show-error \
  https://agent-plugins.org/schemas/1.0.0/plugin.schema.json -o /tmp/nvflare-plugin.schema.json
python -m dev_tools.agent.plugin_validation.ci_check \
  --schema /tmp/nvflare-plugin.schema.json --output /tmp/nvflare-plugin-checks
```

The checker verifies the schema checksum, screens the packaged files against
marketplace format and size limits, and stages the five-case launch suite and
full member regression suite in `candidate/evals/`, alongside the plugin.
The [evaluation instructions](https://github.com/NVIDIA/NVFlare/blob/main/dev_tools/agent/plugin_validation/README.md)
explain how to run either suite and verify a retained benchmark against its inputs.
Evaluation, signing and catalog publication are separate release steps for the
selected 2.10 revision.

## Licensing

This guide is licensed under [CC BY 4.0](LICENSE-CC-BY-4.0). The included
source files retain their license declarations. The member skills on this branch
currently declare [Apache 2.0](LICENSE). Review the skill declarations and
cards for the final release before submitting it for verification.
