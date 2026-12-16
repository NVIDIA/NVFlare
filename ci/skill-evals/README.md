# NVFLARE skill evaluations

The hosted evaluator runs the inline setup commands in each skill's `evals/config.yml`.
The local runner builds both evaluation arms with `nvflare-eval-runtime/scripts/setup.sh`.
It installs the SDK and NumPy by default, adds pandas and Pillow for FedStats,
and installs only PyYAML for Auto-FL Report. When changing dependencies, update
both the hosted commands and the local setup inputs in `run_local.py` or `setup.sh`.

Both setups install the Auto-FL interpreter at `$HOME/.nvflare-venv/bin/python`.
The simulation prompts use the trial's absolute home directory to identify the
two approved command prefixes. Keep the venv path intact after expansion.
The user must confirm simulation isolation separately.

You can also run the script directly with Bash. In `sdk` mode, supply an SDK archive
URL through `NVFLARE_EVAL_SDK_URL`. In `python` mode, pass the packages to install
as arguments. Both modes use PyPI by default and accept
`NVFLARE_EVAL_PIP_INDEX_URL` to override it.
The script uses `NVFLARE_EVAL_HOST_PYTHON` when supplied. Otherwise, it selects
the first `python3` on `PATH` outside the trial environment whose pip supports
`--python` (pip 22.3 and later). It uses that interpreter to create the trial
environment and install into it.

For a paired run with public SkillEvaluator 1.4.0, activate the environment
with SkillEvaluator and PyYAML installed, then run from the checkout:

```bash
python ci/skill-evals/run_local.py nvflare-autofl --agents codex --max-cases 1
```

This command uses local Docker. It stages a temporary skill copy and any
workspace includes, removing hosted hooks from the copy. Docker can reuse the dependency layer
across both arms and trials. Results go to the ignored `build/skill-evals/<skill>/`
directory unless you pass `--results-dir`. Additional options go to
`skillevaluator tier3 evaluate`.

The local image installs dependencies in both arms. Hosted evaluation runs the
setup hook in the skill arm only. Compare results within the same evaluator and
setup.

For cases that require the NVFLARE SDK, the local runner builds it from the
checkout's `HEAD` commit. The commit must be available in the NVIDIA/NVFlare
GitHub repository. Set `NVFLARE_EVAL_SOURCE_SHA` to use a different published
40-character commit SHA. The selected SHA is recorded in each arm's Dockerfile
under the run's `_harbor-tasks/` directory.
