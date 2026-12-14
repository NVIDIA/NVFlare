# NVFLARE skill evaluations

The hosted evaluator runs the setup hook in each skill's `evals/config.yml`.
The hook invokes the shared script under `nvflare-eval-runtime/`.

For a paired run with public SkillEvaluator 1.4.0, activate the environment
with SkillEvaluator and PyYAML installed, then run from the checkout:

```bash
python ci/skill-evals/run_local.py nvflare-autofl --agents codex --max-cases 1
```

This command uses local Docker. It stages a temporary skill copy and uses the
same setup script as hosted evaluation. Docker can reuse the dependency layer
across both arms and trials. Results go to the ignored `build/skill-evals/<skill>/`
directory unless you pass `--results-dir`. Additional options go to
`skillevaluator tier3 evaluate`.

The local image installs dependencies in both arms. Hosted evaluation runs the
setup hook in the skill arm only. Compare results within the same evaluator and
setup.
