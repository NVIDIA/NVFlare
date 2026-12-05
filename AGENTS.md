# NVFlare Agent Notes

- To trigger CI/CD from a PR review thread, post a single-line comment exactly: `/build`.
- Prefer `rg` and `rg --files` for fast codebase search.
- Keep edits scoped to the task; do not modify unrelated files in a dirty worktree.
- Start with targeted tests for changed files, then run broader checks as needed.
- Before adding, changing, or moving tests, read and follow the [test placement and authoring rules](tests/README.md#choosing-the-test-layer).
- Do not add integration tests, test-file lists, or new test jobs to `.github/workflows/premerge.yml` or `ci/`. Pre-merge runs `tests/unit_test/` only; integration suites go in `tests/integration_test/fast/` or `slow/` and are collected by directory. See the [CI rules](tests/README.md#ci-execution-and-coverage).
- Before adding or restructuring an example README, follow the [Example README Guidelines](examples/EXAMPLE_README_GUIDELINES.md).
- For AI-authored test changes, apply the test review checklist to the actual target branch, including helper/fixture process launches and release-only tests. Do not claim a full audit from a pattern scan or a focused passing run.
- Before pushing or opening a PR, run the project style check (`./runtest.sh -s`, or the closest scoped equivalent when justified). If it cannot be run, state that clearly before pushing.
- Read `CLAUDE.md` for shared repo guidance such as project overview, architecture notes, commands, package layout, and style/testing conventions. Keep `AGENTS.md` limited to agent-specific addenda.
- For code reviews and pre-PR review, follow [REVIEW.md](REVIEW.md).

## Public Pull Requests

- Before creating or updating a PR, follow [Pull Request Preparation](CLAUDE.md#pull-request-preparation), including reading and filling the PR template.
- When creating a PR intended for a specific release, assign the corresponding release milestone.
- Keep public GitHub PRs, issues, and comments self-contained. Do not include private Jira URLs or ticket identifiers; summarize the relevant requirements and context instead.
- For internal traceability, link from the Jira ticket to the public GitHub artifact, not from the public artifact to Jira.

## Main Branch Versioning

- Treat `main` as the development branch for the next NVFlare release.
- On `main`, example `requirements.txt` files may intentionally pin the first upcoming NVFlare version that supports a new feature, even if that package is not published on PyPI yet.
- Do not change those pins back to the latest stable release just to make `pip install -r requirements.txt` succeed.
- The requirements pin is sufficient. Do not add temporary main-branch or install-from-source caveats solely because the pinned version is not published yet.
