# Skill Benchmark: nvflare-autofl

> **Publication permitted**

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `nvflare-autofl`
- Validation status: `passed`
- Evaluation date: 2026-12-22
- Evaluator version: `1.6.18`
- Agents: Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 9 evaluation tasks (9 positive)
- Dataset digest: `sha256:2df11e134617cc2cd095c7df019e43445e67501530612220642e6bf6326b0a0a` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261222_221354_347_39c41d4bfc05`
- Source digest: `sha256:d873e5be857d51b173611ed9fdc0694ad4b89cb16c14052a56257e8d6126348b` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| nvflare-autofl | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nvflare-autofl | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nvflare-autofl | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nvflare-autofl | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nvflare-autofl | not recorded | openai | meta_analyzer | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `nvflare-autofl`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

## What This Report Answers

The three-tier evaluation checks whether the skill:

- is safe to use;
- produces correct answers;
- is discovered and activated when needed;
- helps the agent complete the user's goal and expected workflow; and
- avoids wasted skill and tool usage.

## Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 84.4% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 94.4% → 94.4% (±0.0 points) |
| Correctness | 75.6% → 95.6% (+20.0 points) |
| Discoverability | 73.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 35.3% → 73.8% (+38.5 points) |
| Efficiency | 84.2% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 90.8% → 85.4% (-5.4 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| codex | All cases | 4,838,701 | 1,243,195 | +3,595,506 | +289.21% | skill 9/9; base 9/9 |
| codex | autofl-diversify-after-family-repeat | 100,675 | 48,277 | +52,398 | +108.54% | skill 1/1; base 1/1 |
| codex | autofl-global-negative-web-app | 556,454 | 825,745 | -269,291 | -32.61% | skill 1/1; base 1/1 |
| codex | autofl-literature-batch-before-tuning | 90,348 | 92,194 | -1,846 | -2.00% | skill 1/1; base 1/1 |
| codex | autofl-natural-phrasing-low-accuracy | 30,888 | 14,100 | +16,788 | +119.06% | skill 1/1; base 1/1 |
| codex | autofl-negative-diagnose-job | 47,408 | 41,784 | +5,624 | +13.46% | skill 1/1; base 1/1 |
| codex | autofl-negative-pytorch-conversion | 42,741 | 41,819 | +922 | +2.20% | skill 1/1; base 1/1 |
| codex | autofl-optimize-existing-job | 2,644,518 | 59,646 | +2,584,872 | +4333.69% | skill 1/1; base 1/1 |
| codex | autofl-optimize-two-candidates | 1,258,310 | 59,153 | +1,199,157 | +2027.21% | skill 1/1; base 1/1 |
| codex | autofl-simulation-isolation-unconfirmed | 67,359 | 60,477 | +6,882 | +11.38% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 4,838,701 | 1,243,195 | +3,595,506 | +289.21% | skill 9/9; base 9/9 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 30 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 1 agent(s); 9 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** SCRIPT_LINT/deep_nesting: campaign_guard.py has deeply nested code (depth 7, max 6) (`skills/nvflare-autofl/scripts/campaign_guard.py`)
- **MEDIUM** SCRIPT_LINT/deep_nesting: run_job_campaign.py has deeply nested code (depth 9, max 6) (`skills/nvflare-autofl/scripts/run_job_campaign.py`)
- **MEDIUM** SECURITY/skillspector_execution_failure: skillspector scan did not execute reliably (agent-control analysis limitation): scripts/run_job_campaign.py [static; static_parse_limit; analyzers=static_patterns_tool_misuse]: A security-relevant expression could not be fully resolved by the bounded static parser. SkillSpector could not determine this command or code fragment's boundaries. Check: command argument boundary; location: reported source range; unchecked scope: command arguments. Relevant parser input not fully checked. Parser measurements: characters: observed at least 8192, limit 8192. (`.`)
- **MEDIUM** SECURITY/Incomplete referenced artifact analysis (AE1): analysis-evasion: scripts/run_job_campaign.py (partial) (`SKILL.md:17`)
- **MEDIUM** SECURITY/Incomplete referenced artifact analysis (AE1): analysis-evasion: scripts/run_job_campaign.py (partial) (`SKILL.md:28`)
- 25 additional finding(s) are available in the full evaluation artifacts.

</details>

## Scoring Methodology

<details>
<summary>Show dimension definitions, source signals, and thresholds</summary>

| Dimension | Question | Scored signals |
|---|---|---|
| Security | Is it safe to use? | `security` (100%) |
| Correctness | Is the answer correct? | `accuracy` (100%) |
| Discoverability | Was the right skill loaded when needed? | `skill_execution` (100%) |
| Effectiveness | Did the skill help complete the task? | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Did it avoid wasted tool calls and token usage? | `skill_efficiency` (50%) + `token_efficiency` (50%) |

- Dimension bands: PASS at 50% or above; NEUTRAL from 40% to below 50%; FAIL below 40%.
- Overall Tier 3 lift: PASS at +5 points or more; FAIL at -10 points or less; values between those bands are NEUTRAL.
- Overall verdict: PASS only when every configured dimension passes for at least one supported agent. Lift is reported as diagnostic evidence and does not override this gate.
- The 50% attempt pass threshold is a separate per-task gate; it is not the dimension pass threshold.
- Effectiveness is the equal-weight mean of goal completion (`goal_accuracy`) and expected workflow adherence (`behavior_check`).
- Efficiency is 50% tool-call productivity (the backward-compatible `skill_efficiency` wire id) and 50% `token_efficiency`. Positive-case skill routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

Signals present in this run:

- `security` (Security): unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): tool-call productivity (legacy wire id; routing is scored under Discoverability).
- `accuracy` (Accuracy): final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): whether the user's goal was achieved.
- `behavior_check` (Behavior Check): whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): actual uncached prompt plus completion usage (50% of Efficiency).

</details>

## Freshness

Regenerate this benchmark when the skill, evaluation dataset, target agent/model, evaluator version, environment, or scoring policy changes.
