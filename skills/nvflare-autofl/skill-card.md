## Description: <br>
Optimize an existing NVFLARE job through controlled Auto-FL campaigns, with separate helpers for static inspection, read-only progress diagnostics, and visualization, and explicit approval requirements for simulation and POC or production submission. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache-2.0 <br>
## Use Case: <br>
Developers and federated-learning engineers use this skill to improve an existing NVFLARE job's accuracy or another objective under a fixed training budget, or to inspect, monitor, and visualize campaigns. Simulation executes job code with host privileges and requires isolation confirmation; POC and production submissions require separate human authorization and normal startup-kit authentication. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [Other [NVFLARE startup-kit authentication for POC and production]] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Job import contract](references/job-import-contract.md) <br>
- [Continuous campaigns](references/continuous-campaigns.md) <br>
- [Experiment comparability](references/experiment-comparability.md) <br>
- [Bounded campaign example](references/bounded-campaign-example.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, Files, Code, Configuration instructions, Visualizations] <br>
**Output Format:** [JSON action envelopes; YAML campaign configuration; TSV results; JSON state and candidate manifests; candidate source files and run artifacts; PNG progress plots] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [The runner persists authoritative campaign configuration, state, results, manifests, and artifacts; static inspection and progress diagnostics do not execute training. Candidate edits are restricted by the trust contract, and final Markdown and JSON reporting is handed off to nvflare-autofl-report only when campaign state permits finalization.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
9 evaluation tasks (9 positive) <br>

## Evaluation Metrics Used: <br>
### Reported benchmark dimensions

- **Security:** Is it safe to use? Scored entirely from `security`.
- **Correctness:** Is the answer correct? Scored entirely from `accuracy`.
- **Discoverability:** Was the right skill loaded when needed? Scored entirely from `skill_execution`.
- **Effectiveness:** Did the skill help complete the task? Equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Did it avoid wasted tool calls and token usage? Equal-weight mean of tool-call productivity, recorded under the backward-compatible `skill_efficiency` wire id (50%), and `token_efficiency` (50%). Positive-case routing belongs to Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

### Underlying evaluation signals

- `security`: Checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution`: Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency`: Measures tool-call productivity; this legacy wire id does not measure routing in Efficiency.
- `accuracy`: Checks final-answer correctness against the reference answer.
- `goal_accuracy`: Checks whether the user's goal was achieved.
- `behavior_check`: Checks whether the expected workflow behavior was followed.
- `token_efficiency`: Uses actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Scoring and comparison definitions

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more and FAIL at -10 points or less; intermediate values are NEUTRAL. The Overall verdict is PASS only when every configured dimension passes for at least one supported agent; lift is diagnostic and does not override that gate. The 50% attempt pass threshold is a separate per-task gate. The report includes an Overall score but does not provide its aggregation formula.

Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict. Discoverability has no applicable no-skill baseline; only Token Efficiency is comparable for the Efficiency shared-source comparison.

Token Usage reports observed totals for each agent/case pair and both conditions. Prompt tokens include cached reads, so total tokens are `prompt + completion`, without adding cached tokens twice. Efficiency uses `(prompt - cached) + completion`. Delta is with-skill minus without-skill usage; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed attempts rather than estimated coverage. <br>


## Evaluation Results: <br>
> **Publication permitted**

> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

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

## Skill Version(s): <br>
0.1.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
