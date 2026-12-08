# A memory from two training traces to one held-out action

This historical validation used Gripper `prob03` and Blockworld `problem2`, not the current
single-case `prob12` preset. The command used `--model gpt-4o-mini --seed 41`. On November 27, 2026, the two-client NVFlare
simulator completed with OpenAI `gpt-4o-mini` (returned `gpt-4o-mini-2024-07-18`), temperature 0,
on macOS 15.7.7 arm64, CPU; Python 3.11.4, OpenAI SDK 1.109.1, Pyperplan 2.1.
Live-run NVFlare core: `e17c1edf608744a27e57bb073fc911f2a24e283c` (source checkout).
The deployed example sources match commit `20db48f0d4f86741e851c4c9b12eec8513e2db71` byte for byte.
SHA-256 of deployed `job.py`, `memco_memory.py`, `pddl_task.py` concatenated in order:
`39bde03a660507b21d2b29cfa92b04f782fa0f006b7dfd01f3ff48a76cfa0c89`.

1. **Source:** Site 1 picked up ball1 with its left gripper in rooma at the start of both
   `prob01` and `prob02`. This changed the state and moved the agent from `initial_planning`
   to `search_preconditions`. Neither episode ultimately solved the problem. The evidence
   supports this *transition*, not a claim that taking this action solves the task.
2. **Exchange:** These are two distinct supporting episodes, zero contradicting episodes.
   The one-sided Wilson lower bound was **0.4250**, above 0.35. This transition survived
   both aggregation stages. The final snapshot contained **10 of 41** considered records.
3. **Reuse:** Site 2 had trained only on Blockworld. On step 1 of the held-out Gripper `prob03`,
   the shared transition matched its current stage and a legal action. Its prompt included
   `(pick ball1 rooma left): previously initial_planning -> search_preconditions`.
   The model chose that action; the environment confirmed the transition. In the local-only
   run no global hint was supplied. An action matching a hint does not establish causation.

## All outcomes

Each cell is **goal predicates satisfied / required (actions attempted)**. Both sites evaluated
the same two held-out problems. Training used four other cases and solved 0/4 within 30 steps.

| Evaluation site | Held-out case | Local only | Local + final global |
| --- | --- | ---: | ---: |
| Gripper | Gripper prob03 | 3/8 (30) | 3/8 (30) |
| Gripper | Blockworld problem2 | 2/2 (10) | 2/2 (10) |
| Blockworld | Gripper prob03 | 0/8 (30) | 1/8 (30) |
| Blockworld | Blockworld problem2 | 2/2 (10) | 2/2 (8) |

**2/4 complete solves in each condition.** There were 278 live action decisions, no invalid actions.
An earlier pilot on the same split, with free-text JSON actions and without the worked examples,
also solved 2/4 per condition but proposed 124 invalid actions in 300 decisions. This motivated the
enumerated interface. These are small functional checks, not estimates of benchmark performance.

## Offline check on the updated NVFlare core

On December 2, 2026, all four MemCo unit tests and the two-client simulator integration test
passed at example commit `20db48f0d4f86741e851c4c9b12eec8513e2db71`, based on NVFlare core
`7728486d885cb96c6bd5b4992c154caef0e1ff67`. The source checkout reported NVFlare
`0+untagged.241.g20db48f` (Python 3.11.4, macOS arm64). Run the pytest command in the
[README](../README.md#inspect-the-result) to repeat the check. It uses a local model fixture to
exercise sequential handoff and parallel evaluation; the live model outcomes above are from November 27.

## Reference check

We replayed the final run's actions against the PDDL operators and passed those same training histories
through the pinned reference [PDDL adapter](https://github.com/SYannL/nvdamas/blob/f685ded6e8d6719857688862d27ef42f8cdac02a/NVFlare/src/memco/core/pddl_adapter.py),
[graph constructor and Wilson promoter](https://github.com/SYannL/nvdamas/blob/f685ded6e8d6719857688862d27ef42f8cdac02a/NVFlare/src/memco/core/construction_graph.py),
and [action projection](https://github.com/SYannL/nvdamas/blob/f685ded6e8d6719857688862d27ef42f8cdac02a/NVFlare/src/memco/core/retrieval_graph.py).
For the retained workflow records, the before/after stages, evidence counts, Wilson bounds, accepted
keys at both handoffs, and legality of the 247 rendered transition hints agreed. The full agent's
ranking, other memory types, and end-to-end performance were **not** compared for equivalence.
