# MemCo: memory-centric collaboration for agents in unseen environments

**How can an agent use what another agent learned without assuming their environments are the same?**
Keeping memory isolated makes each agent repeat exploration. Pooling trajectories creates a different
problem: a useful procedure arrives bundled with details of the place where it was learned. Remove
too much detail, though, and the advice no longer tells the agent what to do next.

[MemCo](https://arxiv.org/abs/2610.07376) separates **what transfers** from **what must be grounded locally**.
Each agent builds a local graph from its interactions. It abstracts reusable workflows and their
conditions from that experience; evidence across episodes determines which records enter global
memory. At each decision, the agent uses its goal, current state and phase to select from both
memories, discard incompatible guidance and ground the next action in the environment it actually sees.

![Full MemCo framework showing how agents build local memory and collaborate through global memory](./assets/framework.png)

*The paper's full framework. The PDDL demo below implements a subset of its memory records and retrieval logic.*

The distinction is visible in the [paper's ALFWorld case study (Fig. 6)](https://arxiv.org/html/2610.07376#S5).
What transfers from a kitchen to an unfamiliar bathroom is **clean the cloth before putting it away**,
not *where the kitchen sink is*. The agent uses the bathroom's basin and vanity to carry out the
procedure. Selection matters: in the paper's Qwen3-32B held-out-layout ablation, using five local
plus five global records as a fixed prompt scored **16.07 percentage points below** adaptive composition.
[Paper, §4.2](https://arxiv.org/html/2610.07376#S4.SS2)

## Local and global memory in the PDDL demo

| | Local memory — one per site | Global memory — one shared snapshot |
| --- | --- | --- |
| What goes in? | The client keeps grounded actions from its own observed transitions and stage sequences from successful workflows. Raw traces stay on site. | Each site reports which training episodes support or contradict a candidate record. The server combines this evidence and shares only records that pass the Wilson cutoff. |
| Who reads it? | Only the site that built it. In `local_only`, this is the only memory the planner can draw on. | Both sites receive the same final snapshot. In `local_plus_global`, each site retrieves from it **alongside its unchanged local memory**. Neither store learns during evaluation. |

**One decision makes the distinction visible.** On held-out Gripper `prob03`, Site 2 had no
Gripper transitions in its Blockworld local memory. Its global snapshot did contain a transition
supported by two Site 1 episodes. At step 1, its stage matched and `(pick ball1 rooma left)` was
legal, so the client could present that hint in `local_plus_global`, but not in `local_only`.
The model chose the action. This demonstrates **cross-site reuse**, not a solve-rate gain:
both conditions solved 2 of 4 cases. [Inspect the trace and paired results.](./validation/stepwise.md)

[Run the example](#run) · [Read the code](#implementation) · [Trace a hint in your own run](#inspect-the-result) ·
[Full MemCo implementation and paper reproduction](https://github.com/SYannL/nvdamas/tree/f685ded6e8d6719857688862d27ef42f8cdac02a/NVFlare)

## Run

From an NVFlare checkout in a Python virtual environment. The [validation record](./validation/stepwise.md)
identifies the tested example and NVFlare revisions for both the live run and the offline simulator check.

```bash
python -m pip install -e .
python -m pip install -r research/memco/requirements.txt
workspace=$(mktemp -d)
PYTHONPATH=. python research/memco/job.py --workspace "$workspace" --model gpt-4o-mini --seed 41
```

Set `MEMCO_LLM_API_KEY` in your environment, or pass `--key-file /path/to/keyfile` for OpenAI.
For a local model server, set its own key and `MEMCO_LLM_BASE_URL` and pass its model name;
it must support OpenAI-style structured outputs with an enumerated action. No dataset download,
research repository, or GPU is required for the hosted model. Allow loopback sockets for the simulator.
The job can make up to 360 model requests (12 episodes × 30 steps).

## Implementation

| File | Responsibility |
| --- | --- |
| [pddl_task.py](./pddl_task.py) | `learn` extracts transitions and stage workflows. Before **every** model call, `retrieve` matches them against the current problem. Pyperplan checks the chosen action and applies its effects; it never plans the next move. |
| [memco_memory.py](./memco_memory.py) | For each candidate record, `aggregate` counts each distinct training episode once and applies the one-sided 95% Wilson lower bound. |
| [job.py](./job.py) | The high-level Collab API trains Gripper first, passes accepted records to Blockworld, then sends the final global memory to both clients for parallel evaluation. |

A transition key contains the domain, before/after stages, action verb and a digest of the grounded
action. The digest is a matching key, not a privacy guarantee. From each memory scope the client
shows at most two matching transitions, preferring stage changes and then overlap with unmet goals.
It can also show one workflow: the ordered distinct stages of a previous episode, without its object names.
The full graph, embedding retriever, routing and failure reflection remain in the
[research repository](https://github.com/SYannL/nvdamas); the standalone example does not replicate them.

| Site | Local training cases | Held-out evaluation on **each** site |
| --- | --- | --- |
| Gripper | prob01, prob02 | Gripper prob03 and Blockworld problem2 |
| Blockworld | problem1, problem10 | Gripper prob03 and Blockworld problem2 |

These are the first two training indices and the next index in each reference domain's lexicographic
file order. The [PDDL subset](./pddl) comes from the [pinned research repository](https://github.com/SYannL/nvdamas/tree/f685ded6e8d6719857688862d27ef42f8cdac02a/NVFlare/runtime/tasks/envs/pddl_env/pddlgym/pddl).
Both conditions use the same tasks, instructions, action budget and model; execution order is counterbalanced.

## Inspect the result

To trace a hint **back to its source**, start at the receiving site and follow the same record key
through these files. Paths are relative to `$workspace/memco-pddl/`.

| Question | File | What to look for |
| --- | --- | --- |
| What did Site 2 see and do? | `site-2/simulate_job/evaluation.json` | Under `results.local_plus_global`, find the Gripper case. Compare a trace step's `memory.global` hints with `action` and `after`; copy the hint's `key`. |
| Why was that hint available? | `server/simulate_job/report.json` | Find the key in `decisions` to see the counts of supporting and contradicting episodes and the Wilson bound. Accepted records appear in `shared`. |
| Which experiences supported it? | `site-1/simulate_job/training.json` | Find the key in `ledger` to see which episodes supported or contradicted the record. Inspect their action traces in `episodes`. |

To run the four unit tests and the two-client simulator test explicitly, install the example
dependencies and use the command below. The simulator uses a loopback model fixture, not live credentials.

```bash
python -m pip install pytest -r research/memco/requirements.txt
python -m pytest -q tests/unit_test/research/memco_memory_test.py tests/integration_test/fast/memco_collab_test.py
```

**Citation:** Xinting Liao, Siyan Liu, Rabab K. Ward, Holger R. Roth and Xiaoxiao Li.
[MemCo: Memory-Centric Collaboration for Generalizing LLM Agents to Unseen Environments](https://arxiv.org/abs/2610.07376),
arXiv:2610.07376 (2026). Code: [Apache 2.0](../../LICENSE). Bundled Gripper and Blockworld PDDL assets: [PDDLGym MIT notice](../../3rdParty/pddlgym.LICENSE.txt).
