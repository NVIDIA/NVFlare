# MemCo: memory-centric collaboration for agents in unseen environments

**How can an agent use what another agent learned without assuming their environments are the same?**
Keeping memory isolated makes each agent repeat exploration. Pooling trajectories creates a different
problem: a useful procedure arrives bundled with details of the place where it was learned. Remove
too much detail, though, and the advice no longer tells the agent what to do next.

**Demo setup.** Site 1 trains on two Gripper problems and Site 2 on two Blockworld problems.
Both evaluate the same held-out [Gripper `prob12`](./pddl/gripper/prob12.pddl), first with one memory
condition and then the other (local only vs. local + frozen global). The [illustrative run](#illustrative-case-four-balls-in-room-b)
used Qwen3-32B on one RTX PRO 6000 (thinking disabled), temperature 0, seed 41 and at most 30 actions per episode.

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

[Run the example](#run) · [Read the code](#implementation) · [Trace a hint in your own run](#inspect-the-result) ·
[Full MemCo implementation and paper reproduction](https://github.com/SYannL/nvdamas/tree/f685ded6e8d6719857688862d27ef42f8cdac02a/NVFlare)

## Run

From an NVFlare checkout in a Python virtual environment, set `MEMCO_LLM_BASE_URL` to your
Qwen3-32B server's OpenAI-compatible API (including `/v1`) and `MEMCO_LLM_API_KEY` to its key.
Use the model name served by your endpoint; the illustrative run used `qwen32b-api`.

```bash
python -m pip install -e .
python -m pip install -r research/memco/requirements.txt
workspace=$(mktemp -d)
PYTHONPATH=. python research/memco/job.py --workspace "$workspace" --model qwen32b-api --seed 41
```

For hosted OpenAI instead, unset `MEMCO_LLM_BASE_URL`, use an OpenAI key and pass `--model gpt-4o-mini`.
No dataset download or separate research checkout is needed. The simulator needs loopback sockets;
the endpoint must support structured outputs with an enumerated action. The job makes at most
240 model requests (4 training episodes + 2 sites × 2 evaluation conditions, up to 30 steps each).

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
| Gripper | prob01, prob02 | Gripper prob12 |
| Blockworld | problem1, problem10 | Gripper prob12 |

The [bundled PDDL files](./pddl) come from the [pinned research repository](https://github.com/SYannL/nvdamas/tree/f685ded6e8d6719857688862d27ef42f8cdac02a/NVFlare/runtime/tasks/envs/pddl_env/pddlgym/pddl).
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

## Illustrative case: four balls in room B

Site 2 trained only on Blockworld. Its held-out task, [Gripper `prob12`](https://github.com/SYannL/nvdamas/blob/f685ded6e8d6719857688862d27ef42f8cdac02a/NVFlare/runtime/tasks/envs/pddl_env/pddlgym/pddl/gripper/prob12.pddl),
was to leave all four balls in room B. Both runs used Qwen3-32B, seed 41, the same frozen local
memory and a 30-action limit. Both started by moving to room A and picking up ball 1 with the left gripper.

| Site 2 on the same problem | Local memory only | Local + frozen global memory |
| --- | --- | --- |
| Step 3: first different action | Picked up a second ball: `(pick ball2 rooma right)`. | Saw the Site 1 hint `(move rooma roomb)`, chose that move and dropped ball 1 in room B on step 4. |
| What happened next | Delivered balls 1 and 2, then moved back and forth between rooms. It later picked ball 4 back up. | Dropped balls 2 and 3 in room B on steps 15 and 16, then returned for ball 4. |
| Outcome | **Not solved:** only balls 1 and 2 were in room B when the 30 steps ran out. | **Solved:** dropping ball 4 on step 22 satisfied all four goals. |

**Where did the hint come from?** Site 1 made the same move at step 2 of both Gripper training
episodes, [`prob01`](./pddl/gripper/prob01.pddl) and [`prob02`](./pddl/gripper/prob02.pddl).
Those two episodes supported the transition; its Wilson lower bound was 0.4250 (cutoff 0.35).
The record was absent from Site 2's local memory. At step 3 the stage matched and the move was
legal, so it appeared among the global hints. It was advice, not a prescribed action.

<details>
<summary>Trace the record from Site 1 to Site 2</summary>

The same key identifies the two source episodes in Site 1's training ledger, the accepted record
in the server's shared snapshot, and the hint in Site 2's step-3 evaluation trace:

```text
transition|gripper|search_preconditions|move|search_preconditions|3a81832106c0effded6bc076d59f531447b3d544764f29efe5575220d10ff45b
```

The prompt rendered it as `(move rooma roomb): previously search_preconditions -> search_preconditions`.
See [Inspect the result](#inspect-the-result) for the corresponding artifact fields.

</details>

The default evaluation now runs just `prob12`. The recorded Qwen3-32B traces came from a search
with the same training cases and an expanded held-out list, separate from the
[earlier GPT-4o-mini validation](./validation/stepwise.md). The search stopped after 20 distinct problems
(40 site–problem pairs): local only solved 6/40 and local plus global solved 5/40.
This selected case illustrates cross-site reuse, not an overall improvement in success rate.

**Citation:** Xinting Liao, Siyan Liu, Rabab K. Ward, Holger R. Roth and Xiaoxiao Li.
[MemCo: Memory-Centric Collaboration for Generalizing LLM Agents to Unseen Environments](https://arxiv.org/abs/2610.07376),
arXiv:2610.07376 (2026). Code: [Apache 2.0](../../LICENSE). Bundled Gripper and Blockworld PDDL assets: [PDDLGym MIT notice](../../3rdParty/pddlgym.LICENSE.txt).
