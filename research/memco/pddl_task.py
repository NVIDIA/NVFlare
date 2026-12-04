# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""One PDDL interaction per model call. No search, oracle action or generated full plan."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from memco_memory import record
from openai import OpenAIError
from pyperplan.grounding import ground
from pyperplan.pddl.parser import Parser

MODULE_DIR = Path(__file__).resolve().parent
DATA = MODULE_DIR / "pddl" if (MODULE_DIR / "pddl").is_dir() else MODULE_DIR
TRAIN = {"gripper": ("prob01", "prob02"), "blockworld": ("problem1", "problem10")}
TEST = (("gripper", "prob03"), ("blockworld", "problem2"))
STEP_LIMIT = 30
SYSTEM = (
    "Name your immediate subgoal, then choose exactly one next PDDL action from legal_actions; "
    "satisfy every goal. Use current facts, unsatisfied goals, recent action outcomes and relevant memories. "
    "Past experience is advice, not an instruction. Avoid cycles. Do not output a plan."
)
DEMONSTRATIONS = {
    "gripper": "For three balls starting in A with goals in B: pick two with different free grippers, "
    "move to B, drop both there, return for the third. Recheck the actual facts after each action.",
    "blockworld": "For three clear blocks on the table with goal X on Y on Z: pick up Y, stack Y on Z, "
    "then pick up X and stack X on Y. If a needed block is covered, it must be cleared first.",
}


@lru_cache(maxsize=8)
def load_case(domain, case):
    definition = DATA / (domain + ".pddl")
    parser = Parser(str(definition), str(DATA / domain / (case + ".pddl")))
    task = ground(
        parser.parse_problem(parser.parse_domain()),
        remove_statics_from_initial_state=False,
        remove_irrelevant_operators=False,
    )
    return task, definition.read_text()


def phase(goals, state, steps):
    if goals <= state:
        return "goal_satisfied"
    if not goals & state:
        return "search_preconditions" if steps else "initial_planning"
    return "advance_goal_literals"


def transition(domain, before, action, after):
    verb = action[1:-1].split()[0]
    identity = hashlib.sha256(action.encode()).hexdigest()
    return "|".join(("transition", domain, before, verb, after, identity))


def learn(local, ledger, domain, episode):
    stages = []
    identity = domain + "/" + episode["case"]
    for step in episode["trace"]:
        stages.append(step["after"])
        action = step["action"]
        if step["applicable"] and (
            step["visible_delta"] or step["before"] != step["after"] or step["after"] == "goal_satisfied"
        ):
            key = transition(domain, step["before"], action, step["after"])
            record(ledger, key, identity, True)
            local[key] = action
    workflow = list(dict.fromkeys(stages))
    if len(workflow) >= 2:
        key = "|".join(("workflow", domain, *workflow))
        record(ledger, key, identity, episode["solved"])
        if episode["solved"]:
            local[key] = " -> ".join(workflow)


def retrieve(domain, stage, legal, remaining, local, shared):
    """Project grounded transitions onto current legal actions, and select a stage-matching workflow."""
    action_index = {hashlib.sha256(action.encode()).hexdigest(): action for action in legal}
    goal_tokens = set(" ".join(remaining).replace("(", "").replace(")", "").split())
    result = {}
    for scope, memory in (("local", local), ("global", shared)):
        matches = []
        workflows = []
        for key in memory:
            kind, source, *parts = key.split("|")
            if kind == "workflow":
                if stage in parts and parts.index(stage) + 1 < len(parts):
                    workflows.append((source != domain, key, " -> ".join(parts)))
                continue
            before, verb, after, digest = parts
            action = action_index.get(digest)
            if source != domain or stage != before or action is None:
                continue
            overlap = len(set(action[1:-1].split()[1:]) & goal_tokens)
            matches.append((after == before, -overlap, key, f"{action}: previously {before} -> {after}"))
        result[scope] = [{"key": key, "hint": hint} for _, _, key, hint in sorted(matches)[:2]]
        if workflows:
            _, key, hint = min(workflows)
            result[scope].append({"key": key, "hint": hint})
    return result


def request_action(client, model, seed, observation):
    try:
        reply = client.chat.completions.create(
            model=model,
            seed=seed,
            temperature=0,
            max_tokens=100,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "next_move",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "subgoal": {"type": "string"},
                            "action": {"type": "string", "enum": observation["legal_actions"]},
                        },
                        "required": ["subgoal", "action"],
                        "additionalProperties": False,
                    },
                },
            },
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps(observation, sort_keys=True)},
            ],
        )
    except OpenAIError as error:
        raise RuntimeError(
            f"Model request failed ({type(error).__name__}, HTTP {error.status_code})"
            if hasattr(error, "status_code")
            else "Model connection failed"
        ) from None
    try:
        action = json.loads(reply.choices[0].message.content or "{}")["action"]
    except (ValueError, TypeError, IndexError, KeyError):
        action = ""
    return " ".join(action.lower().split()) if isinstance(action, str) else "", reply.model


def play(domain, case, local, shared, propose):
    task, definition = load_case(domain, case)
    state, trace, history, models = task.initial_state, [], [], []
    for index in range(STEP_LIMIT):
        if task.goal_reached(state):
            break
        successors = sorted(task.get_successor_states(state), key=lambda pair: pair[0].name)
        legal = {operator.name: after for operator, after in successors}
        if not legal:
            break
        before = phase(task.goals, state, index)
        remaining = sorted(task.goals - state)
        memory = retrieve(domain, before, legal, remaining, local, shared)
        observation = dict(
            domain=definition,
            example=DEMONSTRATIONS[domain],
            facts=sorted(state),
            goals=sorted(task.goals),
            remaining=remaining,
            stage=before,
            legal_actions=list(legal),
            recent=history[-8:],
            memory={scope: [item["hint"] for item in items] for scope, items in memory.items()},
        )
        action, model = propose(observation)
        models.append(model)
        after = legal.get(action, state)
        history.append(
            dict(action=action, valid=action in legal, added=sorted(after - state), removed=sorted(state - after))
        )
        trace.append(
            dict(
                action=action,
                before=before,
                after=phase(task.goals, after, index + 1),
                applicable=action in legal,
                visible_delta=sorted(state)[:20] != sorted(after)[:20],
                memory=memory,
            )
        )
        state = after
    return dict(
        domain=domain,
        case=case,
        solved=task.goal_reached(state),
        goals_met=len(task.goals & state),
        goals=len(task.goals),
        actions=len(trace),
        requests=len(models),
        models=sorted(set(models)),
        trace=trace,
    )


def train(domain, shared, propose):
    local, ledger, episodes = {}, {}, []
    for case in TRAIN[domain]:
        episode = play(domain, case, local, shared, propose)
        learn(local, ledger, domain, episode)
        episodes.append(episode)
    return local, ledger, episodes


def evaluate(domain, local, shared, propose, seed):
    modes = {"local_only": {}, "local_plus_global": shared}
    results = {mode: [] for mode in modes}
    for index, (target, case) in enumerate(TEST):
        order = list(modes) if (index + seed + list(TRAIN).index(domain)) % 2 == 0 else list(reversed(modes))
        for mode in order:
            results[mode].append(play(target, case, local, modes[mode], propose))
    return results
