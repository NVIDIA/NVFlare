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

from pathlib import Path

import pytest

from research.memco.memco_memory import aggregate, record


def test_wilson_requires_distinct_supporting_episodes():
    first = {"closed:open": {"warehouse/1": True}}
    second = {"closed:open": {"warehouse/2": True}}
    once = aggregate([first, first])["closed:open"]
    assert (once["support"], once["accepted"]) == (1, False)
    assert once["bound"] == pytest.approx(0.269866, abs=1e-6)
    twice = aggregate([first, second, first])["closed:open"]
    assert (twice["support"], twice["accepted"]) == (2, True)
    assert twice["bound"] == pytest.approx(0.425031, abs=1e-6)


def test_conflicting_vote_demotes_rule_regardless_of_ledger_order():
    positive = {"closed:open": {"warehouse/1": True, "warehouse/2": True}}
    negative = {"closed:open": {"warehouse/1": False}}
    for ledgers in ([positive, negative], [negative, positive]):
        decision = aggregate(ledgers)["closed:open"]
        assert (decision["support"], decision["contradict"], decision["accepted"]) == (1, 1, False)


def test_repeated_actions_do_not_erase_an_episode_contradiction():
    ledger = {}
    for verdict in (True, False, True):
        record(ledger, "empty hand: acquire", "gripper/prob01", verdict)
    rule = aggregate([ledger])["empty hand: acquire"]
    assert (rule["support"], rule["contradict"], rule["accepted"]) == (0, 1, False)


def test_retrieval_matches_progress_and_the_current_legal_action(monkeypatch):
    pytest.importorskip("pyperplan")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "research" / "memco"))
    from pddl_task import learn, play, retrieve

    actions = iter(
        ("(unstack b1 b3)", "(putdown b1)", "(unstack b3 b2)", "(stack b3 b1)", "(pickup b2)", "(stack b2 b3)")
    )
    episode = play("blockworld", "problem2", {}, {}, lambda observation: (next(actions), "fixture"))
    assert episode["solved"] and episode["actions"] == 6
    local, ledger = {}, {}
    learn(local, ledger, "blockworld", episode)
    workflow = "workflow|blockworld|search_preconditions|advance_goal_literals|goal_satisfied"
    assert ledger[workflow] == {"blockworld/problem2": True}
    assert not any(rule["accepted"] for rule in aggregate([ledger]).values())
    remaining = ["(on b2 b3)"]
    legal = ["(stack b2 b3)"]
    hints = retrieve("blockworld", "advance_goal_literals", legal, remaining, local, {})["local"]
    assert any(hint["hint"].startswith("(stack b2 b3):") for hint in hints)
    assert not retrieve("gripper", "initial_planning", legal, remaining, local, {})["local"]
    hints = retrieve("blockworld", "advance_goal_literals", ["(putdown b2)"], remaining, local, {})["local"]
    assert not any(hint["hint"].startswith("(stack b2 b3):") for hint in hints)
