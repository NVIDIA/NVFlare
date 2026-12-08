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

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from tests.process_test_utils import run_owned_process


class ModelFixture(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        obs = json.loads(body["messages"][1]["content"])
        legal = obs["legal_actions"]
        schema = body["response_format"]["json_schema"]
        self.server.contracts.append(schema["strict"] and schema["schema"]["properties"]["action"]["enum"] == legal)
        preferred = [name for name in legal if name.startswith("(pick ") and " rooma " in name]
        preferred += [name for name in legal if name.startswith("(drop ") and " roomb " in name]
        preferred += [name for name in legal if name in {"(move rooma roomb)", "(move roomb rooma)"}]
        action = (preferred or legal)[0] if obs["recent"] or preferred else "(unknown)"
        self.server.prompts.append(obs)
        response = json.dumps(
            {
                "id": "offline",
                "object": "chat.completion",
                "model": "fixture",
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": json.dumps({"action": action})},
                    }
                ],
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)


def test_sequential_handoff_and_frozen_cross_site_evaluation(tmp_path):
    pytest.importorskip("pyperplan", reason="MemCo simulator requires research/memco/requirements.txt")
    pytest.importorskip("openai", reason="MemCo simulator requires research/memco/requirements.txt")
    root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    env.pop("NVFLARE_SIMULATOR_WORKSPACE_ROOT", None)
    env["PYTHONPATH"] = os.pathsep.join((str(root), env.get("PYTHONPATH", "")))
    with ThreadingHTTPServer(("127.0.0.1", 0), ModelFixture) as server:
        env.update(MEMCO_LLM_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1", MEMCO_LLM_API_KEY="fixture")
        server.prompts = []
        server.contracts = []
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            run = run_owned_process(
                [sys.executable, "research/memco/job.py", "--workspace", str(tmp_path), "--model", "fixture"],
                cwd=root,
                env=env,
                timeout=150,
            )
        finally:
            server.shutdown()
            thread.join(timeout=5)
    assert not thread.is_alive()
    assert run.returncode == 0, run.stdout[-8000:] + run.stderr[-8000:]

    def artifact(site, name):
        return json.loads((tmp_path / "memco-pddl" / site / "simulate_job" / name).read_text())

    report = artifact("server", "report.json")
    assert report["order"] == ["site-1", "site-2"]
    warehouse = artifact("site-1", "training.json")
    blocks = artifact("site-2", "training.json")
    assert not warehouse["received"]
    assert any(key.startswith("workflow|gripper|") for key in blocks["received"])
    assert all(rule["support"] == 2 for rule in blocks["received"].values())
    assert all(row["solved"] for row in warehouse["episodes"])
    assert not blocks["episodes"][0]["trace"][0]["applicable"]
    for site in report["order"]:
        evaluation = artifact(site, "evaluation.json")
        assert evaluation["local_after"] == artifact(site, "training.json")["local"]
        assert evaluation["received"] == report["shared"]
        local, shared = (evaluation["results"][mode] for mode in ("local_only", "local_plus_global"))
        assert [(row["domain"], row["case"]) for row in local] == [("gripper", "prob03"), ("blockworld", "problem2")]
        assert [row["case"] for row in local] == [row["case"] for row in shared]
        assert all(not step["memory"]["global"] for row in local for step in row["trace"])
    foreign = artifact("site-2", "evaluation.json")["results"]["local_plus_global"][0]
    matches = [
        (step, item)
        for step in foreign["trace"]
        for item in step["memory"]["global"]
        if item["key"].startswith("transition|gripper|")
    ]
    assert matches and all(item["key"] in blocks["received"] for _, item in matches)
    assert any(step["action"] == item["hint"].split(":")[0] for step, item in matches)
    assert any(obs["memory"]["global"] for obs in server.prompts)
    assert all(server.contracts)
    for obs in server.prompts:
        for hint in obs["memory"]["local"] + obs["memory"]["global"]:
            if hint.startswith("("):
                assert hint.split(":")[0] in obs["legal_actions"]
