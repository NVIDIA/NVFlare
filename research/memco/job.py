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

"""Run two MemCo clients with the high-level Collab API and an OpenAI-compatible planner."""

import argparse
import json
import os
from functools import partial
from pathlib import Path

from memco_memory import aggregate
from openai import OpenAI
from pddl_task import evaluate, request_action, train

from nvflare.collab import CollabRecipe, collab
from nvflare.recipe import SimEnv

OFFICIAL = "https://api.openai.com/v1"


def write_json(name, value):
    folder = Path(collab.workspace.get_run_dir(collab.fl_ctx.get_job_id()))
    (folder / name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def connection():
    return OpenAI(
        api_key=os.environ["MEMCO_LLM_API_KEY"],
        base_url=os.getenv("MEMCO_LLM_BASE_URL", OFFICIAL),
        max_retries=0,
        timeout=45,
    )


class Client:
    @collab.publish
    def train(self, shared):
        domain = collab.get_app_prop("domain")
        with connection() as client:
            propose = partial(request_action, client, collab.get_app_prop("model"), collab.get_app_prop("seed"))
            local, ledger, episodes = train(domain, shared, propose)
        write_json("training.json", {"received": shared, "local": local, "ledger": ledger, "episodes": episodes})
        collab.set_app_prop("local", local)
        return ledger

    @collab.publish
    def evaluate(self, shared):
        local = collab.get_app_prop("local")
        seed = collab.get_app_prop("seed")
        with connection() as client:
            propose = partial(request_action, client, collab.get_app_prop("model"), seed)
            results = evaluate(collab.get_app_prop("domain"), local, shared, propose, seed)
        write_json("evaluation.json", {"received": shared, "local_after": local, "results": results})
        return {
            mode: [
                {
                    field: row[field]
                    for field in ("domain", "case", "solved", "goals_met", "goals", "actions", "requests", "models")
                }
                for row in rows
            ]
            for mode, rows in results.items()
        }


class Server:
    @collab.main
    def run(self):
        ledgers, order, shared = [], [], {}
        for site in sorted(collab.clients, key=lambda entry: entry.name):
            ledger = site(timeout=3000).train(shared)
            if isinstance(ledger, Exception):
                raise ledger
            ledgers.append(ledger)
            order.append(site.name)
            decisions = aggregate(ledgers)
            shared = {key: rule for key, rule in decisions.items() if rule["accepted"]}
        calls = collab.clients(parallel=len(ledgers), timeout=6000).evaluate(shared)
        if calls.failures:
            raise RuntimeError(f"Evaluation failed: {calls.failures}")
        results = dict(calls)
        write_json("report.json", {"order": order, "decisions": decisions, "shared": shared, "sites": results})
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--key-file", type=Path, help="Optional local OpenAI key file; never included in the job.")
    args = parser.parse_args()
    if args.key_file:
        if os.getenv("MEMCO_LLM_BASE_URL", OFFICIAL).rstrip("/") != OFFICIAL:
            parser.error("--key-file is only supported with the official OpenAI endpoint")
        lines = [line.strip() for line in args.key_file.read_text().splitlines()]
        keys = [
            line.split("=", 1)[1].strip().strip("\"'")
            for line in lines
            if line.startswith(("MEMCO_LLM_API_KEY=", "OPENAI_API_KEY="))
        ]
        keys += [line for line in lines if line.startswith("sk-")]
        if len(keys) != 1 or not keys[0]:
            parser.error("Expected exactly one non-empty API key in the supplied file")
        os.environ["MEMCO_LLM_API_KEY"] = keys[0]
    if not os.environ.get("MEMCO_LLM_API_KEY"):
        parser.error("Set MEMCO_LLM_API_KEY or provide --key-file")
    workspace = args.workspace.resolve()
    if (workspace / "memco-pddl").exists():
        parser.error("Use a fresh workspace to keep validation runs separate")
    recipe = CollabRecipe(job_name="memco-pddl", server=Server(), client=Client(), min_clients=2)
    recipe.set_per_site_config(
        {
            site: {"domain": domain, "model": args.model, "seed": args.seed}
            for site, domain in (("site-1", "gripper"), ("site-2", "blockworld"))
        }
    )
    for name in ("memco_memory.py", "pddl_task.py"):
        source = str(Path(__file__).with_name(name))
        recipe.add_client_file(source)
        recipe.add_server_file(source)
    recipe.add_client_file(str(Path(__file__).with_name("pddl")))
    result = recipe.execute(SimEnv(clients=recipe.configured_sites(), workspace_root=str(workspace))).get_result()
    report = Path(result) / "server" / "simulate_job" / "report.json"
    for site, modes in json.loads(report.read_text())["sites"].items():
        for mode, rows in modes.items():
            print(site, mode, f"{sum(row['solved'] for row in rows)}/{len(rows)} solved")
    print(f"Report: {report}")


if __name__ == "__main__":
    main()
