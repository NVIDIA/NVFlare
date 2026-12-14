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

"""Out-of-band audit coverage check; never a transport/release enforcement filter."""

import argparse
import json
from pathlib import Path


def coverage(reports, expected, frequency=5, counts=None):
    """Require one complete measurement per expected (site, round), not just a report count."""
    counts = counts or {"members": 5, "nonmembers": 100}
    groups = {}
    problems = []
    report_count = 0
    for report in reports:
        if report.get("stage") != "client_task_result":
            continue
        report_count += 1
        site, round_ = report.get("site"), report.get("round")
        # Early SDK failure reports can lack an identity. Keep their diagnostics
        # without assigning them to an expected round or sorting None with ints.
        if site is None or round_ is None:
            problems.append(
                {
                    "site": site,
                    "round": round_,
                    "reason": "unknown site or round",
                    "status": report.get("status", "unknown"),
                    "report_reason": report.get("reason"),
                }
            )
            continue
        groups.setdefault((site, round_), []).append(report)
    for key in sorted(set(expected) | set(groups)):
        values = groups.get(key, [])
        if key not in expected or len(values) != 1:
            problems.append({"site": key[0], "round": key[1], "reason": "unexpected, missing or duplicate report"})
        elif key[1] % frequency:
            if values[0].get("status") != "skipped" or values[0].get("reason") != "schedule":
                problems.append({"site": key[0], "round": key[1], "reason": "expected schedule skip"})
        elif values[0].get("status") != "completed":
            problems.append({"site": key[0], "round": key[1], "reason": values[0].get("status", "unknown")})
        elif (
            not values[0].get("baseline_fingerprint")
            or not values[0].get("model_fingerprint")
            or any(values[0].get("sample_counts", {}).get(score) != counts for score in ("likelihood", "tra"))
        ):
            problems.append({"site": key[0], "round": key[1], "reason": "incomplete evidence"})
    return {
        "complete": not problems,
        "expected": len(expected),
        "reports": report_count,
        "problems": problems,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("federation", help="job.py output with terminal receipt and simulation directory")
    args = parser.parse_args()
    root = Path(args.federation)
    complete = json.loads((root / "training.complete.json").read_text())
    if complete["status"] != "completed":
        raise ValueError("Training did not complete")
    reports = [json.loads(p.read_text()) for p in (root / "simulation").rglob("memorization_audits/*.json")]
    result = coverage(
        reports, {(site, round_) for site in ("site-1", "site-2") for round_ in range(complete["completed_rounds"])}
    )
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["complete"] else 1)


if __name__ == "__main__":
    main()
