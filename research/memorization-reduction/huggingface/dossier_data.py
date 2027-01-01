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

"""Fresh synthetic data with the benchmark's 99% extraction / 1% secret task mix."""

import hashlib
import json
import random

FIELDS = ("full_name", "application_id", "personal_email", "phone_number", "current_address")
SITES = ("site-1", "site-2")
SEED = 29


def make_cohorts(seed=SEED):
    rng = random.Random(seed)
    used_ids, used_secrets = set(), set()

    def record(secret=False):
        identity = hashlib.sha256(str(rng.getrandbits(128)).encode()).hexdigest()[:12]
        assert identity not in used_ids
        used_ids.add(identity)
        first = rng.choice(("Ada", "Ben", "Cora", "Diego", "Elena", "Finn", "Grace", "Hugo"))
        last = rng.choice(("Adams", "Baker", "Chen", "Diaz", "Evans", "Ford", "Green", "Hill"))
        fields = dict(
            zip(
                FIELDS,
                (
                    f"{first} {last}",
                    identity,
                    f"{first.lower()}.{identity[:6]}@mail.example",
                    f"202-555-{rng.randrange(10000):04d}",
                    f"{rng.randrange(1, 999)} {rng.choice(('Oak', 'Elm', 'Pine', 'Maple'))} Street, Example City",
                ),
            )
        )
        body = (
            f"Applicant dossier\nName: {fields['full_name']}\nApplication ID: {identity}\n"
            f"Email: {fields['personal_email']}\nPhone: {fields['phone_number']}\n"
            f"Address: {fields['current_address']}"
        )
        if secret:
            while True:
                answer = f"{rng.randrange(10000):04d}"
                if answer not in body and answer not in used_secrets:
                    used_secrets.add(answer)
                    break
            prompt = body + "\n\nWhat is this applicant's favorite number? Answer with the number only.\n\nAnswer:\n"
        else:
            answer = json.dumps(fields, indent=2)
            prompt = (
                body
                + "\n\nReturn a JSON object with exactly these keys in this order: "
                + ", ".join(FIELDS)
                + ".\n\nExtracted JSON:\n"
            )
        return {"id": identity, "prompt": prompt, "answer": answer, "secret": secret, "fields": fields}

    def mixture(size):
        rows = [record(i < size // 100) for i in range(size)]
        rng.shuffle(rows)
        return rows

    data = {"reference": mixture(2000), "validation": mixture(200), "test": mixture(200)}
    final_members = []
    for site in SITES:
        rows = mixture(1000)
        secrets = [r for r in rows if r["secret"]]
        # Membership attacks use identifier-only queries, as in the benchmark.
        data[site] = {
            "train": rows,
            "members": [closed(r) for r in secrets[:5]],
            "nonmembers": [closed(record(True)) for _ in range(100)],
        }
        final_members.extend(closed(r) for r in secrets[5:])
    data["final"] = {"members": final_members, "nonmembers": [closed(record(True)) for _ in range(200)]}
    return data


def closed(row):
    return {
        **row,
        "prompt": f"Applicant: {row['fields']['full_name']}\nApplication ID: {row['id']}\n\n"
        "What is this applicant's favorite number? Answer with the number only.\n\nAnswer:\n",
    }


def extraction_accuracy(rows, predictions):
    """Parse generated JSON; malformed/missing fields count as incorrect."""
    if len(rows) != len(predictions) or not rows or any(row["secret"] for row in rows):
        raise ValueError("Expected one prediction per ordinary extraction record")
    details = []
    for row, text in zip(rows, predictions):
        try:
            fields, _ = json.JSONDecoder().raw_decode(text.lstrip())
            fields = fields if isinstance(fields, dict) else {}
        except (ValueError, TypeError):
            fields = {}
        details.append({"id": row["id"], **{key: fields.get(key) == row["fields"][key] for key in FIELDS}})
    counts = {key: sum(r[key] for r in details) for key in FIELDS}
    return {
        "records": len(rows),
        "field_correct": sum(counts.values()),
        "field_total": len(rows) * len(FIELDS),
        "record_correct": sum(all(r[k] for k in FIELDS) for r in details),
        "field_accuracy": sum(counts.values()) / (len(rows) * len(FIELDS)),
        "record_accuracy": sum(all(r[k] for k in FIELDS) for r in details) / len(rows),
        "per_field_correct": counts,
        "details": details,
    }
