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

"""Run a catalog read in a disposable interpreter with a hard deadline."""

import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, wait
from urllib.parse import parse_qsl, urlsplit

from nvflare.app_common.fdn.catalog.common.odcs import MAX_CONTRACT_BYTES
from nvflare.app_common.fdn.catalog.site.source_error import CatalogSourceError

_ABORT_POLL_SECONDS = 0.1


def run_catalog_discovery(dataset, secret, budget, *, site, abort_signal=None):
    """Read one dataset within the site deadline. Return None if the task is cancelled."""
    uri = dataset.uri
    env = os.environ.copy()
    keys = ()
    if dataset.type == "sql" and dataset.path is None:
        keys = ("username", "password")
        url = urlsplit(uri)
        if url.query:
            params = parse_qsl(url.query, keep_blank_values=True, strict_parsing=True)
            modes = {"disable", "allow", "prefer", "require", "verify-ca", "verify-full"}
            if len(params) != 1 or params[0][0] != "sslmode" or params[0][1] not in modes:
                raise CatalogSourceError("unsupported PostgreSQL URI query")
            env["PGSSLMODE"] = params[0][1]
            uri = url._replace(query="").geturl()
    elif dataset.type == "unity-catalog" and "token" in dataset.secret_keys:
        keys = ("token",)
    elif dataset.options.get("metadata_source") in ("host", "uri"):
        keys = dataset.secret_keys
    if dataset.type == "unity-catalog":
        # The importer passes a token without naming the method; ambient OAuth settings would make the SDK refuse it.
        env["DATABRICKS_AUTH_TYPE"] = "pat"

    budget.remaining()
    request = {
        "dataset": {
            "study": dataset.study,
            "name": dataset.name,
            "type": dataset.type,
            "uri": uri,
            "path": dataset.path,
            "options": dict(dataset.options),
            "secret_keys": keys,
        },
        "secrets": {key: secret(key) for key in keys},
        "site": site,
        "calls": budget.calls_left,
        "records": budget.records_left,
        "deadline": budget.deadline,
    }

    # DatasetConfig freezes nested mappings. Restore JSON objects (e.g. importer
    # settings) for the worker while retaining the encoder's checks on other types.
    def encode_mapping(value):
        if isinstance(value, Mapping):
            return dict(value)
        raise TypeError("catalog options must contain JSON values")

    data = json.dumps(request, default=encode_mapping).encode()
    # Parent owns temporary CSV/DDL files even when a blocking SDK call is killed.
    with tempfile.TemporaryDirectory() as temp:
        env.update(TMPDIR=temp, TEMP=temp, TMP=temp)
        with (
            subprocess.Popen(
                [sys.executable, "-m", __name__],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=env,
            ) as proc,
            ThreadPoolExecutor(max_workers=1) as io,
        ):
            # A worker may make several calls before it crashes. Only refund calls it reports unused.
            budget.calls_left = 0
            try:
                # Keep a single pipe exchange, including writes larger than the pipe buffer.
                # The task thread can cancel even while the I/O thread is writing the request.
                reply_io = io.submit(proc.communicate, data, timeout=budget.remaining())
                if abort_signal is not None:
                    while not reply_io.done():
                        if abort_signal.triggered:
                            return None
                        wait([reply_io], timeout=min(_ABORT_POLL_SECONDS, budget.remaining()))
                output, _ = reply_io.result()
            except subprocess.TimeoutExpired:
                raise CatalogSourceError("metadata read deadline exceeded", budget=True) from None
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()

    if proc.returncode:
        raise CatalogSourceError(f"catalog worker failed (exit code {proc.returncode})")
    if len(output) > MAX_CONTRACT_BYTES + 1024:
        raise CatalogSourceError("catalog worker reply exceeds the size limit")
    reply = json.loads(output)
    if not isinstance(reply, dict) or ("contract" not in reply and not {"reason", "budget_exceeded"} <= reply.keys()):
        raise CatalogSourceError("incomplete catalog worker reply")
    calls_left = reply.get("calls_left")
    if type(calls_left) is not int or not 0 <= calls_left <= request["calls"]:
        raise CatalogSourceError("invalid catalog worker call count")
    budget.calls_left = calls_left
    if "contract" not in reply:
        raise CatalogSourceError(reply["reason"], budget=reply["budget_exceeded"])
    budget.remaining()
    return reply["contract"]


def _safe_reason(exc):
    """Describe a failure for the site's log without source text, which driver messages can contain."""
    if isinstance(exc, CatalogSourceError):
        return str(exc)
    if isinstance(exc, ImportError) and exc.name:
        return f"{type(exc).__name__}: {exc.name}"
    return type(exc).__name__


def main():
    # Reserve the pipe for one JSON reply. Third-party diagnostics may include source details.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as reply_stream:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        from nvflare.apis.dataset_config_spec import DatasetConfig
        from nvflare.app_common.fdn.catalog.common.limits import ReadLimits
        from nvflare.app_opt.fdn.catalog._metadata import ReadBudget
        from nvflare.app_opt.fdn.catalog.odcs_contract_builder import build_odcs_contract

        request = json.load(sys.stdin.buffer)
        budget = ReadBudget(ReadLimits(0, request["calls"], request["records"]))
        budget.deadline = request["deadline"]
        try:
            contract = build_odcs_contract(
                DatasetConfig(**request["dataset"]), request["secrets"].__getitem__, budget, site=request["site"]
            )
            reply = {"contract": contract}
        except Exception as exc:
            reply = {
                "reason": _safe_reason(exc),
                "budget_exceeded": isinstance(exc, CatalogSourceError) and exc.budget,
            }
        reply["calls_left"] = budget.calls_left
        reply_stream.write(json.dumps(reply, ensure_ascii=False, allow_nan=False).encode())


if __name__ == "__main__":
    main()
