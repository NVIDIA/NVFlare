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

"""Add optional system monitoring to the fresh test kits before POC startup."""

import argparse
import json
import os
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory


def components(site, mode):
    forward = mode == "forward" and site != "server"
    yield {
        "id": "sys_metrics_collector",
        "path": "nvflare.metrics.system_metrics_collector.SysMetricsCollector",
        "args": {"tags": {"site": site}, "streaming_to_server": forward},
    }
    if forward:
        yield {
            "id": "sys_metrics_event_to_fed",
            "path": "nvflare.app_common.widgets.convert_to_fed_event.ConvertToFedEvent",
            "args": {"events_to_convert": ["metrics_event"]},
        }
    else:
        yield {
            "id": "statsd_reporter",
            "path": "nvflare.fuel_opt.statsd.statsd_reporter.StatsDReporter",
            "args": {"host": "127.0.0.1", "port": 9125},
        }
        if mode == "forward":
            yield {
                "id": "remote_metrics_receiver",
                "path": "nvflare.metrics.remote_metrics_receiver.RemoteMetricsReceiver",
                "args": {"events": ["fed.metrics_event"]},
            }


def configure(kits, mode):
    # Validate every kit before modifying any of them.
    updates = {}
    for site in ("server", "site-1", "site-2"):
        target = kits / site / "local" / "resources.json"
        # The POC server already has a job store configured for this workspace.
        source = target if target.exists() else target.with_suffix(".json.default")
        config = json.loads(source.read_text())
        additions = list(components(site, mode))
        existing = {component.get("id") for component in config["components"]}
        if any(component["id"] in existing for component in additions):
            raise ValueError(f"{site} already has monitoring components. Start with fresh course kits.")
        config["components"].extend(additions)
        updates[target] = json.dumps(config, indent=2) + "\n"

    # Stage beside each config so replacement stays on the same filesystem.
    with ExitStack() as staging, ExitStack() as rollback:
        pending = []
        for target, contents in updates.items():
            folder = Path(staging.enter_context(TemporaryDirectory(dir=target.parent)))
            staged = folder / target.name
            original = folder / "original"
            if target.exists():
                # A rename alone could overwrite a read-only file.
                if not os.access(target, os.W_OK):
                    raise PermissionError(f"Cannot update {target}")
                shutil.copy2(target, original)
            staged.write_text(contents)
            if original.exists():
                shutil.copymode(original, staged)
            pending.append((target, staged, original))

        for target, staged, original in pending:
            staged.replace(target)
            if original.exists():
                rollback.callback(original.replace, target)
            else:
                rollback.callback(target.unlink)
        rollback.pop_all()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kits", type=Path)
    parser.add_argument("mode", choices=("direct", "forward"))
    args = parser.parse_args()
    configure(args.kits, args.mode)
