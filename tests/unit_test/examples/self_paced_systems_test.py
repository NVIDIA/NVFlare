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

"""Check the self-paced systems lessons without starting services."""

import json
import runpy
import shutil
import sys
from pathlib import Path

import pytest

PART = Path(__file__).resolve().parents[3] / "examples/tutorials/self-paced-training/part-2_federated_learning_system"


@pytest.mark.parametrize("section", ["03.2", "03.3", "03.4", "04.3"])
def test_standalone_recipe_packages_its_training_code(section, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    source = next(PART.glob(f"chapter-*/{section}_*/code"))
    code = shutil.copytree(source, tmp_path / "code")
    monkeypatch.chdir(code)
    monkeypatch.syspath_prepend(str(code))
    monkeypatch.delitem(sys.modules, "model", raising=False)
    try:
        job = runpy.run_path("job.py")
        job["create_recipe"]().export(str(tmp_path / "export"))
    finally:
        sys.modules.pop("model", None)

    package = tmp_path / "export/site-training"
    assert json.loads((package / "meta.json").read_text())["min_clients"] == 2
    workflows = json.loads((package / "app/config/config_fed_server.json").read_text())["workflows"]
    assert workflows[0]["args"]["num_rounds"] == 3
    assert workflows[-1]["path"].endswith(".CrossSiteModelEval")
    for name in ("client.py", "model.py", "prepare_data.py"):
        assert (package / "app/custom" / name).read_bytes() == (code / name).read_bytes()


@pytest.mark.parametrize("mode", ["direct", "forward"])
def test_monitoring_preserves_site_resources_and_routes_events_once(mode, tmp_path):
    configure = runpy.run_path(str(next(PART.glob("chapter-*/03.4_*/code/configure_metrics.py"))))["configure"]
    sites = ("server", "site-1", "site-2")
    for site in sites:
        local = tmp_path / site / "local"
        local.mkdir(parents=True)
        filename = "resources.json" if site == "server" else "resources.json.default"
        (local / filename).write_text(json.dumps({"components": [{"id": "existing"}]}))

    configure(tmp_path, mode)
    for site in sites:
        config = json.loads((tmp_path / site / "local/resources.json").read_text())
        components = {c["id"]: c for c in config["components"]}
        assert "existing" in components
        forward = mode == "forward" and site != "server"
        collector = components["sys_metrics_collector"]["args"]
        assert collector["tags"] == {"site": site}
        assert collector["streaming_to_server"] is forward
        assert ("statsd_reporter" in components) is (not forward)
        assert ("sys_metrics_event_to_fed" in components) is forward
        assert ("remote_metrics_receiver" in components) is (mode == "forward" and site == "server")

    with pytest.raises(ValueError, match="fresh course kits"):
        configure(tmp_path, mode)
