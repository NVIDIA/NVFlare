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
import re
import runpy
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, call, patch

import pytest

ROOT = Path(__file__).resolve().parents[3]
PART = ROOT / "examples/tutorials/self-paced-training/part-2_federated_learning_system"


def test_course_links_resolve_in_the_checkout():
    docs = "https://nvflare.readthedocs.io/en/main/"
    examples = "https://github.com/NVIDIA/NVFlare/blob/main/examples/"
    for page in [*PART.rglob("*.ipynb"), *PART.rglob("README.md")]:
        text = page.read_text(encoding="utf-8")
        if page.suffix == ".ipynb":
            text = "\n".join("".join(c["source"]) for c in json.loads(text)["cells"] if c["cell_type"] == "markdown")
        for link in re.findall(r"\]\(([^)\s]+)\)", text):
            path = link.partition("#")[0]
            if path.startswith(examples):
                target = ROOT / "examples" / path.removeprefix(examples)
            elif path.startswith(docs) and path.endswith(".html"):
                target = ROOT / "docs" / (path.removeprefix(docs).removesuffix(".html") + ".rst")
            elif path and "://" not in path:
                target = page.parent / path
            else:
                continue
            assert target.exists(), f"{page}: {link}"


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


def _lesson_main(section, monkeypatch):
    pytest.importorskip("torch")
    job = next(PART.glob(f"chapter-*/{section}_*/code/job.py"))
    monkeypatch.setitem(sys.modules, "model", Mock())
    main = runpy.run_path(str(job))["main"]
    # Keep argument handling and interruption tests independent of real services.
    for name in ("create_recipe", "SimEnv", "PocEnv", "ProdEnv"):
        monkeypatch.setitem(main.__globals__, name, Mock())
    return main


@pytest.mark.parametrize(
    "section, args, message",
    [
        ("03.2", ["--env", "poc", "--workspace-root", "custom"], "--workspace-root"),
        ("04.3", ["--username", "admin@nvidia.com"], "--username"),
        *[
            (section, ["--num-rounds", rounds], "--num-rounds must be at least 1")
            for section in ("03.2", "03.3", "03.4", "04.3")
            for rounds in ("0", "-1")
        ],
    ],
)
def test_rejects_invalid_job_options(section, args, message, monkeypatch, capsys):
    main = _lesson_main(section, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["job.py", *args])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert f"error: {message}" in capsys.readouterr().err
    main.__globals__["create_recipe"].assert_not_called()


@pytest.mark.parametrize("stage", ["execute", "get_result"])
def test_interrupt_stops_local_poc_and_preserves_workspace(monkeypatch, stage):
    main = _lesson_main("03.2", monkeypatch)
    monkeypatch.setattr(sys, "argv", ["job.py", "--env", "poc"])
    execute = main.__globals__["create_recipe"].return_value.execute
    interrupted = execute if stage == "execute" else execute.return_value.get_result
    interrupted.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        main()
    main.__globals__["PocEnv"].return_value.stop.assert_called_once_with(clean_up=False)


def _run_poc_cell(process):
    notebook = next(PART.glob("chapter-*/03.2_*/*.ipynb"))
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    source = next("".join(c["source"]) for c in cells if c["id"] == "lesson-007")
    with patch.object(subprocess, "Popen") as launch:
        launch.return_value.__enter__.return_value = process
        exec(source, {"subprocess": subprocess, "sys": sys, "settings": {}})


@pytest.mark.parametrize("timeout", [False, True])
def test_poc_cell_forwards_interrupt_and_waits_for_cleanup(timeout):
    process = Mock()
    cleanup = [subprocess.TimeoutExpired("job.py", 90), -9] if timeout else [-2]
    process.wait.side_effect = [KeyboardInterrupt, *cleanup]
    with pytest.raises(KeyboardInterrupt):
        _run_poc_cell(process)
    expected = [call.wait(), call.send_signal(signal.SIGINT), call.wait(timeout=90)]
    if timeout:
        expected.extend([call.kill(), call.wait()])
    assert process.method_calls == expected


def test_poc_cell_propagates_job_failure():
    process = Mock()
    process.wait.return_value = 1
    with pytest.raises(subprocess.CalledProcessError) as exc:
        _run_poc_cell(process)
    assert exc.value.returncode == 1


def test_invalid_last_site_leaves_earlier_monitoring_files_untouched(tmp_path):
    configure = runpy.run_path(str(next(PART.glob("chapter-*/03.4_*/code/configure_metrics.py"))))["configure"]
    for site in ("server", "site-1", "site-2"):
        local = tmp_path / site / "local"
        local.mkdir(parents=True)
        components = [{"id": "sys_metrics_collector"}] if site == "site-2" else []
        filename = "resources.json.default" if site == "site-1" else "resources.json"
        (local / filename).write_text(json.dumps({"components": components}))

    with pytest.raises(ValueError, match="site-2"):
        configure(tmp_path, "direct")
    assert json.loads((tmp_path / "server/local/resources.json").read_text()) == {"components": []}
    assert not (tmp_path / "site-1/local/resources.json").exists()


@pytest.mark.parametrize("failure", ["permission", "write", "replace"])
def test_monitoring_can_retry_after_last_file_fails(failure, tmp_path, monkeypatch):
    configure = runpy.run_path(str(next(PART.glob("chapter-*/03.4_*/code/configure_metrics.py"))))["configure"]
    for site in ("server", "site-1", "site-2"):
        local = tmp_path / site / "local"
        local.mkdir(parents=True)
        filename = "resources.json.default" if site == "site-1" else "resources.json"
        (local / filename).write_text('{"components": [{"id": "existing"}]}\n')

    def files():
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    original = files()
    last = tmp_path / "site-2/local/resources.json"
    write_text = Path.write_text
    replace = Path.replace

    def fail_last_write(path, contents, *args, **kwargs):
        if last.parent in path.parents:
            raise OSError("cannot write site-2")
        return write_text(path, contents, *args, **kwargs)

    def fail_last_replace(path, target):
        if target == last:
            raise OSError("cannot replace site-2")
        return replace(path, target)

    with monkeypatch.context() as patch:
        if failure == "permission":
            patch.setattr("os.access", lambda path, mode: path != last)
        elif failure == "write":
            patch.setattr(Path, "write_text", fail_last_write)
        else:
            patch.setattr(Path, "replace", fail_last_replace)
        with pytest.raises(OSError, match="site-2"):
            configure(tmp_path, "forward")

    assert files() == original
    configure(tmp_path, "forward")
    for site in ("server", "site-1", "site-2"):
        config = json.loads((tmp_path / site / "local/resources.json").read_text())
        assert [c["id"] for c in config["components"]].count("sys_metrics_collector") == 1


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
