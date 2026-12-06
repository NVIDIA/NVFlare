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

"""Deterministic tests for the packaged conversion templates.

These run the shipped PyTorch, Lightning, and Hugging Face client templates
plus the custom ``ModelAggregator`` template against toy models so template rot
is caught here rather than only in expensive, nondeterministic LLM evals.
"""

import ast
import importlib.util
import inspect
import json
import shutil
import sys
import types
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
SKILLS_ROOT = REPO_ROOT / "skills"
PT_TEMPLATES = SKILLS_ROOT / "nvflare-convert-pytorch" / "assets"
LIGHTNING_TEMPLATES = SKILLS_ROOT / "nvflare-convert-lightning" / "assets"
HF_TEMPLATES = SKILLS_ROOT / "nvflare-convert-huggingface" / "assets"
HF_SCRIPTS = SKILLS_ROOT / "nvflare-convert-huggingface" / "scripts"
HF_HUB_ENDPOINT = "https://huggingface.co"
SHARED_TEMPLATES = SKILLS_ROOT / "nvflare-shared" / "assets"


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(f"template_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FloatOverflow:
    def __float__(self):
        raise OverflowError("step count too large")


@pytest.mark.parametrize("has_header", [True, False], ids=["headered", "prompt-supplied-names"])
def test_fedstats_tabular_template_preserves_columns_and_first_data_row(tmp_path, has_header):
    pd = pytest.importorskip("pandas")
    from nvflare.apis.fl_constant import ReservedKey
    from nvflare.apis.fl_context import FLContext

    module = _load_module(SKILLS_ROOT / "nvflare-fed-stats" / "assets" / "df_stats_client.py")
    site_dir = tmp_path / "site-1"
    site_dir.mkdir()
    feature_names = ["age", "diagnosis", "visits"]
    header = ",".join(feature_names) + "\n" if has_header else ""
    (site_dir / "data.csv").write_text(header + "39,asthma,2\n52,diabetes,4\n", encoding="utf-8")
    stats = module.TabularStatistics(
        filename="data.csv",
        data_root_dir=str(tmp_path),
        feature_names=None if has_header else feature_names,
    )

    ctx = FLContext()
    ctx.put(key=ReservedKey.IDENTITY_NAME, value="site-1", private=False, sticky=False)
    data = stats.load_data(ctx)["data"]

    expected = pd.DataFrame({"age": [39, 52], "diagnosis": ["asthma", "diabetes"], "visits": [2, 4]})
    pd.testing.assert_frame_equal(data, expected)
    assert list(data.select_dtypes(include="number").columns) == ["age", "visits"]


@pytest.mark.parametrize("has_header", [True, False], ids=["headered", "prompt-supplied-names"])
def test_fedstats_csv_job_only_exposes_selected_features(tmp_path, monkeypatch, has_header):
    pd = pytest.importorskip("pandas")
    from nvflare.apis.fl_constant import ReservedKey
    from nvflare.apis.fl_context import FLContext

    assets = SKILLS_ROOT / "nvflare-fed-stats" / "assets"
    monkeypatch.setitem(sys.modules, "client", _load_module(assets / "df_stats_client.py"))
    job = _load_module(assets / "job.py")
    monkeypatch.setattr(job, "FedStatsRecipe", lambda *, stats_generator, **kwargs: stats_generator)
    columns = ["age", "flag", "visits"]
    header = ",".join(columns) + "\n" if has_header else ""
    site_dir = tmp_path / "site-1"
    site_dir.mkdir()
    (site_dir / "data.csv").write_text(header + "39,True,2\n52,False,4\n", encoding="utf-8")
    args = types.SimpleNamespace(
        sites=["site-1"],
        data_root=tmp_path,
        filename="data.csv",
        bins=1,
        feature_names=None if has_header else columns,
        expected_features=["age"],
    )
    ctx = FLContext()
    ctx.put(key=ReservedKey.IDENTITY_NAME, value="site-1", private=False, sticky=False)

    stats = job.build_recipe(args)
    stats.initialize(ctx)

    pd.testing.assert_frame_equal(stats.data["data"], pd.DataFrame({"age": [39, 52]}))
    assert [feature.feature_name for feature in stats.features()["data"]] == ["age"]


@pytest.mark.parametrize(
    "feature,message", [("visits", "missing selected features"), ("flag", "non-numeric selected features")]
)
def test_fedstats_tabular_template_rejects_invalid_selected_columns(tmp_path, feature, message):
    pytest.importorskip("pandas")
    from nvflare.apis.fl_constant import ReservedKey
    from nvflare.apis.fl_context import FLContext

    module = _load_module(SKILLS_ROOT / "nvflare-fed-stats" / "assets" / "df_stats_client.py")
    site_dir = tmp_path / "site-1"
    site_dir.mkdir()
    (site_dir / "data.csv").write_text("age,flag\n39,True\n52,False\n", encoding="utf-8")
    stats = module.TabularStatistics("data.csv", str(tmp_path), selected_features=["age", feature])
    ctx = FLContext()
    ctx.put(key=ReservedKey.IDENTITY_NAME, value="site-1", private=False, sticky=False)

    with pytest.raises(ValueError, match=f"Site 'site-1' .*{message}.*{feature}"):
        stats.initialize(ctx)


def test_fedstats_tabular_template_rejects_mismatched_headerless_width(tmp_path):
    pytest.importorskip("pandas")
    from nvflare.apis.fl_constant import ReservedKey
    from nvflare.apis.fl_context import FLContext

    module = _load_module(SKILLS_ROOT / "nvflare-fed-stats" / "assets" / "df_stats_client.py")
    site_dir = tmp_path / "site-1"
    site_dir.mkdir()
    (site_dir / "data.csv").write_text("30,2,89\n", encoding="utf-8")
    stats = module.TabularStatistics("data.csv", str(tmp_path), feature_names=["age", "visits"])
    ctx = FLContext()
    ctx.put(key=ReservedKey.IDENTITY_NAME, value="site-1", private=False, sticky=False)

    with pytest.raises(ValueError, match="3 CSV columns and 2 supplied names"):
        stats.load_data(ctx)


def test_fedstats_tabular_template_rejects_cross_site_csv_paths(tmp_path):
    pytest.importorskip("pandas")
    module = _load_module(SKILLS_ROOT / "nvflare-fed-stats" / "assets" / "df_stats_client.py")
    site_dir = tmp_path / "site-1"
    other_site = tmp_path / "site-2"
    site_dir.mkdir()
    other_site.mkdir()
    csv_file = other_site / "data.csv"
    csv_file.write_text("age\n30\n", encoding="utf-8")
    (site_dir / "data.csv").symlink_to(csv_file)

    with pytest.raises(ValueError, match="must be relative to site"):
        module.resolve_site_csv(str(tmp_path), "site-1", "../site-2/data.csv")
    with pytest.raises(ValueError, match="must resolve within site"):
        module.resolve_site_csv(str(tmp_path), "site-1", "data.csv")
    with pytest.raises(ValueError, match="Invalid site name"):
        module.resolve_site_csv(str(tmp_path), "../site-2", "data.csv")


@pytest.mark.parametrize(
    "invalid_sites,message",
    (
        ({"Global": None}, "Missing or invalid 'histogram'.*site 'Global'"),
        ({"site-extra": {"data": [[0, 100, 32]]}}, "Unexpected sites.*site-extra"),
        (
            {"site-1": {"data": [[0, 100, 32]], "other": [[0, 100, 32]]}},
            "Missing or invalid 'histogram'.*site 'site-1'",
        ),
        ({"site-1": {"data": [[0, float("inf"), 32]]}}, "Missing or invalid 'histogram'.*site 'site-1'"),
    ),
    ids=["missing-global", "unexpected-site", "unexpected-dataset", "non-finite-endpoint"],
)
def test_fedstats_job_template_rejects_invalid_simulation_json(tmp_path, monkeypatch, invalid_sites, message):
    pytest.importorskip("pandas")
    assets = SKILLS_ROOT / "nvflare-fed-stats" / "assets"
    monkeypatch.setitem(sys.modules, "client", _load_module(assets / "df_stats_client.py"))
    job = _load_module(assets / "job.py")
    output_file = tmp_path / "statistics.json"
    statistics = {name: {"site-1": {"data": 32}, "Global": {"data": 32}} for name in ("count", "sum", "mean", "stddev")}
    statistics["histogram"] = {"site-1": {"data": [[0, 100, 32]]}, "Global": {"data": [[0, 100, 32]]}}
    output_file.write_text(json.dumps({"age": statistics}), encoding="utf-8")
    assert job.verify_output(output_file, ["age"], ["site-1"], bins=1) == []

    for site, row in invalid_sites.items():
        if row is None:
            del statistics["histogram"][site]
        else:
            statistics["histogram"][site] = row
    output_file.write_text(json.dumps({"age": statistics}), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        job.verify_output(output_file, ["age"], ["site-1"], bins=1)


def test_fedstats_job_template_reports_confirmed_privacy_withholding(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    assets = SKILLS_ROOT / "nvflare-fed-stats" / "assets"
    monkeypatch.setitem(sys.modules, "client", _load_module(assets / "df_stats_client.py"))
    job = _load_module(assets / "job.py")
    output_file = tmp_path / "statistics.json"
    statistics = {
        "age": {
            "count": {"site-1": {"data": 8}, "site-2": {"data": 20}, "Global": {"data": 20}},
            "sum": {"site-2": {"data": 600}, "Global": {"data": 600}},
            "mean": {"site-2": {"data": 30}, "Global": {"data": 30}},
            "stddev": {"site-2": {"data": 4}, "Global": {"data": 4}},
        },
        "bmi": {"count": {"site-1": {"data": 8}, "site-2": {"data": 9}}},
    }
    output_file.write_text(json.dumps(statistics), encoding="utf-8")
    withheld = job.verify_output(output_file, ["age", "bmi"], ["site-1", "site-2"], bins=2)

    assert any("'age', 'sum', site 'site-1'" in entry and "min_count=10" in entry for entry in withheld)
    assert any("'age', 'histogram', site 'site-2'" in entry and "max_bins_percent=10" in entry for entry in withheld)
    assert any("'age', 'histogram', Global" in entry for entry in withheld)
    assert any("'bmi', 'count', Global" in entry for entry in withheld)
    assert not any("'age', 'mean', Global" in entry for entry in withheld)

    statistics["age"]["sum"]["site-1"] = {"data": None}
    output_file.write_text(json.dumps(statistics), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing or invalid 'sum'.*site 'site-1'"):
        job.verify_output(output_file, ["age", "bmi"], ["site-1", "site-2"], bins=2)


@pytest.mark.parametrize(
    "clean,valid_result",
    [(False, True), (True, True), (True, False)],
    ids=["keep-by-default", "clean-after-verification", "clean-after-verification-error"],
)
def test_fedstats_runner_workspace_retention(tmp_path, monkeypatch, capsys, clean, valid_result):
    pytest.importorskip("pandas")
    assets = SKILLS_ROOT / "nvflare-fed-stats" / "assets"
    monkeypatch.setitem(sys.modules, "client", _load_module(assets / "df_stats_client.py"))
    job = _load_module(assets / "job.py")
    monkeypatch.delenv("NVFLARE_SIMULATOR_WORKSPACE_ROOT", raising=False)
    monkeypatch.setattr(job, "mkdtemp", partial(job.mkdtemp, dir=tmp_path))
    monkeypatch.setattr(job, "TemporaryDirectory", partial(job.TemporaryDirectory, dir=tmp_path))
    workspaces = []

    def execute(env):
        workspace = Path(env.workspace_root)
        assert workspace.is_dir()
        workspaces.append(workspace)
        job_dir = workspace / "job"
        output = job_dir / "server" / "simulate_job" / job.OUTPUT_FILENAME
        output.parent.mkdir(parents=True)
        (job_dir / "log.txt").write_text("simulator log", encoding="utf-8")
        stats = {"age": {"count": {"site-1": {"data": 8}}}} if valid_result else {}
        output.write_text(json.dumps(stats), encoding="utf-8")
        return types.SimpleNamespace(get_result=lambda *, clean_up: str(job_dir))

    monkeypatch.setattr(job, "build_recipe", lambda args: types.SimpleNamespace(execute=execute))
    argv = ["job.py", "--data-root", str(tmp_path), "--sites", "site-1", "--expected-features", "age"]
    monkeypatch.setattr(sys, "argv", [*argv, "--clean"] if clean else argv)

    if valid_result:
        job.main()
    else:
        with pytest.raises(ValueError, match="Unexpected features"):
            job.main()

    (workspace,) = workspaces
    output = capsys.readouterr().out
    assert ("Verified statistics JSON" in output) is valid_result
    if clean:
        assert not workspace.exists()
        assert f"Logs and results under {workspace} will be removed" in output
    else:
        result = workspace / "job" / "server" / "simulate_job" / job.OUTPUT_FILENAME
        assert result.is_file()
        assert (workspace / "job" / "log.txt").is_file()
        assert f"Verified statistics JSON: {result}" in output


def test_fedstats_runner_selects_host_workspace_before_simulation(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    assets = SKILLS_ROOT / "nvflare-fed-stats" / "assets"
    monkeypatch.setitem(sys.modules, "client", _load_module(assets / "df_stats_client.py"))
    job = _load_module(assets / "job.py")
    host_workspace = tmp_path / "host"
    monkeypatch.setenv("NVFLARE_SIMULATOR_WORKSPACE_ROOT", str(host_workspace))
    argv = [
        "job.py",
        "--data-root",
        str(tmp_path),
        "--sites",
        "site-1",
        "--expected-features",
        "age",
        "--workspace-root",
        str(tmp_path / "cli"),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(job, "build_recipe", lambda args: None)

    def stop_at_simulator_setup(*, clients, workspace_root):
        assert clients == ["site-1"]
        assert workspace_root == str(host_workspace)
        raise RuntimeError("stop before simulation")

    monkeypatch.setattr(job, "SimEnv", stop_at_simulator_setup)
    with pytest.raises(RuntimeError, match="stop before simulation"):
        job.main()


@pytest.mark.parametrize("host_override", [False, True], ids=["explicit-root", "host-root"])
def test_fedstats_runner_cleanup_rejects_configured_workspace(tmp_path, monkeypatch, capsys, host_override):
    pytest.importorskip("pandas")
    assets = SKILLS_ROOT / "nvflare-fed-stats" / "assets"
    monkeypatch.setitem(sys.modules, "client", _load_module(assets / "df_stats_client.py"))
    job = _load_module(assets / "job.py")
    sentinel = tmp_path / "existing.log"
    sentinel.write_text("prior run", encoding="utf-8")
    argv = ["job.py", "--data-root", str(tmp_path), "--sites", "site-1", "--expected-features", "age", "--clean"]
    if host_override:
        monkeypatch.setenv("NVFLARE_SIMULATOR_WORKSPACE_ROOT", str(tmp_path))
    else:
        monkeypatch.delenv("NVFLARE_SIMULATOR_WORKSPACE_ROOT", raising=False)
        argv.extend(["--workspace-root", str(tmp_path)])
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(job, "build_recipe", lambda args: pytest.fail("Cleanup must be rejected before job setup"))

    with pytest.raises(SystemExit) as error:
        job.main()

    assert error.value.code == 2
    assert "--clean requires" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [sentinel]
    assert sentinel.read_text(encoding="utf-8") == "prior run"


@pytest.mark.parametrize(
    "filename,dtype,pixels,upper_bound",
    [
        pytest.param("scan.png", "bool", [[0, 1], [1, 0]], 2, id="1-bit"),
        pytest.param("scan.tiff", "uint16", [[0, 256], [32768, 65535]], 65536, id="16-bit"),
    ],
)
def test_fedstats_image_histogram_preserves_grayscale_intensities(tmp_path, filename, dtype, pixels, upper_bound):
    import numpy as np

    from nvflare.apis.fl_constant import ReservedKey
    from nvflare.apis.fl_context import FLContext

    image = pytest.importorskip("PIL.Image")
    module = _load_module(SKILLS_ROOT / "nvflare-fed-stats" / "assets" / "image_stats_client.py")
    site_dir = tmp_path / "site-1"
    site_dir.mkdir()
    image.fromarray(np.array(pixels, dtype=dtype)).save(site_dir / filename)
    stats = module.ImageIntensityStatistics(str(tmp_path))
    ctx = FLContext()
    ctx.put(key=ReservedKey.IDENTITY_NAME, value="site-1", private=False, sticky=False)

    stats.initialize(ctx)
    result = stats.histogram("data", "intensity", 2, 0, upper_bound)

    assert stats.failure_count("data", "intensity") == 0
    assert [bucket.sample_count for bucket in result.bins] == [2, 2]


@pytest.mark.parametrize(
    "site_name,message",
    [
        pytest.param("../outside", "Invalid site name", id="nonlocal-site-name"),
        pytest.param("site-alias", "Site directory.*data root", id="site-alias"),
        pytest.param("site-1", "Image 'scan.png' must resolve within site 'site-1'", id="cross-site-image"),
    ],
)
def test_fedstats_image_template_rejects_paths_outside_the_site(tmp_path, monkeypatch, site_name, message):
    from nvflare.apis.fl_constant import ReservedKey
    from nvflare.apis.fl_context import FLContext

    module = _load_module(SKILLS_ROOT / "nvflare-fed-stats" / "assets" / "image_stats_client.py")
    data_root = tmp_path / "data"
    site_dir = data_root / "site-1"
    other_site = data_root / "site-2"
    outside = tmp_path / "outside"
    site_dir.mkdir(parents=True)
    other_site.mkdir()
    outside.mkdir()
    other_image = other_site / "scan.png"
    other_image.touch()
    (outside / "scan.png").touch()
    (data_root / "site-alias").symlink_to(other_site, target_is_directory=True)
    (site_dir / "scan.png").symlink_to(other_image)
    stats = module.ImageIntensityStatistics(str(data_root))
    decoded_paths = []
    monkeypatch.setattr(stats, "_load_image", decoded_paths.append)
    ctx = FLContext()
    ctx.put(key=ReservedKey.IDENTITY_NAME, value=site_name, private=False, sticky=False)

    with pytest.raises(ValueError, match=message):
        stats.initialize(ctx)

    assert decoded_paths == []


def test_fedstats_image_histogram_excludes_a_path_that_leaves_the_site(tmp_path, monkeypatch):
    import numpy as np

    from nvflare.apis.fl_constant import ReservedKey
    from nvflare.apis.fl_context import FLContext

    module = _load_module(SKILLS_ROOT / "nvflare-fed-stats" / "assets" / "image_stats_client.py")
    site_dir = tmp_path / "site-1"
    other_site = tmp_path / "site-2"
    site_dir.mkdir()
    other_site.mkdir()
    kept = site_dir / "kept.png"
    changed = site_dir / "changed.png"
    outside = other_site / "scan.png"
    for path in (kept, changed, outside):
        path.touch()
    decoded_paths = []

    def decode(path):
        decoded_paths.append(path)
        return np.array([0, 1], dtype=np.uint8)

    stats = module.ImageIntensityStatistics(str(tmp_path))
    monkeypatch.setattr(stats, "_load_image", decode)
    ctx = FLContext()
    ctx.put(key=ReservedKey.IDENTITY_NAME, value="site-1", private=False, sticky=False)
    stats.initialize(ctx)
    assert decoded_paths == [changed.resolve(), kept.resolve()]

    changed.unlink()
    changed.symlink_to(outside)
    decoded_paths.clear()
    result = stats.histogram("data", "intensity", 2, 0, 2)

    assert decoded_paths == [kept.resolve()]
    assert [bucket.sample_count for bucket in result.bins] == [1, 1]
    assert stats.failure_count("data", "intensity") == 1


def test_huggingface_model_resolver_returns_existing_local_path(tmp_path):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    result = module.resolve_model_snapshot(str(model_dir), source="local")

    assert result == {
        "download_authorized": False,
        "identifier": str(model_dir),
        "resolved_path": str(model_dir.resolve()),
        "source": "local",
        "status": "available",
    }


def test_huggingface_model_resolver_loads_exception_from_legacy_public_utils(monkeypatch):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    hub_module = types.ModuleType("huggingface_hub")
    hub_module.__path__ = []
    utils_module = types.ModuleType("huggingface_hub.utils")

    class _LegacyLocalEntryNotFoundError(Exception):
        pass

    def snapshot_download(**_kwargs):
        return "/cached/snapshot"

    validated_ids = []
    hub_module.snapshot_download = snapshot_download
    hub_module.constants = types.SimpleNamespace(ENDPOINT=HF_HUB_ENDPOINT)
    utils_module.LocalEntryNotFoundError = _LegacyLocalEntryNotFoundError
    utils_module.validate_repo_id = validated_ids.append
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub_module)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", utils_module)
    monkeypatch.delitem(sys.modules, "huggingface_hub.errors", raising=False)

    loaded_download, loaded_error, endpoint = module._load_huggingface_hub("org/model")

    assert validated_ids == ["org/model"]
    assert loaded_download is snapshot_download
    assert loaded_error is _LegacyLocalEntryNotFoundError
    assert endpoint == HF_HUB_ENDPOINT


def test_huggingface_model_resolver_does_not_treat_missing_bare_local_path_as_hub(monkeypatch, tmp_path):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")

    def unexpected_hub_load(_identifier):
        raise AssertionError("an explicit local path must not load huggingface_hub")

    monkeypatch.setattr(module, "_load_huggingface_hub", unexpected_hub_load)

    result = module.resolve_model_snapshot("models/checkpoint", source="local", source_root=str(tmp_path))

    assert result == {
        "download_authorized": False,
        "identifier": "models/checkpoint",
        "reason": "local_path_not_found",
        "resolved_path": None,
        "source": "local",
        "status": "missing",
    }


def test_huggingface_model_resolver_resolves_relative_local_path_from_source_root(monkeypatch, tmp_path, capsys):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    source_root = tmp_path / "source"
    model_dir = source_root / "models" / "checkpoint"
    model_dir.mkdir(parents=True)
    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    monkeypatch.chdir(caller_dir)

    assert (
        module.main(
            [
                "--source",
                "local",
                "--source-root",
                str(source_root),
                "models/checkpoint",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)

    assert result["resolved_path"] == str(model_dir.resolve())
    assert result["source"] == "local"


def test_huggingface_model_resolver_rejects_relative_local_path_without_absolute_source_root(tmp_path):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")

    with pytest.raises(ValueError, match="relative local identifiers require an absolute source_root"):
        module.resolve_model_snapshot("models/checkpoint", source="local")
    with pytest.raises(ValueError, match="source_root must be an absolute path"):
        module.resolve_model_snapshot("models/checkpoint", source="local", source_root="source")


def test_huggingface_model_resolver_rejects_source_root_with_absolute_local_path(tmp_path):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    source_root = tmp_path / "source"
    model_dir = source_root / "models" / "checkpoint"
    model_dir.mkdir(parents=True)

    with pytest.raises(ValueError, match="source_root can only be used with a relative local identifier"):
        module.resolve_model_snapshot(str(model_dir), source="local", source_root=str(source_root))


def test_huggingface_model_resolver_does_not_treat_existing_hub_id_as_local(monkeypatch, tmp_path):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    local_collision = tmp_path / "org" / "model"
    local_collision.mkdir(parents=True)
    hub_snapshot = tmp_path / "models--org--model" / "snapshots" / ("a" * 40)
    hub_snapshot.mkdir(parents=True)
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(hub_snapshot)

    class _CacheMiss(Exception):
        pass

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "_load_huggingface_hub", lambda _: (snapshot_download, _CacheMiss, HF_HUB_ENDPOINT))

    result = module.resolve_model_snapshot("org/model", source="hub")

    assert calls == [
        {
            "cache_dir": None,
            "local_files_only": True,
            "repo_id": "org/model",
            "revision": None,
            "token": False,
        }
    ]
    assert result["resolved_path"] == str(hub_snapshot.resolve())
    assert result["revision"] == hub_snapshot.name
    assert result["repo_type"] == "model"
    assert result["source"] == "hub_cache"


def test_huggingface_model_resolver_reports_cache_miss_without_failing(monkeypatch, capsys):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    calls = []

    class _CacheMiss(Exception):
        pass

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        raise _CacheMiss("not cached")

    monkeypatch.setattr(module, "_load_huggingface_hub", lambda _: (snapshot_download, _CacheMiss, HF_HUB_ENDPOINT))

    assert module.main(["--source", "hub", "org/model"]) == 0
    output = capsys.readouterr()
    result = json.loads(output.out)
    assert output.err == ""

    assert calls == [
        {
            "cache_dir": None,
            "local_files_only": True,
            "repo_id": "org/model",
            "revision": None,
            "token": False,
        }
    ]
    assert result == {
        "download_authorized": False,
        "hub_token_used": False,
        "identifier": "org/model",
        "reason": "not_cached",
        "repo_type": "model",
        "resolved_path": None,
        "revision": None,
        "source": "hub_cache",
        "status": "missing",
    }


@pytest.fixture
def mock_hub_online_mode(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)


@pytest.mark.usefixtures("mock_hub_online_mode")
def test_huggingface_model_resolver_downloads_once_only_when_authorized(monkeypatch, tmp_path, capsys):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    revision = "a" * 40
    snapshot_dir = tmp_path / "models--org--model" / "snapshots" / revision
    snapshot_dir.mkdir(parents=True)
    calls = []

    class _CacheMiss(Exception):
        pass

    def snapshot_download(**kwargs):
        notice = capsys.readouterr().err
        assert "snapshot retrieval" in notice
        assert f"revision={revision!r}, token=False" in notice
        calls.append(kwargs)
        return str(snapshot_dir)

    monkeypatch.setattr(module, "_load_huggingface_hub", lambda _: (snapshot_download, _CacheMiss, HF_HUB_ENDPOINT))

    result = module.resolve_model_snapshot(
        "org/model",
        source="hub",
        allow_download=True,
        revision=revision,
        cache_dir=str(tmp_path),
    )

    assert calls == [
        {
            "cache_dir": str(tmp_path),
            "local_files_only": False,
            "repo_id": "org/model",
            "revision": revision,
            "token": False,
        }
    ]
    assert result == {
        "download_authorized": True,
        "hub_token_used": False,
        "identifier": "org/model",
        "resolved_path": str(snapshot_dir.resolve()),
        "repo_type": "model",
        "revision": revision,
        "source": "hub_download_or_cache",
        "status": "available",
    }


@pytest.mark.usefixtures("mock_hub_online_mode")
def test_huggingface_model_resolver_resolves_revision_for_authorized_download(monkeypatch, tmp_path, capsys):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    revision = "b" * 40
    snapshot_dir = tmp_path / "models--org--model" / "snapshots" / revision
    snapshot_dir.mkdir(parents=True)
    calls = []

    class _CacheMiss(Exception):
        pass

    def snapshot_download(**kwargs):
        notice = capsys.readouterr().err
        assert "snapshot retrieval" in notice
        assert f"revision={revision!r}, token=False" in notice
        assert all(value not in notice for value in ("example-user", "example-secret", "example-query"))
        calls.append(kwargs)
        return str(snapshot_dir)

    def resolve_revision(identifier, repo_type):
        assert (identifier, repo_type) == ("org/model", "model")
        output = capsys.readouterr()
        assert "commit lookup" in output.err
        assert "Destination='https://hub.example.invalid:8443'" in output.err
        assert "repo_type=model, repo_id='org/model'" in output.err
        assert "revision='look up the current commit', token=False" in output.err
        assert all(value not in output.err for value in ("example-user", "example-secret", "example-query"))
        assert output.out == ""
        return revision

    endpoint = "https://example-user:example-secret@hub.example.invalid:8443/api?key=example-query"

    def load_hub(identifier):
        assert identifier == "org/model"
        output = capsys.readouterr()
        assert output.err.startswith("WARNING: --allow-download")
        assert "outbound requests" in output.err
        assert "may write files to the configured Hugging Face Hub cache" in output.err
        assert output.out == ""
        return snapshot_download, _CacheMiss, endpoint

    monkeypatch.setattr(module, "_resolve_hub_revision", resolve_revision)
    monkeypatch.setattr(module, "_load_huggingface_hub", load_hub)

    assert module.main(["--source", "hub", "--allow-download", "org/model"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["hub_token_used"] is False

    assert calls == [
        {
            "cache_dir": None,
            "local_files_only": False,
            "repo_id": "org/model",
            "revision": revision,
            "token": False,
        }
    ]
    assert result["revision"] == revision
    assert result["resolved_path"] == str(snapshot_dir.resolve())


@pytest.mark.parametrize("hub_offline, transformers_offline", [("1", "0"), ("", "1"), ("0", "1")])
def test_huggingface_model_resolver_blocks_download_in_offline_mode(monkeypatch, hub_offline, transformers_offline):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    monkeypatch.setenv("HF_HUB_OFFLINE", hub_offline)
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", transformers_offline)

    def unexpected_hub_load(_identifier):
        pytest.fail("offline mode should reject downloads before loading the Hub library")

    monkeypatch.setattr(module, "_load_huggingface_hub", unexpected_hub_load)
    with pytest.raises(ValueError, match="--allow-download is blocked by Hugging Face offline mode"):
        module.main(["--source", "hub", "--allow-download", "org/model"])


def test_huggingface_model_resolver_uses_public_api_for_revision_lookup(monkeypatch):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    revision = "c" * 40
    hub_module = types.ModuleType("huggingface_hub")

    class _HfApi:
        def model_info(self, *, repo_id, token):
            assert repo_id == "org/model"
            assert token is False
            return types.SimpleNamespace(sha=revision)

    hub_module.HfApi = _HfApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub_module)

    assert module._resolve_hub_revision("org/model", "model") == revision


@pytest.mark.parametrize("requested_revision", ["main", "v1", "d" * 40])
def test_huggingface_model_resolver_reports_dataset_cache_commit(monkeypatch, tmp_path, capsys, requested_revision):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    revision = "d" * 40
    dataset_snapshot = tmp_path / "datasets--org--data" / "snapshots" / revision
    dataset_snapshot.mkdir(parents=True)
    calls = []

    class _CacheMiss(Exception):
        pass

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(dataset_snapshot)

    monkeypatch.setattr(module, "_load_huggingface_hub", lambda _: (snapshot_download, _CacheMiss, HF_HUB_ENDPOINT))

    assert module.main(["--source", "hub", "--repo-type", "dataset", "--revision", requested_revision, "org/data"]) == 0
    result = json.loads(capsys.readouterr().out)

    assert calls == [
        {
            "cache_dir": None,
            "local_files_only": True,
            "repo_id": "org/data",
            "repo_type": "dataset",
            "revision": requested_revision,
            "token": False,
        }
    ]
    assert result["repo_type"] == "dataset"
    assert result["revision"] == revision
    assert result["resolved_path"] == str(dataset_snapshot.resolve())


def test_huggingface_model_resolver_uses_dataset_api_for_revision_lookup(monkeypatch):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    revision = "e" * 40
    hub_module = types.ModuleType("huggingface_hub")

    class _HfApi:
        def dataset_info(self, *, repo_id, token):
            assert repo_id == "org/data"
            assert token is False
            return types.SimpleNamespace(sha=revision)

    hub_module.HfApi = _HfApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub_module)

    assert module._resolve_hub_revision("org/data", "dataset") == revision


@pytest.mark.usefixtures("mock_hub_online_mode")
def test_huggingface_model_resolver_downloads_pinned_dataset_only_when_authorized(monkeypatch, tmp_path):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    revision = "f" * 40
    dataset_snapshot = tmp_path / "datasets--org--data" / "snapshots" / revision
    dataset_snapshot.mkdir(parents=True)
    calls = []

    class _CacheMiss(Exception):
        pass

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(dataset_snapshot)

    def resolve_revision(identifier, repo_type):
        assert (identifier, repo_type) == ("org/data", "dataset")
        return revision

    monkeypatch.setattr(module, "_resolve_hub_revision", resolve_revision)
    monkeypatch.setattr(module, "_load_huggingface_hub", lambda _: (snapshot_download, _CacheMiss, HF_HUB_ENDPOINT))

    result = module.resolve_model_snapshot(
        "org/data",
        source="hub",
        repo_type="dataset",
        allow_download=True,
    )

    assert calls == [
        {
            "cache_dir": None,
            "local_files_only": False,
            "repo_id": "org/data",
            "repo_type": "dataset",
            "revision": revision,
            "token": False,
        }
    ]
    assert result["download_authorized"] is True
    assert result["repo_type"] == "dataset"
    assert result["revision"] == revision


@pytest.mark.usefixtures("mock_hub_online_mode")
@pytest.mark.parametrize("revision", ["main", "abc123", "g" * 40])
def test_huggingface_model_resolver_requires_immutable_revision_for_download(monkeypatch, revision):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")

    def unexpected_hub_load(_identifier):
        raise AssertionError("an invalid revision must fail before loading huggingface_hub")

    monkeypatch.setattr(module, "_load_huggingface_hub", unexpected_hub_load)

    with pytest.raises(ValueError, match="40-character commit SHA"):
        module.resolve_model_snapshot("org/model", source="hub", allow_download=True, revision=revision)


@pytest.mark.usefixtures("mock_hub_online_mode")
@pytest.mark.parametrize("allow_download", [False, True])
def test_huggingface_model_resolver_rejects_snapshot_for_a_different_commit(monkeypatch, tmp_path, allow_download):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    snapshot = tmp_path / "models--org--model" / "snapshots" / ("b" * 40)
    snapshot.mkdir(parents=True)

    class _CacheMiss(Exception):
        pass

    def snapshot_download(**kwargs):
        assert kwargs["revision"] == "a" * 40
        assert kwargs["local_files_only"] is not allow_download
        return str(snapshot)

    monkeypatch.setattr(module, "_load_huggingface_hub", lambda _: (snapshot_download, _CacheMiss, HF_HUB_ENDPOINT))

    with pytest.raises(ValueError, match="does not match the requested commit SHA"):
        module.resolve_model_snapshot("org/model", source="hub", allow_download=allow_download, revision="a" * 40)


@pytest.mark.usefixtures("mock_hub_online_mode")
def test_huggingface_model_resolver_does_not_hide_authorized_download_failure(monkeypatch):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")

    class _CacheMiss(Exception):
        pass

    def snapshot_download(**_kwargs):
        raise _CacheMiss("authorized resolution failed")

    monkeypatch.setattr(module, "_load_huggingface_hub", lambda _: (snapshot_download, _CacheMiss, HF_HUB_ENDPOINT))

    with pytest.raises(_CacheMiss, match="authorized resolution failed"):
        module.resolve_model_snapshot("org/model", source="hub", allow_download=True, revision="a" * 40)


def test_non_fedavg_tensor_profile_omits_unsupported_disk_offload(tmp_path):
    pytest.importorskip("torch")
    from nvflare.app_opt.pt.recipes.cyclic import CyclicRecipe
    from nvflare.client.config import ExchangeFormat

    train_script = tmp_path / "client.py"
    train_script.write_text("pass\n", encoding="utf-8")
    parameters = inspect.signature(CyclicRecipe).parameters

    assert "server_expected_format" in parameters
    assert "enable_tensor_disk_offload" not in parameters

    recipe = CyclicRecipe(
        name="skill-capability-test",
        model={"class_path": "torch.nn.Linear", "args": {"in_features": 2, "out_features": 1}},
        train_script=str(train_script),
        min_clients=2,
        server_expected_format=ExchangeFormat.PYTORCH,
    )
    recipe.add_decomposers(["nvflare.app_opt.pt.decomposers.TensorDecomposer"])

    assert recipe.server_expected_format == ExchangeFormat.PYTORCH


def test_cyclic_parameterized_model_config_exports_normalized_path(tmp_path):
    pytest.importorskip("torch")
    from nvflare.app_opt.pt.recipes.cyclic import CyclicRecipe

    train_script = tmp_path / "client.py"
    train_script.write_text("pass\n", encoding="utf-8")
    recipe = CyclicRecipe(
        name="skill-cyclic-model-config-test",
        model={"class_path": "torch.nn.Linear", "args": {"in_features": 2, "out_features": 1}},
        train_script=str(train_script),
        min_clients=2,
    )

    export_root = tmp_path / "export"
    recipe.export(str(export_root))
    server_config = json.loads(
        (export_root / recipe.name / "app" / "config" / "config_fed_server.json").read_text(encoding="utf-8")
    )
    persistor = next((component for component in server_config["components"] if component["id"] == "persistor"), None)

    assert persistor is not None, f"persistor missing from server components: {server_config['components']!r}"
    assert persistor["args"]["model"] == {
        "path": "torch.nn.Linear",
        "args": {"in_features": 2, "out_features": 1},
    }


def test_pytorch_eval_template_computes_metric_against_toy_model():
    torch = pytest.importorskip("torch")
    module = _load_module(PT_TEMPLATES / "client_with_eval.py")

    model = torch.nn.Linear(4, 2)
    features = torch.randn(6, 4)
    labels = torch.randint(0, 2, (6,))
    val_loader = [(features, labels)]

    metric = module.evaluate(model, val_loader, device="cpu")

    assert isinstance(metric, float)
    assert 0.0 <= metric <= 1.0


def test_pytorch_eval_template_restores_training_mode():
    # evaluate() must not leave the model in eval mode, or a later training round
    # would run with dropout/batchnorm disabled.
    torch = pytest.importorskip("torch")
    module = _load_module(PT_TEMPLATES / "client_with_eval.py")

    model = torch.nn.Linear(4, 2)
    model.train()
    features = torch.randn(4, 4)
    labels = torch.randint(0, 2, (4,))

    module.evaluate(model, [(features, labels)], device="cpu")

    assert model.training is True


def test_pytorch_eval_template_fails_closed_on_empty_data():
    pytest.importorskip("torch")
    module = _load_module(PT_TEMPLATES / "client_with_eval.py")

    with pytest.raises(RuntimeError):
        module.evaluate(_DummyModel(), [], device="cpu")


def test_pytorch_eval_template_initializes_flare_before_model_and_training_setup(monkeypatch):
    pytest.importorskip("torch")
    module = _load_module(PT_TEMPLATES / "client_with_eval.py")
    calls = []
    model = types.SimpleNamespace(to=lambda device: None)
    monkeypatch.setattr(module.flare, "init", lambda: calls.append("init"))
    monkeypatch.setattr(module.flare, "is_running", lambda: False)

    def model_factory():
        calls.append("model")
        return model

    def train_setup_factory(persistent_model, device):
        assert persistent_model is model
        calls.append("setup")

    module.main(model_factory, train_setup_factory, None, ())

    assert calls == ["init", "model", "setup"]


@pytest.mark.parametrize("evaluate_only", [False, True], ids=["training", "evaluation-only"])
def test_pytorch_eval_template_discloses_data_exchange(monkeypatch, capsys, evaluate_only):
    module = _load_module(PT_TEMPLATES / "client_with_eval.py")
    sent_models = []

    class _Tensor:
        def detach(self):
            return self

        def cpu(self):
            return self

    class _Model:
        def to(self, device):
            return self

        def load_state_dict(self, params):
            assert params == {"weight": "global"}

        def state_dict(self):
            return {"weight": _Tensor()}

    def receive():
        notice = capsys.readouterr().out
        assert "Receiving global model parameters" in notice
        assert "NVFLARE connection" in notice
        assert "Deployed jobs use the network" in notice
        return types.SimpleNamespace(params={"weight": "global"})

    def send(model):
        notice = capsys.readouterr().out
        assert "evaluation metric" in notice
        assert "NVFLARE connection" in notice
        assert ("updated model parameters" in notice) is not evaluate_only
        assert ("optimizer-step count" in notice) is not evaluate_only
        assert "private_metric" not in notice
        assert "0.75" not in notice
        sent_models.append(model)

    def train_one_round(model, train_state):
        assert not evaluate_only
        return 7

    running = iter((True, False))
    monkeypatch.setattr(module.flare, "init", lambda: None)
    monkeypatch.setattr(module.flare, "is_running", lambda: next(running))
    monkeypatch.setattr(module.flare, "receive", receive)
    monkeypatch.setattr(module.flare, "is_evaluate", lambda: evaluate_only)
    monkeypatch.setattr(module.flare, "send", send)
    monkeypatch.setattr(module, "evaluate", lambda *args, **kwargs: 0.75)

    module.main(
        model_factory=_Model,
        train_setup_factory=lambda model, device: object(),
        train_one_round=train_one_round,
        val_loader=(),
        metric_name="private_metric",
    )

    assert len(sent_models) == 1
    result = sent_models[0]
    assert result.metrics == {"private_metric": 0.75}
    if evaluate_only:
        assert result.params is None
        assert result.meta == {}
    else:
        assert set(result.params) == {"weight"}
        assert result.meta[module.MetaKey.NUM_STEPS_CURRENT_ROUND] == 7


@pytest.mark.parametrize("invalid_steps", [None, 0, -1, 1.5, float("inf"), True, "not-a-number"])
def test_pytorch_eval_template_rejects_missing_or_invalid_round_steps(monkeypatch, invalid_steps):
    module = _load_module(PT_TEMPLATES / "client_with_eval.py")

    class _Model:
        def to(self, device):
            return self

        def load_state_dict(self, params):
            pass

    monkeypatch.setattr(module.flare, "init", lambda: None)
    monkeypatch.setattr(module.flare, "is_running", lambda: True)
    monkeypatch.setattr(module.flare, "receive", lambda: types.SimpleNamespace(params={}))
    monkeypatch.setattr(module.flare, "is_evaluate", lambda: False)
    monkeypatch.setattr(module, "evaluate", lambda *args, **kwargs: 0.75)

    with pytest.raises(RuntimeError, match="completed optimizer steps"):
        module.main(
            model_factory=_Model,
            train_setup_factory=lambda model, device: object(),
            train_one_round=lambda model, train_state: invalid_steps,
            val_loader=(),
        )


@pytest.mark.parametrize(
    "evaluate_before_train, expected_events",
    [
        (True, ["init", "factory", "patch", "is_running", "evaluate", "train", "is_running"]),
        (False, ["init", "factory", "patch", "is_running", "train", "is_running"]),
    ],
)
def test_huggingface_client_template_preserves_trainer_sequence(monkeypatch, evaluate_before_train, expected_events):
    module = _load_module(HF_TEMPLATES / "client_with_eval.py")
    events = []

    class _Trainer:
        def evaluate(self):
            events.append("evaluate")

        def train(self):
            events.append("train")

    def trainer_factory():
        events.append("factory")
        return _Trainer()

    running = iter((True, False))
    monkeypatch.setattr(module.flare, "init", lambda: events.append("init"))
    monkeypatch.setattr(module.flare, "patch", lambda trainer: events.append("patch"))
    monkeypatch.setattr(
        module.flare,
        "is_running",
        lambda: events.append("is_running") or next(running),
    )

    module.main(trainer_factory, evaluate_before_train=evaluate_before_train)

    assert events == expected_events


def test_huggingface_client_template_delegates_rank_resolution_to_product_init(monkeypatch):
    module = _load_module(HF_TEMPLATES / "client_with_eval.py")
    observed = []

    monkeypatch.setattr(module.flare, "init", lambda: observed.append("init"))
    monkeypatch.setattr(module.flare, "patch", lambda trainer: None)
    monkeypatch.setattr(module.flare, "is_running", lambda: False)

    assert "rank" not in inspect.signature(module.main).parameters
    module.main(lambda: object())
    assert observed == ["init"]


def test_huggingface_job_template_uses_private_persistent_implicit_simulation_workspace(tmp_path):
    module = _load_module(HF_TEMPLATES / "job.py")

    implicit_workspace = module._simulation_workspace(None)
    assert implicit_workspace.is_dir()

    # The template prints a result path under this directory after the simulation
    # finishes, so the default workspace must survive long enough to inspect it.
    assert implicit_workspace.exists()
    shutil.rmtree(implicit_workspace)

    explicit_workspace = tmp_path / "workspace"
    explicit_workspace.mkdir()
    assert module._simulation_workspace(explicit_workspace) == explicit_workspace

    assert explicit_workspace.is_dir()


def test_huggingface_job_template_advertises_simulation_workspace(monkeypatch, tmp_path, capsys):
    module = _load_module(HF_TEMPLATES / "job.py")
    monkeypatch.setattr(module, "SOURCE_DIR", tmp_path)
    for name in ("client.py", "server_model.py", "model.py"):
        (tmp_path / name).touch()
    executed_workspaces = []
    execution_notices = []
    status_workspaces = []
    result_workspaces = []

    class _Run:
        def __init__(self, workspace_root):
            self.workspace_root = workspace_root

        def get_status(self):
            status_workspaces.append(self.workspace_root)
            return "FINISHED"

        def get_result(self):
            result_workspaces.append(self.workspace_root)
            return str(self.workspace_root / "result")

    class _Recipe:
        def execute(self, sim_env):
            workspace_root = Path(sim_env.workspace_root)
            assert workspace_root.is_dir()
            executed_workspaces.append(workspace_root)
            execution_notices.append(capsys.readouterr().err)
            return _Run(workspace_root)

    monkeypatch.setattr(module, "build_recipe", lambda **kwargs: _Recipe())
    monkeypatch.setattr(module, "SimEnv", lambda **kwargs: types.SimpleNamespace(**kwargs))

    required_args = ["job.py", "--model_name_or_path", "model"]
    monkeypatch.setattr(sys, "argv", required_args)
    module.main()
    implicit_output = capsys.readouterr().out

    assert "Job Status is: FINISHED" in implicit_output
    assert f"Result can be found in: {executed_workspaces[-1] / 'result'}" in implicit_output
    assert f"Created temporary simulation workspace {executed_workspaces[-1]}." in execution_notices[-1]
    assert "directory and its files will be retained" in execution_notices[-1]
    assert f"Simulation workspace: {executed_workspaces[-1]}." in execution_notices[-1]
    assert status_workspaces == [executed_workspaces[-1]]
    assert result_workspaces == [executed_workspaces[-1]]
    assert executed_workspaces[-1].exists()
    shutil.rmtree(executed_workspaces[-1])

    explicit_workspace = tmp_path / "workspace"
    explicit_workspace.mkdir()
    monkeypatch.setattr(sys, "argv", [*required_args, "--workspace_root", str(explicit_workspace)])
    module.main()
    explicit_output = capsys.readouterr().out

    assert "Job Status is: FINISHED" in explicit_output
    assert f"Result can be found in: {explicit_workspace / 'result'}" in explicit_output
    assert f"Simulation workspace: {explicit_workspace}." in execution_notices[-1]
    assert "Local runs write and retain job configuration, logs, and results" in execution_notices[-1]
    assert status_workspaces == [executed_workspaces[0], explicit_workspace]
    assert result_workspaces == [executed_workspaces[0], explicit_workspace]
    assert explicit_workspace.is_dir()


def test_huggingface_job_template_stops_before_building_if_job_files_are_missing(monkeypatch, tmp_path, capsys):
    module = _load_module(HF_TEMPLATES / "job.py")
    monkeypatch.setattr(module, "SOURCE_DIR", tmp_path)
    (tmp_path / "client.py").touch()
    monkeypatch.setattr(sys, "argv", ["job.py", "--model_name_or_path", "local-model"])

    def unexpected_action(*args, **kwargs):
        pytest.fail("The job should stop before recipe construction or workspace creation")

    monkeypatch.setattr(module, "build_recipe", unexpected_action)
    monkeypatch.setattr(module, "_simulation_workspace", unexpected_action)

    with pytest.raises(SystemExit, match="2"):
        module.main()

    assert "prepare server_model.py, model.py beside job.py" in capsys.readouterr().err


def test_huggingface_job_template_resolves_only_source_local_paths_from_another_cwd(tmp_path, monkeypatch):
    generated_dir = tmp_path / "generated"
    generated_dir.mkdir()
    job_path = generated_dir / "job.py"
    job_path.write_text((HF_TEMPLATES / "job.py").read_text(encoding="utf-8"), encoding="utf-8")
    source_root = tmp_path / "read-only-source"
    relative_data = source_root / "datasets" / "sst2"
    relative_data.mkdir(parents=True)
    absolute_data = tmp_path / "absolute-data"
    absolute_data.mkdir()

    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    monkeypatch.chdir(caller_dir)
    module = _load_module(job_path)

    assert module.resolve_source_local_path("datasets/sst2", source_root=source_root) == relative_data.resolve()
    assert module.resolve_source_local_path(absolute_data, source_root=source_root) == absolute_data.resolve()
    assert module.resolve_source_local_path("datasets/sst2", source_root=module.SOURCE_DIR) != relative_data.resolve()
    assert Path.cwd() == caller_dir


def test_huggingface_job_template_rejects_relative_source_root():
    module = _load_module(HF_TEMPLATES / "job.py")

    with pytest.raises(ValueError, match="source_root must be an absolute path"):
        module.resolve_source_local_path("datasets/sst2", source_root="source")


def test_huggingface_job_template_does_not_assume_a_source_data_argument(monkeypatch):
    module = _load_module(HF_TEMPLATES / "job.py")
    source = (HF_TEMPLATES / "job.py").read_text(encoding="utf-8")

    def fail_if_called(_value):
        raise AssertionError("Hub identifiers must not be passed through the local-path resolver")

    monkeypatch.setattr(module, "resolve_source_local_path", fail_if_called)
    train_args = module.build_train_args("org/model", 2)

    assert "--model_name_or_path org/model" in train_args
    assert "data_root" not in inspect.signature(module.build_train_args).parameters
    assert "data_root" not in inspect.signature(module.build_recipe).parameters
    assert 'parser.add_argument("--data_root"' not in source


def test_huggingface_client_template_has_one_patch_and_no_manual_exchange():
    source = (HF_TEMPLATES / "client_with_eval.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "flare"
    ]

    assert [node.func.attr for node in calls].count("patch") == 1
    assert not {node.func.attr for node in calls} & {"receive", "send"}


def test_huggingface_server_model_template_preserves_deterministic_source_state(monkeypatch):
    torch = pytest.importorskip("torch")
    calls = []

    def load_model(model_name_or_path, **kwargs):
        calls.append((model_name_or_path, dict(kwargs)))
        torch.manual_seed(kwargs["seed"])
        return torch.nn.Linear(kwargs["in_features"], kwargs["out_features"])

    source_model_module = types.ModuleType("model")
    source_model_module.load_model = load_model
    monkeypatch.setitem(sys.modules, "model", source_model_module)

    module = _load_module(HF_TEMPLATES / "server_model.py")
    constructor_args = {"in_features": 4, "out_features": 2, "seed": 17}
    source_model = load_model("local-model", **constructor_args)
    server_model = module.ServerModel("local-model", **constructor_args)
    source_state = source_model.state_dict()
    server_state = server_model.state_dict()

    assert calls == [("local-model", constructor_args), ("local-model", constructor_args)]
    assert source_state.keys() == server_state.keys()
    assert all(source_state[key].shape == server_state[key].shape for key in source_state)
    assert all(source_state[key].dtype == server_state[key].dtype for key in source_state)
    assert all(torch.equal(source_state[key], server_state[key]) for key in source_state)


def test_huggingface_job_template_uses_pytorch_fast_path_and_packages_model_files(monkeypatch):
    module = _load_module(HF_TEMPLATES / "job.py")

    class _Recipe:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.server_files = []
            self.client_files = []

        def add_server_file(self, path):
            self.server_files.append(path)

        def add_client_file(self, path):
            self.client_files.append(path)

    monkeypatch.setattr(module, "FedAvgRecipe", _Recipe)
    recipe = module.build_recipe(
        name="hf-test",
        model_name_or_path="local-model",
        num_clients=2,
        num_rounds=3,
        key_metric="eval_accuracy",
    )

    assert recipe.kwargs["model"] == {
        "class_path": "server_model.ServerModel",
        "args": {"model_name_or_path": "local-model"},
    }
    assert recipe.kwargs["train_script"] == "client.py"
    assert recipe.kwargs["min_clients"] == 2
    assert recipe.kwargs["num_rounds"] == 3
    assert recipe.kwargs["key_metric"] == "eval_accuracy"
    assert [Path(path).name for path in recipe.server_files] == ["server_model.py", "model.py"]
    assert [Path(path).name for path in recipe.client_files] == ["client.py", "model.py"]
    assert "--max_steps 10" in recipe.kwargs["train_args"]
    assert "--num_train_epochs" not in recipe.kwargs["train_args"]


def test_huggingface_train_only_job_disables_model_selection_by_default(tmp_path, monkeypatch):
    generated_dir = tmp_path / "generated"
    generated_dir.mkdir()
    job_path = generated_dir / "job.py"
    job_path.write_text((HF_TEMPLATES / "job.py").read_text(encoding="utf-8"), encoding="utf-8")
    (generated_dir / "client.py").write_text("import model\n", encoding="utf-8")
    (generated_dir / "model.py").write_text("class Model:\n    pass\n", encoding="utf-8")
    (generated_dir / "server_model.py").write_text("from model import Model\n", encoding="utf-8")

    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    monkeypatch.chdir(caller_dir)
    module = _load_module(job_path)
    recipe = module.build_recipe(
        name="hf-train-only",
        model_name_or_path="local-model",
        num_clients=2,
        num_rounds=1,
    )

    assert recipe.key_metric == ""
    export_root = tmp_path / "export"
    recipe.export(str(export_root))
    server_config = export_root / recipe.name / "app" / "config" / "config_fed_server.json"
    assert "IntimeModelSelector" not in server_config.read_text(encoding="utf-8")


def test_huggingface_job_template_supports_one_resolved_budget_mode():
    module = _load_module(HF_TEMPLATES / "job.py")

    requested_steps = module.build_train_args("local-model", 2, max_steps=7)
    requested_epochs = module.build_train_args("local-model", 2, num_train_epochs=3.0)
    preserved_source = module.build_train_args("local-model", 2, preserve_source_budget=True)

    assert "--max_steps 7" in requested_steps
    assert "--num_train_epochs" not in requested_steps
    assert "--num_train_epochs 3.0" in requested_epochs
    assert "--max_steps -1" in requested_epochs
    assert "--max_steps" not in preserved_source
    assert "--num_train_epochs" not in preserved_source
    assert all("--rank" not in args for args in (requested_steps, requested_epochs, preserved_source))

    with pytest.raises(ValueError, match="only one"):
        module.build_train_args("local-model", 2, max_steps=7, num_train_epochs=3.0)


@pytest.mark.parametrize("max_steps", [True, 0, -1, 1.5])
def test_huggingface_job_template_rejects_invalid_programmatic_step_budgets(max_steps):
    module = _load_module(HF_TEMPLATES / "job.py")

    with pytest.raises(ValueError, match="positive integer"):
        module.build_train_args("local-model", 2, max_steps=max_steps)


@pytest.mark.parametrize("num_train_epochs", [True, 0, -1, float("nan"), float("inf")])
def test_huggingface_job_template_rejects_invalid_programmatic_epoch_budgets(num_train_epochs):
    module = _load_module(HF_TEMPLATES / "job.py")

    with pytest.raises(ValueError, match="finite positive number"):
        module.build_train_args("local-model", 2, num_train_epochs=num_train_epochs)


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--max_steps", "0"),
        ("--max_steps", "-1"),
        ("--max_steps", "1.5"),
        ("--num_train_epochs", "0"),
        ("--num_train_epochs", "-1"),
        ("--num_train_epochs", "nan"),
        ("--num_train_epochs", "inf"),
        ("--num_clients", "0"),
        ("--num_clients", "-1"),
        ("--num_rounds", "0"),
        ("--num_rounds", "-1"),
    ],
)
def test_huggingface_job_template_cli_rejects_invalid_counts_and_budgets(monkeypatch, capsys, option, value):
    module = _load_module(HF_TEMPLATES / "job.py")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "job.py",
            "--model_name_or_path",
            "local-model",
            "--key_metric",
            "eval_accuracy",
            option,
            value,
        ],
    )

    with pytest.raises(SystemExit, match="2"):
        module.main()
    assert f"argument {option}: must be" in capsys.readouterr().err


def test_huggingface_job_template_preserves_spaces_in_the_model_argument():
    module = _load_module(HF_TEMPLATES / "job.py")
    model_path = "artifact cache/model"
    train_args = module.build_train_args(model_path, 2)

    assert train_args == ["--model_name_or_path", model_path, "--num_clients", "2", "--max_steps", "10"]
    with pytest.raises(ValueError, match="model_name_or_path must be non-empty"):
        module.build_train_args("", 2)


def test_huggingface_job_template_exports_colocated_files_from_another_working_directory(tmp_path, monkeypatch):
    generated_dir = tmp_path / "generated"
    generated_dir.mkdir()
    job_path = generated_dir / "job.py"
    job_path.write_text((HF_TEMPLATES / "job.py").read_text(encoding="utf-8"), encoding="utf-8")
    (generated_dir / "client.py").write_text("import model\n", encoding="utf-8")
    (generated_dir / "model.py").write_text("class Model:\n    pass\n", encoding="utf-8")
    (generated_dir / "server_model.py").write_text("from model import Model\n", encoding="utf-8")

    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    monkeypatch.chdir(caller_dir)
    module = _load_module(job_path)
    recipe = module.build_recipe(
        name="hf-cwd-independent",
        model_name_or_path="local-model",
        num_clients=2,
        num_rounds=1,
        key_metric="eval_accuracy",
    )
    assert Path.cwd() == caller_dir
    export_root = tmp_path / "export"
    recipe.export(str(export_root))

    app_dir = export_root / recipe.name / "app"
    assert (app_dir / "custom" / "client.py").is_file()
    assert (app_dir / "custom" / "server_model.py").is_file()
    assert (app_dir / "custom" / "model.py").is_file()
    client_config = json.loads((app_dir / "config" / "config_fed_client.json").read_text(encoding="utf-8"))
    executor_args = client_config["executors"][0]["executor"]["args"]
    assert executor_args["task_script_path"] == "client.py"


def test_huggingface_job_template_packages_step_weighted_aggregator(tmp_path, monkeypatch):
    from nvflare.apis.dxo import DataKind
    from nvflare.client.config import TransferType

    job_path = tmp_path / "job.py"
    shutil.copyfile(HF_TEMPLATES / "job.py", job_path)
    (tmp_path / "client.py").write_text("import model\n", encoding="utf-8")
    (tmp_path / "model.py").write_text("class Model:\n    pass\n", encoding="utf-8")
    (tmp_path / "server_model.py").write_text("from model import Model\n", encoding="utf-8")
    aggregator_path = tmp_path / "aggregators.py"
    shutil.copyfile(SHARED_TEMPLATES / "aggregator.py", aggregator_path)

    spec = importlib.util.spec_from_file_location("aggregators", aggregator_path)
    aggregators = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, aggregators)
    spec.loader.exec_module(aggregators)
    module = _load_module(job_path)
    recipe = module.build_recipe(
        name="hf-step-weighted",
        model_name_or_path="local-model",
        num_clients=3,
        num_rounds=2,
        recipe_options={
            "aggregator": aggregators.WeightedAggregator(),
            "aggregator_data_kind": DataKind.WEIGHTS,
            "params_transfer_type": TransferType.FULL,
        },
    )
    recipe.add_server_file(str(aggregator_path))
    recipe.export(str(tmp_path / "export"))

    assert recipe.aggregator_data_kind == DataKind.WEIGHTS
    assert recipe.params_transfer_type == TransferType.FULL
    server_app = tmp_path / "export" / recipe.name / "app"
    assert (server_app / "custom" / "aggregators.py").is_file()
    config = json.loads((server_app / "config" / "config_fed_server.json").read_text(encoding="utf-8"))
    assert config["workflows"][0]["args"]["aggregator"]["path"] == "aggregators.WeightedAggregator"


def test_huggingface_job_template_exports_per_site_files_from_another_working_directory(tmp_path, monkeypatch):
    generated_dir = tmp_path / "generated"
    generated_dir.mkdir()
    job_path = generated_dir / "job.py"
    job_path.write_text((HF_TEMPLATES / "job.py").read_text(encoding="utf-8"), encoding="utf-8")
    (generated_dir / "client.py").write_text("import model\n", encoding="utf-8")
    (generated_dir / "model.py").write_text("class Model:\n    pass\n", encoding="utf-8")
    (generated_dir / "server_model.py").write_text("from model import Model\n", encoding="utf-8")

    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    monkeypatch.chdir(caller_dir)
    module = _load_module(job_path)
    site_args = {
        "site-1": {"train_args": "--model_name_or_path local-model --dataset_path /data/site-1 --num_clients 2"},
        "site-2": {"train_args": "--model_name_or_path local-model --dataset_path /data/site-2 --num_clients 2"},
    }
    recipe = module.build_recipe(
        name="hf-per-site-cwd-independent",
        model_name_or_path="local-model",
        num_clients=2,
        num_rounds=1,
        key_metric="eval_accuracy",
        per_site_config=site_args,
    )
    assert Path.cwd() == caller_dir
    export_root = tmp_path / "export"
    recipe.export(str(export_root))

    job_root = export_root / recipe.name
    assert (job_root / "app_server" / "custom" / "server_model.py").is_file()
    assert (job_root / "app_server" / "custom" / "model.py").is_file()
    for site_name, expected in site_args.items():
        app_dir = job_root / f"app_{site_name}"
        assert (app_dir / "custom" / "client.py").is_file()
        assert (app_dir / "custom" / "model.py").is_file()
        client_config = json.loads((app_dir / "config" / "config_fed_client.json").read_text(encoding="utf-8"))
        executor_args = client_config["executors"][0]["executor"]["args"]
        assert executor_args["task_script_path"] == "client.py"
        assert executor_args["task_script_args"] == expected["train_args"]


def test_huggingface_job_template_uses_one_simulator_topology_owner(tmp_path):
    module = _load_module(HF_TEMPLATES / "job.py")
    per_site_config = {
        "site-a": {"train_args": "--dataset_path /data/a"},
        "site-b": {"train_args": "--dataset_path /data/b"},
    }

    unified_env = module.build_sim_env(2, tmp_path / "unified")
    assert unified_env.clients is None
    assert unified_env.num_clients == 2
    assert unified_env.num_threads == 2

    named_env = module.build_sim_env(2, tmp_path / "named", per_site_config=per_site_config)
    assert named_env.clients == ["site-a", "site-b"]
    assert named_env.num_clients == 2
    assert named_env.num_threads == 2

    with pytest.raises(ValueError, match="Inconsistent number of clients"):
        module.build_sim_env(3, tmp_path / "mismatch", per_site_config=per_site_config)
    with pytest.raises(ValueError, match="expected 2 named sites, got 0"):
        module.build_sim_env(2, tmp_path / "empty", per_site_config={})


def test_huggingface_job_template_rejects_deprecated_per_site_constructor_option():
    module = _load_module(HF_TEMPLATES / "job.py")

    with pytest.raises(ValueError, match="pass per_site_config to build_recipe"):
        module.build_recipe(
            name="hf-deprecated-per-site",
            model_name_or_path="local-model",
            num_clients=2,
            num_rounds=1,
            key_metric="eval_accuracy",
            recipe_options={"per_site_config": {"site-1": {}, "site-2": {}}},
        )


@pytest.mark.parametrize(
    "train_script",
    ["client_site_2.py", str(HF_TEMPLATES / "client_with_eval.py")],
)
def test_huggingface_job_template_rejects_per_site_train_script_overrides(tmp_path, monkeypatch, train_script):
    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    monkeypatch.chdir(caller_dir)
    module = _load_module(HF_TEMPLATES / "job.py")

    with pytest.raises(ValueError, match="must use the shared train_script='client.py'"):
        module.build_recipe(
            name="hf-per-site-script",
            model_name_or_path="local-model",
            num_clients=2,
            num_rounds=1,
            key_metric="eval_accuracy",
            per_site_config={"site-1": {}, "site-2": {"train_script": train_script}},
        )

    assert Path.cwd() == caller_dir


def test_huggingface_job_template_restores_cwd_when_per_site_config_is_invalid(tmp_path, monkeypatch):
    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    monkeypatch.chdir(caller_dir)
    module = _load_module(HF_TEMPLATES / "job.py")

    with pytest.raises(ValueError, match="min_clients=2"):
        module.build_recipe(
            name="hf-invalid-per-site",
            model_name_or_path="local-model",
            num_clients=2,
            num_rounds=1,
            key_metric="eval_accuracy",
            per_site_config={"site-1": {}},
        )

    assert Path.cwd() == caller_dir


def test_huggingface_client_template_rejects_abbreviated_hf_arguments():
    transformers = pytest.importorskip("transformers")

    @dataclass
    class ProjectArguments:
        max_train_samples: int | None = None

    module = _load_module(HF_TEMPLATES / "client_with_eval.py")
    parser = module.make_hf_argument_parser((ProjectArguments, transformers.TrainingArguments))

    parsed, _ = parser.parse_args_into_dataclasses(args=["--output_dir", "/tmp/output", "--max_train_samples", "7"])
    assert parsed.max_train_samples == 7

    with pytest.raises(ValueError, match="max_train_samp"):
        parser.parse_args_into_dataclasses(args=["--output_dir", "/tmp/output", "--max_train_samp", "7"])


def test_huggingface_job_template_uses_public_recipe_execution_without_internal_probes():
    source = (HF_TEMPLATES / "job.py").read_text(encoding="utf-8")

    assert "FedAvgRecipe(" in source
    assert "SimEnv(" in source
    assert "recipe.execute(" in source
    assert "from nvflare.recipe import SimEnv" in source
    assert "inspect." not in source
    assert "PTModel" not in source
    assert "persistor" not in source.lower()


def test_lightning_local_persistent_state_filters_both_directions_across_rounds():
    torch = pytest.importorskip("torch")

    from nvflare.apis.dxo import DXO, DataKind, from_shareable
    from nvflare.apis.fl_context import FLContext
    from nvflare.app_common.filters import ExcludeVars

    class _Model(torch.nn.Module):
        def __init__(self, shared_value, local_value):
            super().__init__()
            self.shared = torch.nn.Parameter(torch.tensor([shared_value]))
            self.register_buffer("site_local", torch.tensor([local_value]))

    def filter_payload(state):
        shareable = DXO(data_kind=DataKind.WEIGHTS, data=dict(state)).to_shareable()
        filtered = ExcludeVars(["site_local"]).process(shareable, FLContext())
        return from_shareable(filtered).data

    server = _Model(shared_value=1.0, local_value=-1.0)
    client = _Model(shared_value=0.0, local_value=41.0)

    for expected_shared in (1.0, 2.0):
        server_to_client = filter_payload(server.state_dict())
        assert "site_local" not in server_to_client

        incompatible = client.load_state_dict(server_to_client, strict=False)
        assert incompatible.missing_keys == ["site_local"]
        assert client.site_local.item() == pytest.approx(41.0)

        with torch.no_grad():
            client.shared.add_(1.0)
        client_to_server = filter_payload(client.state_dict())
        assert "site_local" not in client_to_server

        server.load_state_dict(client_to_server, strict=False)
        assert server.shared.item() == pytest.approx(expected_shared + 1.0)
        assert client.site_local.item() == pytest.approx(41.0)


def test_custom_aggregator_template_step_weighted_average():
    import numpy as np

    from nvflare.apis.dxo import MetaKey
    from nvflare.app_common.abstract.fl_model import FLModel

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()

    aggregator.accept_model(FLModel(params={"w": np.array([2.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1}))
    aggregator.accept_model(FLModel(params={"w": np.array([4.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: "3"}))
    result = aggregator.aggregate_model()

    # (2*1 + 4*3) / (1 + 3) = 14 / 4 = 3.5
    assert result.params["w"][0] == pytest.approx(3.5)


@pytest.mark.parametrize("problem", ["params-type", "non-finite", "shape", "dtype", "non-numeric"])
def test_custom_aggregator_rejects_incompatible_updates_atomically(problem, caplog):
    import numpy as np

    from nvflare.app_common.abstract.fl_model import FLModel, ParamsType

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()
    initial = {"a": np.array([2.0]), "b": np.array([5.0, 7.0])}
    assert aggregator.accept_model(FLModel(params=initial, metrics={"accuracy": 0.8})) is True
    invalid = {
        "params-type": np.array([5.0, 7.0]),
        "non-finite": np.array([np.inf, 7.0]),
        "shape": np.array([5.0]),
        "dtype": np.array([5.0, 7.0], dtype=np.float32),
        "non-numeric": np.array(["5", "7"]),
    }
    model = FLModel(
        params={"a": np.array([100.0]), "b": invalid[problem]},
        params_type=ParamsType.DIFF if problem == "params-type" else ParamsType.FULL,
    )

    assert aggregator.accept_model(model) is False
    result = aggregator.aggregate_model()

    assert "Rejecting client model" in caplog.text
    assert result.params_type == ParamsType.FULL
    assert result.metrics == {"accuracy": 0.8}
    for key, value in initial.items():
        np.testing.assert_array_equal(result.params[key], value)


def test_custom_aggregator_template_carries_weighted_metrics():
    import numpy as np

    from nvflare.apis.dxo import MetaKey
    from nvflare.app_common.abstract.fl_model import FLModel

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()

    aggregator.accept_model(
        FLModel(
            params={"w": np.array([2.0])},
            metrics={
                "accuracy": 0.5,
                "loss": 2.0,
                "nan_metric": float("nan"),
                "flag": True,
                "numeric_string": "0.95",
            },
            meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
    )
    aggregator.accept_model(
        FLModel(
            params={"w": np.array([4.0])},
            metrics={"accuracy": 0.75, "loss": 1.0, "flag": False},
            meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 3},
        )
    )
    result = aggregator.aggregate_model()

    assert result.metrics["accuracy"] == pytest.approx((0.5 * 1 + 0.75 * 3) / 4)
    assert result.metrics["loss"] == pytest.approx((2.0 * 1 + 1.0 * 3) / 4)
    assert result.metrics["flag"] == pytest.approx(0.25)
    assert "nan_metric" not in result.metrics
    assert "numeric_string" not in result.metrics


def test_custom_aggregator_template_disables_metrics_when_any_client_omits_them(caplog):
    import numpy as np

    from nvflare.apis.dxo import MetaKey
    from nvflare.app_common.abstract.fl_model import FLModel

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()

    aggregator.accept_model(
        FLModel(
            params={"w": np.array([2.0])},
            metrics={"accuracy": 0.5},
            meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
    )
    aggregator.accept_model(
        FLModel(params={"w": np.array([4.0])}, metrics=None, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 3})
    )
    result = aggregator.aggregate_model()

    assert result.params["w"][0] == pytest.approx(3.5)
    assert result.metrics is None
    assert "accepted client model omitted FLModel.metrics" in caplog.text


def test_custom_aggregator_template_uses_per_key_metric_denominators():
    import numpy as np

    from nvflare.apis.dxo import MetaKey
    from nvflare.app_common.abstract.fl_model import FLModel

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()

    aggregator.accept_model(
        FLModel(
            params={"w": np.array([2.0])},
            metrics={"accuracy": 0.5, "loss": 2.0},
            meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
    )
    aggregator.accept_model(
        FLModel(
            params={"w": np.array([4.0])},
            metrics={"accuracy": 0.75},
            meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 3},
        )
    )
    result = aggregator.aggregate_model()

    assert result.metrics["accuracy"] == pytest.approx((0.5 * 1 + 0.75 * 3) / 4)
    assert result.metrics["loss"] == pytest.approx(2.0)


def test_custom_aggregator_template_keeps_extreme_weighted_metrics_finite():
    import math

    import numpy as np

    from nvflare.apis.dxo import MetaKey
    from nvflare.app_common.abstract.fl_model import FLModel

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()

    for score in (1e308, -1e308):
        aggregator.accept_model(
            FLModel(
                params={"w": np.array([0.0])},
                metrics={"score": score},
                meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1e308},
            )
        )
    result = aggregator.aggregate_model()

    assert math.isfinite(result.metrics["score"])
    assert result.metrics["score"] == pytest.approx(0.0)


def test_custom_aggregator_template_keeps_extreme_weighted_params_finite():
    import math

    import numpy as np

    from nvflare.apis.dxo import MetaKey
    from nvflare.app_common.abstract.fl_model import FLModel

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()

    for value in (0.5, 0.9):
        aggregator.accept_model(
            FLModel(
                params={"w": np.array([value])},
                meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1e308},
            )
        )
    result = aggregator.aggregate_model()

    assert math.isfinite(result.params["w"][0])
    assert result.params["w"][0] == pytest.approx(0.7)


def test_custom_aggregator_template_materializes_lazy_disk_offload_refs():
    # With enable_tensor_disk_offload=True, params can arrive as lazy references
    # exposing materialize() instead of in-memory arrays. The template must
    # materialize before the weighted-sum math rather than doing value * weight
    # on the ref (which would raise TypeError).
    import numpy as np

    from nvflare.apis.dxo import MetaKey
    from nvflare.app_common.abstract.fl_model import FLModel

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()

    class _LazyRef:
        def __init__(self, array):
            self._array = array

        def materialize(self):
            return self._array

        def __mul__(self, other):  # pragma: no cover - must never be reached
            raise TypeError("lazy ref must be materialized before weighted math")

    aggregator.accept_model(FLModel(params={"w": _LazyRef(np.array([2.0]))}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1}))
    aggregator.accept_model(FLModel(params={"w": _LazyRef(np.array([4.0]))}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 3}))
    result = aggregator.aggregate_model()

    # (2*1 + 4*3) / (1 + 3) = 3.5, computed on the materialized arrays.
    assert result.params["w"][0] == pytest.approx(3.5)


def test_custom_aggregator_template_accepts_disk_backed_torch_mapping(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    from nvflare.app_common.abstract.fl_model import FLModel
    from nvflare.app_opt.pt.lazy_tensor_dict import LazyTensorDict

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    storage = tmp_path / "offload"
    storage.mkdir()
    weights = storage / "weights.safetensors"
    safetensors.save_file({"w": torch.tensor([3.0])}, str(weights))
    params = LazyTensorDict({"w": (str(weights), "w")}, str(storage))
    aggregator = module.WeightedAggregator()
    try:
        assert aggregator.accept_model(FLModel(params=params)) is True
        result = aggregator.aggregate_model()
    finally:
        params.cleanup()

    torch.testing.assert_close(result.params["w"], torch.tensor([3.0]))


def test_custom_aggregator_template_averages_per_key_with_mismatched_keys():
    # A parameter present in only one client is averaged over just that client's
    # weight (not diluted), and a key missing from the first client does not
    # raise KeyError.
    import numpy as np

    from nvflare.apis.dxo import MetaKey
    from nvflare.app_common.abstract.fl_model import FLModel

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()

    aggregator.accept_model(FLModel(params={"shared": np.array([2.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1}))
    aggregator.accept_model(
        FLModel(
            params={"shared": np.array([4.0]), "only_b": np.array([9.0])},
            meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 3},
        )
    )
    result = aggregator.aggregate_model()

    # shared: (2*1 + 4*3)/(1+3) = 3.5 ; only_b: 9 present only in client B -> 9.0
    assert result.params["shared"][0] == pytest.approx(3.5)
    assert result.params["only_b"][0] == pytest.approx(9.0)


@pytest.mark.parametrize(
    "bad_steps",
    [
        -5,
        0,
        float("nan"),
        float("inf"),
        "abc",
        True,
        None,
        pytest.param(10**10000, id="oversized-int"),
        pytest.param(_FloatOverflow(), id="overflow"),
    ],
)
def test_custom_aggregator_template_falls_back_to_unit_weight_for_bad_step_counts(bad_steps):
    # Negative / non-finite / non-numeric / bool / missing / overflowing step
    # metadata must fall back to weight 1.0 (never corrupt or crash the average).
    import numpy as np

    from nvflare.apis.dxo import MetaKey
    from nvflare.app_common.abstract.fl_model import FLModel

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()

    meta = {} if bad_steps is None else {MetaKey.NUM_STEPS_CURRENT_ROUND: bad_steps}
    aggregator.accept_model(FLModel(params={"w": np.array([2.0])}, meta=meta))
    aggregator.accept_model(FLModel(params={"w": np.array([4.0])}, meta=meta))
    result = aggregator.aggregate_model()

    # Both weights coerced to 1.0 -> plain mean (2 + 4) / 2 = 3.0.
    assert result.params["w"][0] == pytest.approx(3.0)


def test_custom_aggregator_template_resets_between_rounds():
    import numpy as np

    from nvflare.app_common.abstract.fl_model import FLModel

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()

    aggregator.accept_model(FLModel(params={"w": np.array([1.0])}))
    aggregator.aggregate_model()

    # aggregate_model resets stats; a second aggregate with no accepts must fail.
    with pytest.raises(RuntimeError):
        aggregator.aggregate_model()


def test_lightning_eval_template_validates_metrics_without_metadata_override():
    torch = pytest.importorskip("torch")
    pl = pytest.importorskip("pytorch_lightning")
    from torch.utils.data import DataLoader, TensorDataset

    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")

    class ToyLightning(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(4, 2)

        def forward(self, x):
            return self.layer(x)

        def validation_step(self, batch, batch_idx):
            features, labels = batch
            loss = torch.nn.functional.cross_entropy(self(features), labels)
            self.log("val_loss", loss, on_step=False, on_epoch=True)
            self.log("neg_val_loss", -loss, on_step=False, on_epoch=True)
            return loss

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.01)

    loader = DataLoader(TensorDataset(torch.randn(6, 4), torch.randint(0, 2, (6,))), batch_size=3)
    trainer = pl.Trainer(logger=False, enable_checkpointing=False, enable_progress_bar=False, devices=1)

    model = ToyLightning()
    metrics = module.validate_global_model(trainer, model, dataloaders=loader)

    assert "val_loss" in metrics
    assert metrics["neg_val_loss"] == pytest.approx(-metrics["val_loss"])
    assert not hasattr(model, "__fl_meta__")


def test_lightning_template_eval_only_mode_skips_training():
    # FedEval / evaluation-only: main(evaluate_only=True) must validate but never
    # call trainer.fit, so a converted eval-only job does not train.
    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")

    calls = []

    class _FakeTrainer:
        callback_metrics = {"val_loss": 0.1}

        def validate(self, *a, **k):
            calls.append("validate")
            return [{"val_loss": 0.1}]

        def fit(self, *a, **k):
            calls.append("fit")

    fake = _FakeTrainer()

    class _FakeModel:
        pass

    import types

    fake_flare = types.SimpleNamespace(
        patch=lambda trainer: None,
        receive=lambda: None,
        _running=[True, False],
        is_running=lambda: fake_flare._running.pop(0) if fake_flare._running else False,
    )
    module.flare = fake_flare  # patch the module-level flare handle

    try:
        module.main(
            model=_FakeModel(),
            datamodule=object(),
            trainer_factory=lambda: fake,
            # Preserve the established fourth-positional algorithm contract.
            recipe_algorithm="fedeval",
            evaluate_only=True,
        )
    finally:
        pass

    assert "validate" in calls
    assert "fit" not in calls


@pytest.mark.parametrize("recipe_algorithm", ["fedavg", "fedce", "fedopt", "fedprox", "scaffold", "swarm", "cyclic"])
def test_lightning_template_rejects_eval_only_training_recipe(recipe_algorithm):
    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")

    with pytest.raises(ValueError, match="only with FedEval"):
        module.main(
            model=object(),
            datamodule=object(),
            trainer_factory=lambda: pytest.fail("trainer must not be created"),
            recipe_algorithm=recipe_algorithm,
            evaluate_only=True,
        )


def test_lightning_template_requires_eval_only_for_fedeval():
    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")

    with pytest.raises(ValueError, match="FedEval requires evaluate_only=True"):
        module.main(
            model=object(),
            datamodule=object(),
            trainer_factory=lambda: pytest.fail("trainer must not be created"),
            recipe_algorithm="fedeval",
        )


def test_lightning_template_preserves_fourth_positional_cyclic_algorithm():
    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")
    calls = []

    class _FakeTrainer:
        def validate(self, *args, **kwargs):
            calls.append("validate")
            return [{"accuracy": 0.5}]

        def fit(self, *args, **kwargs):
            calls.append("fit")

    fake_flare = types.SimpleNamespace(
        patch=lambda trainer: None,
        receive=lambda: None,
        _running=[True, False],
        is_running=lambda: fake_flare._running.pop(0) if fake_flare._running else False,
    )
    module.flare = fake_flare

    module.main(object(), object(), _FakeTrainer, "cyclic")

    assert calls == ["fit"]


def test_lightning_template_preserves_fourth_positional_fedeval_algorithm():
    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")
    calls = []

    class _FakeTrainer:
        def validate(self, *args, **kwargs):
            calls.append("validate")
            return [{"accuracy": 0.5}]

        def fit(self, *args, **kwargs):
            calls.append("fit")

    fake_flare = types.SimpleNamespace(
        patch=lambda trainer: None,
        receive=lambda: None,
        _running=[True, False],
        is_running=lambda: fake_flare._running.pop(0) if fake_flare._running else False,
    )
    module.flare = fake_flare

    module.main(object(), object(), _FakeTrainer, "fedeval", True)

    assert calls == ["validate"]


def test_lightning_template_rejects_boolean_fourth_positional_algorithm():
    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")

    with pytest.raises(ValueError, match="recipe_algorithm must be one of"):
        module.main(object(), object(), lambda: pytest.fail("trainer must not be created"), True)


@pytest.mark.parametrize("recipe_algorithm", ["Cyclic", "cyclic-pt", "FedEval", True, None])
def test_lightning_template_rejects_unknown_or_non_normalized_recipe_algorithm(recipe_algorithm):
    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")

    with pytest.raises(ValueError, match="recipe_algorithm must be one of"):
        module.should_evaluate_before_train(recipe_algorithm)


@pytest.mark.parametrize(
    "recipe_algorithm, expected",
    [
        ("fedavg", True),
        ("fedce", True),
        ("fedeval", True),
        ("fedopt", True),
        ("fedprox", True),
        ("scaffold", True),
        ("swarm", True),
        ("cyclic", False),
    ],
)
def test_lightning_template_derives_pre_fit_evaluation_from_recipe_algorithm(recipe_algorithm, expected):
    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")

    assert module.should_evaluate_before_train(recipe_algorithm) is expected


@pytest.mark.parametrize(
    "recipe_algorithm, expected_calls",
    [("fedavg", ["validate", "fit"]), ("cyclic", ["fit"])],
)
def test_lightning_template_skips_pre_fit_validation_only_for_cyclic(recipe_algorithm, expected_calls):
    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")
    calls = []

    class _FakeTrainer:
        def validate(self, *args, **kwargs):
            calls.append("validate")
            return [{"accuracy": 0.5}]

        def fit(self, *args, **kwargs):
            calls.append("fit")

    fake_flare = types.SimpleNamespace(
        patch=lambda trainer: None,
        receive=lambda: None,
        _running=[True, False],
        is_running=lambda: fake_flare._running.pop(0) if fake_flare._running else False,
    )
    module.flare = fake_flare

    module.main(
        model=object(),
        datamodule=object(),
        trainer_factory=_FakeTrainer,
        recipe_algorithm=recipe_algorithm,
    )

    assert calls == expected_calls


class _DummyModel:
    training = True

    def eval(self):
        self.training = False
        return self

    def train(self, mode=True):
        self.training = mode
        return self

    def __call__(self, *_args, **_kwargs):  # pragma: no cover - never reached on empty loader
        raise AssertionError("model should not be called when the loader is empty")


def test_lightning_template_does_not_rewrite_metrics_after_validation():
    """The patched callback owns pre-fit metric capture and delivery."""
    import inspect as _inspect

    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")
    module_source = _inspect.getsource(module)

    assert "make_higher_is_better" not in _inspect.signature(module.main).parameters
    assert "from nvflare.app_common.abstract.fl_model import MetaKey" not in module_source
    assert "model.__fl_meta__ =" not in module_source
    main_source = _inspect.getsource(module.main)
    assert main_source.rindex("validate_global_model(") < main_source.rindex("trainer.fit(")
