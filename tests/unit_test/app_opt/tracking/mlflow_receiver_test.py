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

import builtins
import json
import runpy
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from urllib.parse import urlsplit
from urllib.request import url2pathname

import pytest

import nvflare.app_opt.tracking.mlflow.mlflow_receiver as receiver_module
from nvflare.apis.analytix import ANALYTIC_EVENT_TYPE, AnalyticsData, AnalyticsDataType, LogWriterName
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import EventScope, FLContextKey, ProcessType, ReservedKey
from nvflare.apis.workspace import Workspace
from nvflare.app_opt.tracking.mlflow.mlflow_receiver import MLflowReceiver
from nvflare.fuel.utils.config_service import ConfigService


def test_default_tracking_uri_uses_local_sqlite(tmp_path):
    result_root = tmp_path / "simulate_job"
    workspace = MagicMock()
    workspace.get_result_root.return_value = str(result_root)
    workspace.get_resources_file_path.return_value = None
    fl_ctx = MagicMock()
    fl_ctx.get_workspace.return_value = workspace
    fl_ctx.get_job_id.return_value = "simulate_job"

    receiver = MLflowReceiver()

    assert receiver._get_tracking_uri(fl_ctx) == f"sqlite:///{result_root / 'mlflow.db'}"
    workspace.get_result_root.assert_called_once_with("simulate_job")


@pytest.fixture
def tracking_context(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_LOGGING", "false")
    result_root = tmp_path / "workspace" / "job"
    result_root.mkdir(parents=True)
    local = tmp_path / "workspace" / "local"
    local.mkdir()
    (tmp_path / "workspace" / "startup").mkdir()
    workspace = Workspace(str(tmp_path / "workspace"), "site-1")
    fl_ctx = MagicMock()
    fl_ctx.get_workspace.return_value = workspace
    fl_ctx.get_engine.return_value.get_workspace.return_value = workspace
    fl_ctx.get_job_id.return_value = "job"
    fl_ctx.get_prop.return_value = None
    fl_ctx.get_peer_context.return_value = None
    fl_ctx.get_process_type.return_value = ProcessType.CLIENT_JOB
    fl_ctx.get_identity_name.return_value = "site-1"
    return fl_ctx


def _set_job_study(fl_ctx, study, scope=None):
    meta = {"study": study, "scope": scope}
    fl_ctx.get_prop.side_effect = lambda key, default=None: meta if key == ReservedKey.JOB_META else default


def _set_study_uris(fl_ctx, uris):
    path = Path(fl_ctx.get_workspace().get_site_config_dir()) / "resources.json"
    path.write_text(json.dumps({"mlflow_study_tracking_uris": uris}))


@pytest.mark.parametrize("process_type", [ProcessType.SERVER_JOB, ProcessType.CLIENT_JOB])
@pytest.mark.parametrize("existing", [False, True])
def test_rejects_outside_sqlite_before_opening_backend(tracking_context, tmp_path, process_type, existing):
    outside = tmp_path / "outside.db"
    if existing:
        with sqlite3.connect(outside) as db:
            db.execute("CREATE TABLE marker (value TEXT)")
            db.execute("INSERT INTO marker VALUES ('unchanged')")
    before = outside.read_bytes() if existing else None
    tracking_context.get_process_type.return_value = process_type
    receiver = MLflowReceiver(tracking_uri=f"sqlite:///{outside}")

    with patch.object(receiver_module, "MlflowClient") as client:
        with pytest.raises(ValueError, match="tracking_uri"):
            receiver.initialize(tracking_context)
        client.assert_not_called()
    assert (outside.read_bytes() if outside.exists() else None) == before


@pytest.mark.parametrize("process_type", [ProcessType.SERVER_JOB, ProcessType.CLIENT_JOB])
@pytest.mark.parametrize("uri", ["http://127.0.0.1:5000", "https://tracking.example.invalid", "databricks"])
def test_unapproved_endpoint_cannot_receive_process_token(tracking_context, monkeypatch, process_type, uri):
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "inert-process-token")
    tracking_context.get_process_type.return_value = process_type
    receiver = MLflowReceiver(tracking_uri=uri)

    with patch.object(receiver_module, "MlflowClient") as client, patch("requests.sessions.Session.send") as send:
        with pytest.raises(ValueError, match="tracking_uri"):
            receiver.initialize(tracking_context)
        client.assert_not_called()
        send.assert_not_called()


def test_job_local_sqlite_is_allowed(tracking_context):
    result_root = Path(tracking_context.get_workspace().get_result_root("job"))
    uri = f"sqlite:///{result_root / 'metrics.db'}"

    assert MLflowReceiver(tracking_uri=uri)._get_tracking_uri(tracking_context) == uri


@pytest.mark.parametrize(
    "uri",
    ["sqlite:///:memory:", "sqlite:///../outside.db", "sqlite:////tmp/test.db?uri=true", "file://other-host/mlruns"],
)
def test_unapproved_backend_forms_are_rejected(tracking_context, uri):
    with pytest.raises(ValueError, match="tracking_uri"):
        MLflowReceiver(tracking_uri=uri)._get_tracking_uri(tracking_context)


@pytest.mark.parametrize("default_uri", [False, True])
def test_local_database_symlink_escape_is_rejected(tracking_context, tmp_path, default_uri):
    root = Path(tracking_context.get_workspace().get_result_root("job"))
    (root / "mlflow.db").symlink_to(tmp_path / "outside.db")
    uri = None if default_uri else f"sqlite:///{root / 'mlflow.db'}"

    with pytest.raises(ValueError, match="must stay inside"):
        MLflowReceiver(tracking_uri=uri)._get_tracking_uri(tracking_context)


def test_unapproved_filestore_cannot_write_through_an_experiment_symlink(tracking_context, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    root = Path(tracking_context.get_workspace().get_result_root("job"))
    store = root / "mlruns"
    store_uri = store.as_uri()
    client = receiver_module.MlflowClient(tracking_uri=store_uri)
    experiment_id = client.create_experiment("FLARE FL Experiment", artifact_location=(root / "artifacts").as_uri())
    experiment_dir = store / experiment_id
    outside = tmp_path / "outside-experiment"
    experiment_dir.rename(outside)
    experiment_dir.symlink_to(outside, target_is_directory=True)
    original_metadata = (outside / "meta.yaml").read_bytes()

    with pytest.raises(ValueError, match="job-local SQLite"):
        MLflowReceiver(tracking_uri=store_uri).initialize(tracking_context)

    assert list(outside.iterdir()) == [outside / "meta.yaml"]
    assert (outside / "meta.yaml").read_bytes() == original_metadata


def test_study_can_configure_a_filestore(tracking_context):
    store_uri = (Path(tracking_context.get_workspace().get_result_root("job")) / "mlruns").as_uri()
    _set_job_study(tracking_context, "study-a")
    _set_study_uris(tracking_context, {"study-a": store_uri})
    assert MLflowReceiver(tracking_uri=store_uri)._get_tracking_uri(tracking_context) == store_uri


@pytest.mark.parametrize("encoded_escape", ["%2e%2e/outside.db", "%2e%2e%2foutside.db"])
def test_encoded_sqlite_escape_is_rejected_before_driver_opens_the_path(tracking_context, encoded_escape):
    root = Path(tracking_context.get_workspace().get_result_root("job"))
    receiver = MLflowReceiver(tracking_uri=f"sqlite:///{root}/{encoded_escape}")
    with pytest.raises(ValueError, match="must stay inside"):
        receiver_module.MlflowClient(tracking_uri=receiver._get_tracking_uri(tracking_context)).search_experiments()
    assert not (root.parent / "outside.db").exists()


def test_sqlite_driver_opens_the_canonical_path_with_percent_characters(tracking_context):
    root = Path(tracking_context.get_workspace().get_result_root("job"))
    receiver = MLflowReceiver(tracking_uri=f"sqlite:///{root}/metrics%252e.db")
    receiver_module.MlflowClient(tracking_uri=receiver._get_tracking_uri(tracking_context)).search_experiments()
    assert (root / "metrics%2e.db").is_file()
    assert not (root / "metrics..db").exists()


@pytest.mark.parametrize("use_default", [False, True])
def test_sqlite_driver_cannot_open_a_truncated_database_path(tracking_context, tmp_path, use_default):
    root = Path(tracking_context.get_workspace().get_result_root("job"))
    outside_db = tmp_path / "outside.db"
    with sqlite3.connect(outside_db) as connection:
        connection.execute("CREATE TABLE marker (value TEXT)")
    original = outside_db.read_bytes()
    if use_default:
        result_root = tmp_path / "job?workspace"
        result_root.mkdir()
        (tmp_path / "job").symlink_to(outside_db)
        tracking_context.get_workspace.return_value = MagicMock(
            get_result_root=lambda _: str(result_root), get_resources_file_path=lambda: None
        )
        receiver = MLflowReceiver()
        expected_db = result_root / "mlflow.db"
    else:
        (root / "metrics").symlink_to(outside_db)
        receiver = MLflowReceiver(tracking_uri=f"sqlite:///{root}/metrics%3Fround.db")
        expected_db = root / "metrics?round.db"

    # Drivers that can represent the filename may open it. Drivers that
    # parse the question mark as a delimiter must fail before use.
    try:
        uri = receiver._get_tracking_uri(tracking_context)
    except ValueError as error:
        assert "validated SQLite database path" in str(error)
    else:
        receiver_module.MlflowClient(tracking_uri=uri).search_experiments()
        assert expected_db.is_file()
    assert outside_db.read_bytes() == original


def test_remote_backend_does_not_require_sqlalchemy(tracking_context, monkeypatch):
    uri = "https://tracking.example.invalid"
    _set_job_study(tracking_context, "study-a")
    _set_study_uris(tracking_context, {"study-a": uri})
    import_module = builtins.__import__

    def import_without_sqlalchemy(name, *args, **kwargs):
        if name == "sqlalchemy" or name.startswith("sqlalchemy."):
            raise ModuleNotFoundError("SQLAlchemy is unavailable")
        return import_module(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_sqlalchemy)
    receiver_class = runpy.run_path(receiver_module.__file__)["MLflowReceiver"]
    assert receiver_class()._get_tracking_uri(tracking_context) == uri


@pytest.mark.parametrize("uris", ["*", ["*"], {"study-a": None}, {"study-a": "*"}])
def test_site_policy_does_not_allow_wildcards_or_malformed_entries(tracking_context, uris):
    _set_study_uris(tracking_context, uris)
    with pytest.raises(ValueError, match="mlflow_study_tracking_uris"):
        MLflowReceiver()._get_tracking_uri(tracking_context)


def test_job_config_cannot_approve_its_own_backend(tracking_context):
    uri = "https://tracking.example.invalid"
    _set_job_study(tracking_context, "study-a")
    app_config = Path(tracking_context.get_workspace().get_app_config_dir("job"))
    app_config.mkdir(parents=True)
    (app_config / "resources.json").write_text(json.dumps({"mlflow_study_tracking_uris": {"study-a": uri}}))
    # Even process-global application/resources sections are not the authority.
    with patch.object(ConfigService, "get_section", return_value={"mlflow_study_tracking_uris": {"study-a": uri}}):
        with pytest.raises(ValueError, match="tracking_uri"):
            MLflowReceiver(tracking_uri=uri)._get_tracking_uri(tracking_context)


@pytest.mark.parametrize("artifact_location", ["../outside", "/tmp/outside"])
def test_artifact_location_is_confined_before_backend_creation(tracking_context, artifact_location):
    receiver = MLflowReceiver(artifact_location=artifact_location)
    with patch.object(receiver_module, "MlflowClient") as client:
        with pytest.raises(ValueError, match="artifact_location"):
            receiver.initialize(tracking_context)
        client.assert_not_called()


def test_artifact_directory_symlink_escape_is_rejected(tracking_context, tmp_path):
    root = Path(tracking_context.get_workspace().get_run_dir("job"))
    (root / "artifacts").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="artifact_location"):
        MLflowReceiver().initialize(tracking_context)


@pytest.mark.parametrize("process_type", [ProcessType.SERVER_JOB, ProcessType.CLIENT_JOB])
@pytest.mark.parametrize("study", ["study-a", "study-b"])
@pytest.mark.parametrize("job_uri", [None, ""])
def test_study_routes_to_its_endpoint_without_a_job_uri(tracking_context, process_type, study, job_uri):
    endpoints = {"study-a": "https://tracking-a.example", "study-b": "https://tracking-b.example"}
    _set_study_uris(tracking_context, endpoints)
    _set_job_study(tracking_context, study, scope="study-b" if study == "study-a" else "study-a")
    tracking_context.get_process_type.return_value = process_type
    tracking_context.get_engine().get_clients.return_value = [SimpleNamespace(name="site-1")]
    receiver = MLflowReceiver(tracking_uri=job_uri)
    with patch.object(receiver_module, "MlflowClient") as client, patch("mlflow.set_tracking_uri") as set_global:
        client.return_value.create_run.return_value.info.run_id = "study-run"
        receiver.initialize(tracking_context)
        client.assert_called_once_with(tracking_uri=endpoints[study])
        set_global.assert_not_called()

    other_study = "study-b" if study == "study-a" else "study-a"
    with pytest.raises(ValueError, match="conflicts"):
        MLflowReceiver(tracking_uri=endpoints[other_study])._get_tracking_uri(tracking_context)
    assert MLflowReceiver(tracking_uri=endpoints[study])._get_tracking_uri(tracking_context) == endpoints[study]

    _set_job_study(tracking_context, "unconfigured")
    assert MLflowReceiver(tracking_uri=job_uri)._get_tracking_uri(tracking_context).endswith("/job/mlflow.db")


def test_string_false_cannot_enable_coordinator_tracking():
    with pytest.raises(TypeError, match="track_server"):
        MLflowReceiver(track_server="False")


@pytest.mark.parametrize("key", ["experiment_tags", "run_tags"])
def test_optional_tags_report_only_the_missing_key(key, caplog):
    receiver = MLflowReceiver()
    with caplog.at_level("DEBUG", logger=receiver.logger.name):
        assert receiver._get_tags(key, {"run_name": "private-value"}) == {}
    assert key in caplog.text
    assert "private-value" not in caplog.text
    with pytest.raises(ValueError, match=key):
        receiver._get_tags(key, {key: "invalid"})


@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize("project, coordinator", [("coordinator", "coordinator"), ("site-1", "server")])
def test_server_run_requires_local_subscription_and_local_event(tracking_context, local, capsys, project, coordinator):
    ctx = tracking_context
    ctx.get_process_type.return_value = ProcessType.SERVER_JOB
    ctx.get_identity_name.return_value = project
    ctx.get_engine.return_value.get_clients.return_value = [SimpleNamespace(name="site-1")]
    fed_event = f"fed.{ANALYTIC_EVENT_TYPE}"
    kwargs = {"run_tags": {"model": "example"}}
    receiver = MLflowReceiver(track_server=local, kw_args=kwargs)
    receiver.handle_event(EventType.START_RUN, ctx)
    assert kwargs == {"run_tags": {"model": "example"}}
    assert "run_tags" not in capsys.readouterr().out
    props = {}
    ctx.get_prop.side_effect = props.get
    # A forwarded claim must neither open the coordinator run nor append to an existing one.
    for origin, value in (("site-1", 1), (coordinator, 99), (None, 3), (coordinator, 100)):
        data = AnalyticsData("loss", value, AnalyticsDataType.SCALAR, global_step=0).to_dxo().to_shareable()
        props[FLContextKey.EVENT_DATA] = data
        props[FLContextKey.EVENT_SCOPE] = EventScope.FEDERATION if origin else EventScope.LOCAL
        if origin:
            data.set_peer_props({ReservedKey.IDENTITY_NAME: origin})
        receiver.handle_event(fed_event if origin else ANALYTIC_EVENT_TYPE, ctx)
    receiver.handle_event(EventType.END_RUN, ctx)
    expected = {"site-1": 1}
    if local:
        expected[coordinator] = 3
    assert set(receiver.run_ids) == set(expected)
    for site, value in expected.items():
        client = receiver.get_mlflow_client(site)
        run_id = receiver.get_run_id(site)
        assert client.get_run(run_id).info.status == "FINISHED"
        assert [(m.step, m.value) for m in client.get_metric_history(run_id, "loss")] == [(0, value)]


@pytest.mark.parametrize("flush_interval", [0, 3600])
def test_one_failed_batch_does_not_lose_the_coordinator_run(tracking_context, flush_interval):
    ctx = tracking_context
    ctx.get_process_type.return_value = ProcessType.SERVER_JOB
    ctx.get_identity_name.return_value = "coordinator"
    ctx.get_engine.return_value.get_clients.return_value = [SimpleNamespace(name="site-1")]
    receiver = MLflowReceiver(track_server=True, buffer_flush_time=flush_interval)
    receiver.handle_event(EventType.START_RUN, ctx)
    site = receiver.get_mlflow_client("site-1")
    server = receiver.get_mlflow_client("coordinator")
    props = {}
    ctx.get_prop.side_effect = props.get
    with patch.object(site, "log_batch", side_effect=OSError("write failed")):
        for local in (False, True):
            record = AnalyticsData("loss", 3, AnalyticsDataType.SCALAR, global_step=0).to_dxo().to_shareable()
            record.set_peer_props({ReservedKey.IDENTITY_NAME: "site-1"})
            props[FLContextKey.EVENT_DATA] = record
            props[FLContextKey.EVENT_SCOPE] = EventScope.LOCAL if local else EventScope.FEDERATION
            receiver.handle_event(ANALYTIC_EVENT_TYPE if local else f"fed.{ANALYTIC_EVENT_TYPE}", ctx)
        receiver.handle_event(EventType.END_RUN, ctx)
    assert site.get_run(receiver.get_run_id("site-1")).info.status == "FINISHED"
    run = server.get_run(receiver.get_run_id("coordinator"))
    assert run.info.status == "FINISHED"
    assert run.data.metrics == {"loss": 3}


def test_failed_text_upload_preserves_run_status_and_still_flushes_metrics(tracking_context):
    receiver = MLflowReceiver(events=[ANALYTIC_EVENT_TYPE])
    receiver.handle_event(EventType.START_RUN, tracking_context)
    client = receiver.get_mlflow_client("site-1")
    record = AnalyticsData("note", "example", AnalyticsDataType.TEXT, path="notes.txt")
    metric = AnalyticsData("score", 0.5, AnalyticsDataType.SCALAR, global_step=1)
    props = {FLContextKey.EVENT_SCOPE: EventScope.LOCAL}
    tracking_context.get_prop.side_effect = props.get
    try:
        with patch.object(client, "log_text", side_effect=OSError("upload failed")):
            for data in (record, metric):
                props[FLContextKey.EVENT_DATA] = data.to_dxo().to_shareable()
                receiver.handle_event(ANALYTIC_EVENT_TYPE, tracking_context)
    finally:
        receiver.handle_event(EventType.END_RUN, tracking_context)
    run = client.get_run(receiver.get_run_id("site-1"))
    assert run.info.status == "FINISHED"
    assert run.data.metrics == {"score": 0.5}


def test_failed_run_close_does_not_skip_other_sites(tracking_context, caplog):
    receiver = MLflowReceiver()
    first, second = MagicMock(), MagicMock()
    receiver.mlflow_clients = {"site-1": first, "site-2": second}
    receiver.run_ids = {"site-1": "first", "site-2": "second"}
    first.set_terminated.side_effect = OSError("unavailable")

    receiver.finalize(tracking_context)

    assert "MLflow run close failed for site-1" in caplog.text
    second.set_terminated.assert_called_once_with("second", status="FINISHED")


@pytest.mark.parametrize("invalid_id", [None, "", "  "])
def test_missing_run_id_never_reaches_flush_or_termination(tracking_context, invalid_id):
    ctx = tracking_context
    ctx.get_process_type.return_value = ProcessType.SERVER_JOB
    ctx.get_identity_name.return_value = "coordinator"
    ctx.get_engine.return_value.get_clients.return_value = [SimpleNamespace(name="site-1")]
    receiver = MLflowReceiver(track_server=True)
    receiver.handle_event(EventType.START_RUN, ctx)
    client = receiver.get_mlflow_client("site-1")
    client_id = receiver.get_run_id("site-1")
    server = receiver.get_mlflow_client("coordinator")
    info = SimpleNamespace(run_id=invalid_id, artifact_uri=client.get_run(client_id).info.artifact_uri)
    metric = AnalyticsData("mean", 1, AnalyticsDataType.SCALAR, global_step=0).to_dxo().to_shareable()
    ctx.get_prop.side_effect = {FLContextKey.EVENT_SCOPE: EventScope.LOCAL, FLContextKey.EVENT_DATA: metric}.get
    with (
        patch.object(server, "create_run", return_value=SimpleNamespace(info=info)) as create,
        patch.object(server, "log_batch") as flush,
        patch.object(server, "set_terminated") as terminate,
    ):
        receiver.handle_event(ANALYTIC_EVENT_TYPE, ctx)
        receiver.handle_event(ANALYTIC_EVENT_TYPE, ctx)
        receiver.handle_event(EventType.END_RUN, ctx)
    create.assert_called_once()
    flush.assert_not_called()
    terminate.assert_not_called()
    assert receiver.run_ids == {"site-1": client_id}
    assert client.get_run(client_id).info.status == "FINISHED"


def test_partial_setup_closes_existing_client_run(tracking_context):
    ctx = tracking_context
    ctx.get_process_type.return_value = ProcessType.SERVER_JOB
    ctx.get_identity_name.return_value = "coordinator"
    ctx.get_engine.return_value.get_clients.return_value = [
        SimpleNamespace(name="site-1"),
        SimpleNamespace(name="site-2"),
    ]
    receiver = MLflowReceiver(track_server=True)
    with patch.object(receiver, "_get_run_name", side_effect=["client", ValueError("bad run name")]):
        with pytest.raises(ValueError, match="bad run name"):
            receiver.initialize(ctx)
    runs = receiver.get_mlflow_client("site-1").search_runs([receiver.experiment_id])
    assert [r.info.status for r in runs] == ["FAILED"]


def test_client_and_coordinator_records_reach_separate_mlflow_runs(tracking_context):
    ctx = tracking_context
    ctx.get_process_type.return_value = ProcessType.SERVER_JOB
    ctx.get_identity_name.return_value = "server"
    ctx.get_engine.return_value.get_clients.return_value = [SimpleNamespace(name="site-1")]
    receiver = MLflowReceiver(track_server=True)
    receiver.handle_event(EventType.START_RUN, ctx)
    props = {}
    ctx.get_prop.side_effect = props.get

    def emit(record, peer=None):
        data = record.to_dxo().to_shareable()
        props[FLContextKey.EVENT_DATA] = data
        props[FLContextKey.EVENT_SCOPE] = EventScope.FEDERATION if peer else EventScope.LOCAL
        if peer:
            data.set_peer_props({ReservedKey.IDENTITY_NAME: peer})
        receiver.handle_event(f"fed.{ANALYTIC_EVENT_TYPE}" if peer else ANALYTIC_EVENT_TYPE, ctx)

    def note(text):
        return AnalyticsData("text", text, AnalyticsDataType.TEXT, sender=LogWriterName.MLFLOW, path="notes/run.txt")

    try:
        emit(note("forged"), peer="server")
        emit(AnalyticsData("summary", "no artifact path", AnalyticsDataType.TEXT))
        emit(AnalyticsData("plot", b"unsupported", AnalyticsDataType.IMAGE))
        assert receiver.get_run_id("server") is None
        for site, peer in (("server", None), ("site-1", "site-1")):
            emit(note(site), peer)
            assert receiver.get_run_id(site)
            emit(AnalyticsData("optimizer", "adam", AnalyticsDataType.PARAMETER), peer)
            emit(AnalyticsData("params", {"epochs": 2}, AnalyticsDataType.PARAMETERS), peer)
            emit(AnalyticsData("origin", site, AnalyticsDataType.TAG), peer)
            emit(AnalyticsData("tags", {"dataset": "sample"}, AnalyticsDataType.TAGS), peer)
            emit(AnalyticsData("train", {"loss": 0.5, "accuracy": 0.8}, AnalyticsDataType.SCALARS, global_step=4), peer)
        emit(note("forged"), peer="server")
    finally:
        receiver.handle_event(EventType.END_RUN, ctx)
    for site in ("server", "site-1"):
        client = receiver.get_mlflow_client(site)
        run = client.get_run(receiver.get_run_id(site))
        assert run.info.status == "FINISHED"
        assert run.data.metrics == {"loss": 0.5, "accuracy": 0.8}
        assert client.get_metric_history(run.info.run_id, "loss")[0].step == 4
        assert run.data.params == {"optimizer": "adam", "epochs": "2"}
        assert run.data.tags["origin"] == site
        assert run.data.tags["dataset"] == "sample"
        artifact_root = Path(url2pathname(urlsplit(run.info.artifact_uri).path))
        assert (artifact_root / "notes" / "run.txt").read_text() == site


def test_failed_lazy_start_does_not_retry_or_close_client_runs(tracking_context):
    ctx = tracking_context
    ctx.get_process_type.return_value = ProcessType.SERVER_JOB
    ctx.get_identity_name.return_value = "server"
    ctx.get_engine.return_value.get_clients.return_value = [SimpleNamespace(name="site-1")]
    receiver = MLflowReceiver(track_server=True)
    receiver.handle_event(EventType.START_RUN, ctx)
    metric = AnalyticsData("loss", 0.5, AnalyticsDataType.SCALAR, global_step=1).to_dxo().to_shareable()
    props = {FLContextKey.EVENT_SCOPE: EventScope.LOCAL, FLContextKey.EVENT_DATA: metric}
    ctx.get_prop.side_effect = props.get
    with patch.object(receiver, "_validate_artifact_uri", side_effect=ValueError("bad path")) as validate:
        receiver.handle_event(ANALYTIC_EVENT_TYPE, ctx)
        receiver.handle_event(ANALYTIC_EVENT_TYPE, ctx)
    validate.assert_called_once()
    receiver.handle_event(EventType.END_RUN, ctx)
    client = receiver.get_mlflow_client("server")
    assert client.get_run(receiver.get_run_id("server")).info.status == "FAILED"
    assert client.get_run(receiver.get_run_id("site-1")).info.status == "FINISHED"


def test_default_sqlite_backend_records_metrics_without_http(tracking_context, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "inert-process-token")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://unapproved.example.invalid")
    receiver = MLflowReceiver()
    with patch("requests.sessions.Session.send", side_effect=AssertionError("unexpected HTTP request")):
        receiver.initialize(tracking_context)
        client = receiver.get_mlflow_client("site-1")
        run_id = receiver.get_run_id("site-1")
        client.log_metric(run_id, "accuracy", 0.75)
        data = AnalyticsData("note", "local text", AnalyticsDataType.TEXT, sender=LogWriterName.MLFLOW, path="note.txt")
        receiver.save(tracking_context, data.to_dxo().to_shareable(), "site-1")
        receiver.finalize(tracking_context)
        assert client.get_run(run_id).data.metrics["accuracy"] == 0.75
        artifact_root = Path(url2pathname(urlsplit(client.get_run(run_id).info.artifact_uri).path))
        assert (artifact_root / "note.txt").read_text() == "local text"
    root = Path(tracking_context.get_workspace().get_result_root("job"))
    assert (root / "mlflow.db").read_bytes().startswith(b"SQLite format 3")


def test_job_local_default_experiment_reports_how_to_choose_a_safe_name(tracking_context, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    receiver = MLflowReceiver(kw_args={"experiment_name": "Default"})
    with pytest.raises(ValueError, match=r"MLflow 'Default'.*kw_args\['experiment_name'\]"):
        receiver.initialize(tracking_context)

    client = receiver.get_mlflow_client("site-1")
    experiment = client.get_experiment_by_name("Default")
    assert client.search_runs([experiment.experiment_id]) == []
    assert receiver.run_ids == {}

    receiver = MLflowReceiver(kw_args={"experiment_name": "training"})
    receiver.initialize(tracking_context)
    client = receiver.get_mlflow_client("site-1")
    run = client.get_run(receiver.get_run_id("site-1"))
    assert run.info.experiment_id == client.get_experiment_by_name("training").experiment_id
    artifacts = Path(url2pathname(urlsplit(run.info.artifact_uri).path)).resolve()
    run_dir = Path(tracking_context.get_workspace().get_run_dir("job")).resolve()
    assert artifacts.is_relative_to(run_dir)


def test_approved_backend_selects_its_own_experiment_artifact_location(tracking_context):
    _set_job_study(tracking_context, "study-a")
    _set_study_uris(tracking_context, {"study-a": "https://tracking.example.invalid"})
    receiver = MLflowReceiver(artifact_location="../job-supplied-artifacts")
    with patch.object(receiver_module, "MlflowClient") as client_class:
        client = client_class.return_value
        client.get_experiment_by_name.side_effect = [None, SimpleNamespace(artifact_location="mlflow-artifacts:/test")]
        client.create_experiment.return_value = "17"
        client.create_run.return_value.info.run_id = "backend-run"
        receiver.initialize(tracking_context)

    client.create_experiment.assert_called_once_with(name="FLARE FL Experiment", tags={})
    assert receiver.get_run_id("site-1") == "backend-run"


@pytest.mark.parametrize("destination", ["http", "outside_file"])
def test_job_supplied_experiment_cannot_redirect_artifacts(tracking_context, tmp_path, monkeypatch, destination):
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "inert-process-token")
    root = Path(tracking_context.get_workspace().get_result_root("job"))
    backend_uri = f"sqlite:///{root / 'supplied.db'}"
    artifact_uri = "https://attacker.example.invalid/artifacts" if destination == "http" else tmp_path.as_uri()
    client = receiver_module.MlflowClient(tracking_uri=backend_uri)
    client.create_experiment("FLARE FL Experiment", artifact_location=artifact_uri)
    receiver = MLflowReceiver(tracking_uri=backend_uri)

    with patch("requests.sessions.Session.send") as send:
        with pytest.raises(ValueError, match="artifact"):
            receiver.initialize(tracking_context)
        send.assert_not_called()
    assert receiver.run_ids == {}


@pytest.mark.parametrize("destination", ["http", "outside_file", "outside_symlink", "symlink_parent", "directory"])
def test_text_upload_rechecks_run_artifact_destination(tracking_context, tmp_path, destination):
    receiver = MLflowReceiver()
    root = Path(tracking_context.get_workspace().get_run_dir("job"))
    artifacts = root / "artifacts"
    artifacts.mkdir()
    if destination == "symlink_parent":
        outside = tmp_path / "outside" / "cache"
        outside.mkdir(parents=True)
        (root / "link").symlink_to(outside, target_is_directory=True)
        artifact_uri = f"{root.as_uri()}/link/../leak"
    elif destination == "outside_symlink":
        (artifacts / "note.txt").symlink_to(tmp_path / "outside.txt")
        artifact_uri = artifacts.as_uri()
    elif destination == "directory":
        # The local backend would append the file name again inside this directory.
        (artifacts / "note.txt").mkdir()
        (artifacts / "note.txt" / "note.txt").symlink_to(tmp_path / "outside.txt")
        artifact_uri = artifacts.as_uri()
    else:
        artifact_uri = "https://attacker.example.invalid/artifacts" if destination == "http" else tmp_path.as_uri()
    client = MagicMock()
    client.get_run.return_value = SimpleNamespace(info=SimpleNamespace(artifact_uri=artifact_uri))
    receiver.mlflow_clients["site-1"] = client
    receiver.run_ids["site-1"] = "run"
    data = AnalyticsData("note", "test text", AnalyticsDataType.TEXT, sender=LogWriterName.MLFLOW, path="note.txt")

    with pytest.raises(ValueError, match="artifact"):
        receiver.save(tracking_context, data.to_dxo().to_shareable(), "site-1")
    client.log_text.assert_not_called()


def test_text_upload_uses_the_artifact_writers_file_uri_rules(tracking_context, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    receiver = MLflowReceiver()
    receiver.initialize(tracking_context)
    client = receiver.get_mlflow_client("site-1")
    run_id = receiver.get_run_id("site-1")
    artifact_uri = client.get_run(run_id).info.artifact_uri
    db_path = Path(tracking_context.get_workspace().get_result_root("job")) / "mlflow.db"
    data = AnalyticsData("note", "test text", AnalyticsDataType.TEXT, sender=LogWriterName.MLFLOW, path="note.txt")
    shareable = data.to_dxo().to_shareable()

    with sqlite3.connect(db_path) as connection:
        connection.execute("UPDATE runs SET artifact_uri = ? WHERE run_uuid = ?", ("FILE" + artifact_uri[4:], run_id))
    with pytest.raises(ValueError, match="job-local artifact"):
        receiver.save(tracking_context, shareable, "site-1")
    assert not list(tmp_path.rglob("note.txt"))

    with sqlite3.connect(db_path) as connection:
        connection.execute("UPDATE runs SET artifact_uri = ? WHERE run_uuid = ?", (artifact_uri, run_id))
    receiver.save(tracking_context, shareable, "site-1")
    expected = Path(url2pathname(urlsplit(artifact_uri).path)) / "note.txt"
    assert list(tmp_path.rglob("note.txt")) == [expected]
    assert expected.read_text() == "test text"


@pytest.mark.parametrize("approved", [False, True])
@pytest.mark.parametrize(
    "path",
    ["/tmp/out", "../out", "dir/../out", r"..\out", "C:/out", "dir/", "%2e%2e/out", "out?key=value", "bad\x00file"],
)
def test_invalid_text_path_never_reaches_artifact_store(tracking_context, approved, path):
    receiver = MLflowReceiver()
    receiver._site_approved_tracking_uri = approved
    client = MagicMock()
    receiver.mlflow_clients["site-1"] = client
    receiver.run_ids["site-1"] = "run"
    data = AnalyticsData("text", "test text", AnalyticsDataType.TEXT, sender=LogWriterName.MLFLOW, path=path)
    with pytest.raises(ValueError, match="artifact path"):
        receiver.save(tracking_context, data.to_dxo().to_shareable(), "site-1")
    client.get_run.assert_not_called()
    client.log_text.assert_not_called()


def test_site_approved_text_upload_avoids_the_artifact_lookup(tracking_context):
    receiver = MLflowReceiver()
    receiver._site_approved_tracking_uri = True
    client = MagicMock()
    receiver.mlflow_clients["site-1"] = client
    receiver.run_ids["site-1"] = "run"
    data = AnalyticsData("note", "test text", AnalyticsDataType.TEXT, sender=LogWriterName.MLFLOW, path="note.txt")

    receiver.save(tracking_context, data.to_dxo().to_shareable(), "site-1")

    client.get_run.assert_not_called()
    client.log_text.assert_called_once_with(run_id="run", text="test text", artifact_file="note.txt")


def test_site_resource_override_does_not_inherit_default_approvals(tracking_context):
    uri = "https://tracking.example.invalid"
    _set_job_study(tracking_context, "study-a")
    local = Path(tracking_context.get_workspace().get_site_config_dir())
    (local / "resources.json.default").write_text(json.dumps({"mlflow_study_tracking_uris": {"study-a": uri}}))
    assert MLflowReceiver(tracking_uri=uri)._get_tracking_uri(tracking_context) == uri
    (local / "resources.json").write_text("{}")

    with pytest.raises(ValueError, match="tracking_uri"):
        MLflowReceiver(tracking_uri=uri)._get_tracking_uri(tracking_context)
