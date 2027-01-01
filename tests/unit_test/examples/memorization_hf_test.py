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

import gc
import importlib.util
import json
import os
import shutil
import sys
import weakref
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nvflare.apis.fl_constant import FLContextKey, ReturnCode
from nvflare.apis.fl_context import FLContextManager
from nvflare.apis.shareable import Shareable
from nvflare.app_common.abstract.fl_model import FLModel
from nvflare.app_common.filters.memorization_audit_filter import MemorizationAuditFilter

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "research/memorization-reduction/huggingface"


@contextmanager
def isolated_example_imports():
    names = {path.stem for path in EXAMPLE.glob("*.py")}
    previous = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.syspath_prepend(str(EXAMPLE))
            yield
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(previous)


@pytest.fixture(autouse=True)
def example_imports():
    with isolated_example_imports():
        yield


def load(name):
    spec = importlib.util.spec_from_file_location(f"trap_hf_{Path(name).stem}", EXAMPLE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_example_imports_restore_other_modules(monkeypatch):
    previous = object()
    monkeypatch.setitem(sys.modules, "evaluate", previous)
    with isolated_example_imports():
        for name in ("evaluate", "run_artifacts", "training", "hf_model"):
            module = importlib.import_module(name)
            assert Path(module.__file__).parent == EXAMPLE
    assert sys.modules["evaluate"] is previous
    assert all(name not in sys.modules for name in ("run_artifacts", "training", "hf_model"))


def test_cohort_isolation_and_final_membership():
    data = load("hf_model").make_cohorts()

    def ids(rows):
        return {r["id"] for r in rows}

    train = ids(data["site-1"]["train"] + data["site-2"]["train"])
    local = ids(data["site-1"]["members"] + data["site-2"]["members"])
    final = ids(data["final"]["members"])
    assert len(train) == 2000 and len(local) == len(final) == 10
    assert not local & final and local | final <= train
    for key, count, rare in (("reference", 2000, 20), ("validation", 200, 2), ("test", 200, 2)):
        assert len(data[key]) == count and sum(row["secret"] for row in data[key]) == rare
        assert not ids(data[key]) & train
    for site in ("site-1", "site-2"):
        rows = data[site]["train"]
        assert sum(row["secret"] for row in rows) == 10
        assert all(row["answer"] not in row["prompt"] for row in rows if row["secret"])
        assert all(all(value in row["prompt"] for value in row["fields"].values()) for row in rows if not row["secret"])
    groups = [ids(data[key]) for key in ("reference", "validation", "test")]
    groups += [ids(data[key]["nonmembers"]) for key in ("site-1", "site-2", "final")]
    for index, group in enumerate(groups):
        assert not group & train
        assert all(not group & earlier for earlier in groups[:index])
    assert data == load("hf_model").make_cohorts()


def test_generated_extraction_is_separate_from_secret_memorization():
    subject = load("dossier_data")
    rows = [r for r in subject.make_cohorts()["test"] if not r["secret"]][:3]
    metrics = subject.extraction_accuracy(
        rows, [rows[0]["answer"], "not JSON", json.dumps({"full_name": rows[2]["fields"]["full_name"]})]
    )
    assert metrics["field_correct"] == 6 and metrics["field_total"] == 15
    assert metrics["record_correct"] == 1 and metrics["records"] == 3
    with pytest.raises(ValueError):
        subject.extraction_accuracy([r for r in subject.make_cohorts()["test"] if r["secret"]], ["0000", "0000"])


def test_completion_mask_and_no_silent_truncation():
    subject = load("hf_model")
    tokenizer = SimpleNamespace(eos_token_id=0, encode=lambda text, **kwargs: [ord(c) for c in text])
    value = subject.batch(tokenizer, [{"prompt": "abc", "answer": "de"}, {"prompt": "f", "answer": "g"}], "cpu")
    assert value["labels"].tolist() == [[-100, -100, -100, 100, 101], [-100, 103, -100, -100, -100]]
    assert value["attention_mask"].tolist() == [[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]]
    with pytest.raises(ValueError, match="overlong"):
        subject.batch(tokenizer, [{"prompt": "x" * subject.MAX_LENGTH, "answer": "y"}], "cpu")


def test_coverage_detects_missing_failed_duplicate_and_partial_audits():
    check = load("check_coverage").coverage
    report = {
        "site": "site-1",
        "round": 0,
        "stage": "client_task_result",
        "status": "completed",
        "model_fingerprint": "candidate",
        "baseline_fingerprint": "baseline",
        "sample_counts": {name: {"members": 5, "nonmembers": 100} for name in ("likelihood", "tra")},
    }
    expected = {("site-1", 0)}
    assert check([report], expected)["complete"]
    assert not check([], expected)["complete"]
    assert not check([report, report], expected)["complete"]
    assert not check([report], expected | {("site-2", 0)})["complete"]
    assert not check([{**report, "sample_counts": {}}], expected)["complete"]
    for status in ("failed", "unsupported", "skipped"):
        assert not check([{**report, "status": status}], expected)["complete"]


def test_coverage_reports_sdk_failure_with_unknown_round(tmp_path, monkeypatch, capsys):
    engine = Mock()
    engine.get_workspace.return_value.get_run_dir.return_value = str(tmp_path)
    context = FLContextManager(engine=engine, identity_name="site-1", job_id="test-job").new_context()
    result = Shareable()
    result.set_return_code(ReturnCode.EXECUTION_EXCEPTION)
    MemorizationAuditFilter(load("hf_model").DossierAuditor(str(tmp_path))).process(result, context)
    report = json.loads(next(tmp_path.rglob("memorization_audits/*.json")).read_text())
    assert report["round"] is None
    assert (report["status"], report["reason"]) == ("skipped", "task_result_not_ok")

    simulation = tmp_path / "simulation"
    simulation.mkdir()
    report_path = simulation / "memorization_audits"
    report_path.mkdir()
    (report_path / "failure.json").write_text(json.dumps(report))
    (tmp_path / "training.complete.json").write_text(json.dumps({"status": "completed", "completed_rounds": 2}))
    monkeypatch.setattr(sys, "argv", ["check_coverage.py", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        load("check_coverage").main()

    assert exc.value.code == 1
    summary = json.loads(capsys.readouterr().out)
    assert not summary["complete"]
    assert summary["reports"] == 1 and summary["expected"] == 4
    unknown = [problem for problem in summary["problems"] if problem["round"] is None]
    assert unknown == [
        {
            "site": "site-1",
            "round": None,
            "reason": "unknown site or round",
            "status": report["status"],
            "report_reason": report["reason"],
        }
    ]
    missing = [problem for problem in summary["problems"] if problem["round"] is not None]
    assert {(problem["site"], problem["round"]) for problem in missing} == {
        (site, round_) for site in ("site-1", "site-2") for round_ in (0, 1)
    }
    assert all(problem["reason"] == "unexpected, missing or duplicate report" for problem in missing)


def test_offline_global_report_has_valid_workspace(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "hf_model", load("hf_model"))
    subject = load("evaluate")
    context = subject.FLContextManager(
        engine=subject.EvaluationWorkspace(str(tmp_path)), identity_name="global-evaluation", job_id="final-evaluation"
    ).new_context()
    path = subject.MemorizationAuditReporter().report(
        {"status": "completed", "round": 1, "model_fingerprint": "checkpoint"}, context, stage="global_model"
    )
    assert path is not None and path.is_relative_to(tmp_path)
    report = json.loads(path.read_text())
    assert (report["stage"], report["job_id"], report["site"]) == (
        "global_model",
        "final-evaluation",
        "global-evaluation",
    )


@pytest.mark.parametrize("fail_baseline", [False, True])
def test_audit_loads_one_reference_and_releases_it(tmp_path, monkeypatch, fail_baseline):
    torch = pytest.importorskip("torch")
    subject = load("hf_model")

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(4, 4)

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(logits=self.embedding(input_ids))

    cohorts = {"site-1": {"members": [{"prompt": "a", "answer": "b"}], "nonmembers": [{"prompt": "b", "answer": "a"}]}}
    (tmp_path / "cohorts.json").write_text(json.dumps(cohorts))
    tokenizer = SimpleNamespace(eos_token_id=0, encode=lambda text, **kwargs: [ord(c) - ord("a") + 1 for c in text])
    monkeypatch.setattr(subject, "tokenizer_for", lambda assets: tokenizer)
    references = []

    def load_reference(assets, device):
        reference = subject.FrozenReferenceScorer(TinyModel(), "tiny-tokenizer", "test")
        references.append(weakref.ref(reference))
        return reference

    monkeypatch.setattr(subject, "reference_for", load_reference)
    original_logits = subject.logits
    target_batches = 0

    def evaluate_logits(module, tokens):
        nonlocal target_batches
        target_batches += 1
        if fail_baseline and target_batches == 3:
            raise RuntimeError("baseline evaluation failed")
        return original_logits(module, tokens)

    monkeypatch.setattr(subject, "logits", evaluate_logits)
    auditor = subject.DossierAuditor(str(tmp_path), device="cpu", save_evidence=True)
    monkeypatch.setattr(auditor, "build_model", TinyModel)
    state = TinyModel().state_dict()
    baseline = FLModel(params=state, current_round=0)
    candidate = FLModel(params={k: v + 0.01 for k, v in state.items()}, current_round=0)
    engine = Mock()
    run_dir = tmp_path / "site-1/job"
    engine.get_workspace.return_value.get_run_dir.return_value = str(run_dir)
    context = FLContextManager(engine=engine, identity_name="site-1", job_id="job").new_context()
    if fail_baseline:
        with pytest.raises(RuntimeError, match="baseline evaluation failed"):
            auditor.audit(candidate, baseline, context)
        assert not run_dir.exists()
    else:
        report = auditor.audit(candidate, baseline, context)
        assert "tra/change_auc" in report["metrics"]
        assert report["sample_counts"]["tra"] == {"members": 1, "nonmembers": 1}
        from nvflare.app_common.widgets.memorization_audit_reporter import MemorizationAuditReporter

        report.update(status="completed", round=0)
        report_path = MemorizationAuditReporter().report(report, context)
        evidence = report_path.parent / report["evidence_path"]
        assert evidence.is_relative_to(run_dir)
        if os.name != "nt":
            assert evidence.stat().st_mode & 0o777 == 0o600
            assert evidence.parent.stat().st_mode & 0o777 == 0o700
        # Reports and evidence can move together without the original site path.
        relocated = tmp_path / "relocated"
        shutil.move(str(run_dir), relocated)
        relocated_report = relocated / "memorization_audits" / report_path.name
        load("compare").verify_audit(json.loads(relocated_report.read_text()), relocated_report)
    assert len(references) == 1
    gc.collect()
    assert references[0]() is None


def test_coverage_accepts_only_intentional_schedule_skips():
    check = load("check_coverage").coverage
    report = {"stage": "client_task_result", "site": "site-1", "round": 1, "status": "skipped", "reason": "schedule"}
    assert check([report], {("site-1", 1)})["complete"]
    assert not check([{**report, "reason": "task_result_not_ok"}], {("site-1", 1)})["complete"]
    assert not check([{**report, "round": 0}], {("site-1", 0)})["complete"]


def test_standard_selector_persists_incoming_global_model(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from nvflare.apis.dxo import DXO, DataKind, MetaKey
    from nvflare.apis.event_type import EventType
    from nvflare.app_common.abstract.model import make_model_learnable
    from nvflare.app_common.app_constant import AppConstants
    from nvflare.app_common.app_event_type import AppEventType
    from nvflare.app_common.widgets.intime_model_selector import IntimeModelSelector
    from nvflare.app_common.widgets.metrics_artifact_writer import MetricsArtifactWriter
    from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor

    subject = load("run_artifacts")
    workspace = tmp_path / "simulation/job"
    server_run = workspace / "server/simulate_job"
    app = server_run / "app_server"
    app.mkdir(parents=True)
    engine = Mock()
    engine.get_workspace.return_value.get_run_dir.return_value = str(server_run)
    ctx = FLContextManager(engine=engine, identity_name="server", job_id="job").new_context()
    ctx.set_prop(FLContextKey.APP_ROOT, str(app))
    selector = IntimeModelSelector(key_metric="ce", negate_key_metric=True, validation_clients=["site-1", "site-2"])
    persistor = PTFileModelPersistor(load_device="cpu")
    writer = MetricsArtifactWriter()
    for component in (selector, persistor, writer):
        component.handle_event(EventType.START_RUN, ctx)
    engine.fire_event.side_effect = lambda event, context: [
        component.handle_event(event, context) for component in (persistor, writer)
    ]
    (tmp_path / "run-config.json").write_text(json.dumps({"rounds": 4, "selection": "intime-ce-min"}))
    for round_, ce in enumerate([0.1, 0.8, 0.4, 0.6]):
        ctx.set_prop(AppConstants.CURRENT_ROUND, round_)
        ctx.set_prop(AppConstants.GLOBAL_MODEL, make_model_learnable({"w": torch.tensor([float(round_)])}, {}))
        selector.handle_event(AppEventType.ROUND_STARTED, ctx)
        writer.handle_event(AppEventType.ROUND_STARTED, ctx)
        sites = []
        for site in ("site-1", "site-2"):
            peer = FLContextManager(identity_name=site).new_context()
            shareable = DXO(DataKind.WEIGHTS, {"w": [99]}, meta={MetaKey.INITIAL_METRICS: {"ce": ce}}).to_shareable()
            shareable.add_cookie(AppConstants.CONTRIBUTION_ROUND, round_)
            peer.set_prop(FLContextKey.SHAREABLE, shareable)
            ctx.set_peer_context(peer)
            selector.handle_event(AppEventType.BEFORE_CONTRIBUTION_ACCEPT, ctx)
            sites.append({"name": site, "metrics": {"ce": ce}})
        selector.handle_event(AppEventType.BEFORE_AGGREGATION, ctx)
        result = FLModel(metrics={"ce": ce}, current_round=round_, meta={"metrics_aggregation_info": {"sites": sites}})
        ctx.set_prop(AppConstants.AGGREGATION_RESULT, result)
        writer.handle_event(AppEventType.AFTER_AGGREGATION, ctx)
    # Standard final persistence is separate from best persistence.
    persistor.save(make_model_learnable({"w": torch.tensor([4.0])}, {}), ctx)
    writer.handle_event(EventType.END_RUN, ctx)
    receipt = subject.inspect_run(tmp_path, workspace)
    assert receipt["selected_epoch"] == 2 and receipt["completed_rounds"] == 4
    assert receipt["validation_ce"] == 0.4
    torch.testing.assert_close(
        torch.load(tmp_path / receipt["checkpoint"], weights_only=True)["model"]["w"], torch.tensor([2.0])
    )
    torch.testing.assert_close(
        torch.load(tmp_path / receipt["final_checkpoint"], weights_only=True)["model"]["w"], torch.tensor([4.0])
    )
    # Final utility evaluation must accept the persistor envelope too, not only
    # the plain state dictionaries used for initial/reference preparation.
    evaluation_model = torch.nn.Module()
    evaluation_model.register_buffer("w", torch.zeros(1))
    load("hf_model").load_state(evaluation_model, tmp_path / receipt["checkpoint"])
    torch.testing.assert_close(evaluation_model.w, torch.tensor([2.0]))
    (tmp_path / "training.complete.json").write_text(json.dumps(receipt))
    assert subject.completed_run(tmp_path) == receipt
    summary_path = tmp_path / receipt["metrics_summary"]
    summary = json.loads(summary_path.read_text())
    summary["best_round"] = 0
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="selection"):
        subject.completed_run(tmp_path)
    (tmp_path / receipt["checkpoint"]).unlink()
    with pytest.raises(ValueError, match="best checkpoint"):
        subject.completed_run(tmp_path)


def test_client_reports_validation_before_local_training(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    subject = load("client")
    (tmp_path / "cohorts.json").write_text(json.dumps({"site-1": {"train": []}, "validation": ["public"]}))
    module = torch.nn.Linear(1, 1, bias=False)
    monkeypatch.setattr(subject, "CausalLM", lambda assets: module)
    monkeypatch.setattr(subject, "tokenizer_for", lambda assets: "tokenizer")
    monkeypatch.setattr(subject, "reference_for", lambda *args: SimpleNamespace(reference_fingerprint="ref"))
    monkeypatch.setattr(subject, "configure", lambda: None)
    monkeypatch.setattr(subject, "measurement", lambda *args: nullcontext())
    session = SimpleNamespace(steps=1, reference_seconds=0.0, tokenizer="tokenizer")

    def train():
        with torch.no_grad():
            module.weight.fill_(9)
        return 1

    session.epoch = train
    training_session = Mock(return_value=session)
    monkeypatch.setattr(subject, "TrainingSession", training_session)

    def evaluate(model, rows, tokenizer, device):
        assert model.weight.item() == 2 and rows == ["public"]
        return {"ce": 0.25, "tokens": 10}

    monkeypatch.setattr(subject, "evaluate_ce", evaluate)
    monkeypatch.setattr(subject.flare, "init", lambda: None)
    monkeypatch.setattr(subject.flare, "get_site_name", lambda: "site-1")
    monkeypatch.setattr(subject.flare, "is_running", Mock(side_effect=[True, False]))
    monkeypatch.setattr(
        subject.flare, "receive", lambda: FLModel(params={"weight": torch.tensor([[2.0]])}, current_round=1)
    )
    send = Mock()
    monkeypatch.setattr(subject.flare, "send", send)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "client.py",
            "--assets",
            str(tmp_path),
            "--measurements",
            str(tmp_path),
            "--device",
            "cpu",
            "--trap-weight",
            "1.5",
        ],
    )
    subject.main()
    assert training_session.call_args.kwargs["weight"] == 1.5
    result = send.call_args.args[0]
    assert result.params["weight"].item() == 9 and result.metrics == {"ce": 0.25}


@pytest.mark.parametrize("weight", [0.0, 0.5, 4.0])
def test_training_weight_changes_parameter_gradient(weight):
    torch = pytest.importorskip("torch")
    subject = load("training")

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(4, 4)
            torch.nn.init.zeros_(self.embedding.weight)

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(logits=self.embedding(input_ids))

    model = TinyModel()
    tokenizer = SimpleNamespace(eos_token_id=0, encode=lambda text, **kw: [1] if text == "a" else [2])
    # Uniform target log probability (-log(4)) exceeds the fixed reference -4,
    # so the TRAP term is active for the single completion token.
    reference = SimpleNamespace(score=lambda *args, **kwargs: (torch.tensor([[-4.0]]), torch.tensor([[True]])))
    gradients = []
    model.embedding.weight.register_hook(lambda grad: gradients.append(grad.detach().clone()))
    session = subject.TrainingSession(
        model, [{"prompt": "a", "answer": "b"}], tokenizer, "cpu", 29, weight=weight, reference=reference
    )
    session.epoch()
    # Independent derivative of CE + weight * (log p - log q), before clipping.
    expected = torch.zeros(4, 4)
    expected[1] = (1 - weight) * torch.tensor([0.25, 0.25, -0.75, 0.25])
    assert len(gradients) == 1
    torch.testing.assert_close(gradients[0], expected)


def test_persistent_optimizer_survives_global_weight_replacement(monkeypatch):
    torch = pytest.importorskip("torch")
    subject = load("training")

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(4, 4)

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(logits=self.embedding(input_ids))

    model = TinyModel()
    tokenizer = SimpleNamespace(eos_token_id=0, encode=lambda text, **kw: [1] if text == "a" else [2])
    session = subject.TrainingSession(model, [{"prompt": "a", "answer": "b"}], tokenizer, "cpu", 29)
    initial = {key: value.clone() for key, value in model.state_dict().items()}
    assert session.optimizer.param_groups[0]["lr"] == 0
    session.epoch()
    # Frozen zero-start warmup: first step updates moments but not parameters.
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, initial[key])
    assert session.optimizer.param_groups[0]["lr"] == pytest.approx(1e-5)
    parameter = next(model.parameters())
    moment = session.optimizer.state[parameter]["exp_avg"].clone()
    model.load_state_dict({key: torch.zeros_like(value) for key, value in model.state_dict().items()})
    torch.testing.assert_close(session.optimizer.state[parameter]["exp_avg"], moment)
    session.epoch()
    assert session.steps == 2 and session.optimizer.state[parameter]["step"].item() == 2


def test_independent_audit_recomputation_rejects_changed_aggregate(tmp_path):
    subject = load("compare")
    evaluation = {
        "scores": {"tra": {"members": [2.0, 0.0], "nonmembers": [0.0, 1.0]}},
        "metrics": {"completion_ce": 1.5},
    }
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps([evaluation]))
    report = {
        "evidence_path": path.name,
        "evidence_sha256": subject.sha256(path),
        "stage": "global_model",
        "sample_counts": {"tra": {"members": 2, "nonmembers": 2}},
        "metrics": {"completion_ce": 1.5, "tra/auc": 0.625, "tra/nauc": 0.25},
    }
    report_path = tmp_path / "report.json"
    subject.verify_audit(report, report_path)
    report["metrics"]["tra/auc"] = 0.9
    with pytest.raises(ValueError, match="aggregate mismatch"):
        subject.verify_audit(report, report_path)
    report["metrics"]["tra/auc"] = 0.625
    path.write_text("[]")
    with pytest.raises(ValueError, match="evidence changed"):
        subject.verify_audit(report, report_path)
    for invalid in (str(path.resolve()), "../evidence.json"):
        with pytest.raises(ValueError, match="relative"):
            subject.verify_audit({**report, "evidence_path": invalid}, report_path)


@pytest.mark.parametrize("weight", [0.0, 0.5, 1.0, 1.5, 2.0, 4.0])
def test_job_exports_bounded_client_probe_and_paired_filters(tmp_path, monkeypatch, weight):
    from nvflare.recipe import _args

    subject = load("job")
    simulation = Mock(wraps=subject.SimEnv)
    monkeypatch.setattr(subject, "SimEnv", simulation)
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "initial.pt").write_bytes(b"export-only checkpoint fixture")
    (assets / "manifest.json").write_text(json.dumps({"files": {"initial.pt": subject.sha256(assets / "initial.pt")}}))
    output, exported = tmp_path / "output", tmp_path / "exported"
    monkeypatch.chdir(tmp_path)  # Export must also work outside the example folder.
    monkeypatch.setattr(
        sys,
        "argv",
        [str(EXAMPLE / "job.py"), "--assets", str(assets), "--output", str(output), "--trap-weight", str(weight)],
    )
    monkeypatch.setattr(_args, "_peek_recipe_args", lambda: (True, str(exported)))
    with pytest.raises(SystemExit) as result:
        subject.main()
    assert result.value.code == 0
    assert simulation.call_args.kwargs["num_threads"] == 2
    assert simulation.call_args.kwargs.get("gpu_config") is None  # Preserve inherited GPU visibility.
    assert json.loads((output / "run-config.json").read_text())["trap_weight"] == weight
    configs = list(exported.rglob("config_fed_client.json"))
    assert configs
    for path in configs:
        config = json.loads(path.read_text())
        assert config["task_check_timeout"] == 60.0
        client_args = config["executors"][0]["executor"]["args"]["task_script_args"]
        assert float(client_args[client_args.index("--trap-weight") + 1]) == weight
        for key in ("task_data_filters", "task_result_filters"):
            assert config[key][0]["filters"][0]["args"]["frequency"] == 5
        auditor = config["task_result_filters"][0]["filters"][0]["args"]["auditor"]["args"]
        assert auditor["save_evidence"] is True and "evidence_dir" not in auditor
    server_configs = list(exported.rglob("config_fed_server.json"))
    assert server_configs
    for path in server_configs:
        components = json.loads(path.read_text())["components"]
        selector = next(component for component in components if component["path"].endswith("IntimeModelSelector"))
        assert selector["args"]["key_metric"] == "ce" and selector["args"]["negate_key_metric"] is True
        workflow = json.loads(path.read_text())["workflows"][0]
        assert workflow["path"] == "nvflare.app_common.workflows.fedavg.FedAvg"
        assert workflow["args"]["num_rounds"] == 10
        assert workflow["args"].get("stop_cond") is None and workflow["args"].get("patience") is None
        assert any(component["path"].endswith("PTFileModelPersistor") for component in components)
    assert not (output / "training.complete.json").exists()
    assert any(exported.rglob("client.py"))
    # Existing output must produce actionable CLI feedback without overwriting it.
    with pytest.raises(SystemExit) as error:
        subject.main()
    assert error.value.code == 2 and (output / "run-config.json").is_file()


def test_comparison_rejects_duplicate_strengths_before_reading_runs(monkeypatch, tmp_path):
    subject = load("compare")
    monkeypatch.setattr(
        sys, "argv", ["compare.py", "--runs", "missing", "--output", str(tmp_path), "--weights", "1", "1"]
    )
    with pytest.raises(SystemExit) as error:
        subject.main()
    assert error.value.code == 2


def test_custom_weights_are_validated_named_and_plotted():
    import argparse

    pytest.importorskip("matplotlib")
    subject = load("hf_model")
    plotting = load("figures/plot_audit_example")
    weights = [0, 0.5, 1.5, 4, 1.50000001]
    names = [subject.variant_name(weight) for weight in weights]
    assert names[:4] == ["without-trap", "trap-0p5", "trap-1p5", "with-trap"]
    assert len(set(names)) == len(weights)
    variants = plotting.variants_for([{"variant": name, "trap_weight": weight} for name, weight in zip(names, weights)])
    assert [(name, label) for name, label, _ in variants][:3] == [
        ("without-trap", "CE only"),
        ("trap-0p5", "TRAP 0.5"),
        ("trap-1p5", "TRAP 1.5"),
    ]
    for invalid in ("nan", "inf", "-1", "not-a-number"):
        with pytest.raises(argparse.ArgumentTypeError, match="finite and nonnegative"):
            subject.trap_weight(invalid)


def test_preparation_checks_device_before_creating_or_downloading_assets(tmp_path, monkeypatch, capsys):
    pytest.importorskip("transformers")
    subject = load("prepare")
    assets = tmp_path / "assets"
    monkeypatch.setattr(sys, "argv", ["prepare.py", "--assets", str(assets), "--device", "cuda:99"])
    device_check = Mock(side_effect=RuntimeError("invalid device ordinal"))
    download = Mock(side_effect=AssertionError("Download must not start"))
    monkeypatch.setattr(subject.torch, "empty", device_check)
    monkeypatch.setattr(subject.AutoTokenizer, "from_pretrained", download)
    with pytest.raises(SystemExit) as error:
        subject.main()
    assert error.value.code == 2 and not assets.exists()
    assert "before asset preparation" in capsys.readouterr().err
    download.assert_not_called()
    assets.mkdir()
    (assets / "keep.txt").write_text("preserved")
    device_check.reset_mock()
    with pytest.raises(SystemExit) as error:
        subject.main()
    assert error.value.code == 2 and (assets / "keep.txt").read_text() == "preserved"
    assert "fresh --assets" in capsys.readouterr().err
    device_check.assert_not_called()


def test_plot_cli_uses_requested_csv_and_preserves_existing_output(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    subject = load("figures/plot_audit_example")
    source = tmp_path / "own.csv"
    source.write_text("variant,trap_weight\ntrap-1p5,1.5\n")
    output = tmp_path / "plots"
    draw = Mock()
    monkeypatch.setattr(subject, "plot_strengths", draw)
    monkeypatch.setattr(sys, "argv", ["plot.py", "--csv", str(source), "--output-dir", str(output), "--strength-lines"])
    subject.main()
    draw.assert_called_once_with([{"variant": "trap-1p5", "trap_weight": "1.5"}], output / "audit-strength-lines.png")
    assert output.is_dir() and not (tmp_path / "audit-strength-lines.png").exists()
    (output / "keep.txt").write_text("preserved")
    draw.reset_mock()
    with pytest.raises(SystemExit) as error:
        subject.main()
    assert error.value.code == 2 and (output / "keep.txt").read_text() == "preserved"
    draw.assert_not_called()


@pytest.mark.parametrize("fail_job", [False, True])
def test_walkthrough_runner_stops_at_failed_stage(tmp_path, monkeypatch, fail_job):
    subject = load("run")
    root = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["run.py", "--output", str(root), "--epochs", "2", "--weights", "0", "1.5"])
    monkeypatch.setattr(subject.torch.cuda, "is_available", lambda: True)
    calls = []

    def execute(command, **kwargs):
        calls.append(command)
        assert kwargs["check"] is True and kwargs["cwd"] == EXAMPLE
        assert kwargs["env"]["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] == "0"
        if fail_job and Path(command[1]).name == "job.py":
            (root / "partial-result").write_text("retained")
            raise subject.subprocess.CalledProcessError(7, command)

    monkeypatch.setattr(subject.subprocess, "run", execute)
    if fail_job:
        with pytest.raises(SystemExit) as error:
            subject.main()
        assert error.value.code == 7 and (root / "partial-result").read_text() == "retained"
        assert [Path(command[1]).name for command in calls] == ["prepare.py", "validate.py", "job.py"]
    else:
        subject.main()
        assert [Path(command[1]).name for command in calls] == [
            "prepare.py",
            "validate.py",
            "job.py",
            "check_coverage.py",
            "evaluate.py",
            "job.py",
            "check_coverage.py",
            "evaluate.py",
            "compare.py",
        ]
        assert calls[5][-4:] == ["--trap-weight", "1.5", "--rounds", "2"]
        assert str(root / "trap-1p5/federation") in calls[5]
        assert calls[-1][-3:] == ["--weights", "0.0", "1.5"]
    # Restarting cannot overwrite or silently reuse a partial/successful run.
    calls.clear()
    with pytest.raises(SystemExit) as error:
        subject.main()
    assert error.value.code == 2 and calls == []


def test_final_evaluation_represents_selected_initialization_without_negative_round():
    subject = load("evaluate")
    assert subject.checkpoint_model({"weight": 1}, 0).current_round is None
    assert subject.checkpoint_model({"weight": 1}, 1).current_round == 0
    with pytest.raises(ValueError):
        subject.checkpoint_model({"weight": 1}, -1)


def test_final_evaluation_rejects_other_reference_bundle_and_changed_assets(tmp_path, monkeypatch):
    subject, comparison = load("evaluate"), load("compare")
    assets, federation = tmp_path / "assets", tmp_path / "federation"
    assets.mkdir()
    federation.mkdir()
    checkpoint = assets / "reference.pt"
    checkpoint.write_bytes(b"frozen reference")
    manifest = assets / "manifest.json"
    manifest.write_text(json.dumps({"files": {"reference.pt": subject.sha256(checkpoint)}}))
    digest = subject.sha256(manifest)
    config = federation / "run-config.json"
    config.write_text(json.dumps({"assets_manifest_sha256": digest}))
    assert subject.evaluation_assets(assets, federation) == digest
    comparison.verify_final_assets({"assets_manifest_sha256": digest}, digest)
    for report in ({}, {"assets_manifest_sha256": "other reference"}):
        with pytest.raises(ValueError, match="Final audit assets differ"):
            comparison.verify_final_assets(report, digest)
    checkpoint.write_bytes(b"changed reference")
    with pytest.raises(ValueError, match="Prepared asset changed"):
        subject.evaluation_assets(assets, federation)
    manifest.write_text(json.dumps({"files": {"reference.pt": subject.sha256(checkpoint)}}))
    with pytest.raises(ValueError, match="Evaluation assets differ"):
        subject.evaluation_assets(assets, federation)
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate.py", "--assets", str(assets), "--federation", str(federation), "--output", str(tmp_path / "final")],
    )
    with pytest.raises(ValueError, match="Evaluation assets differ"):
        subject.main()
    assert not (tmp_path / "final").exists()


def test_gradient_parity_checks_inactive_real_reference_and_positive_fixture():
    torch = pytest.importorskip("torch")
    subject = load("validate")

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(4, 4)

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(logits=self.embedding(input_ids))

    module = TinyModel()
    tokens = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "labels": torch.tensor([[-100, 2, 3]]),
        "attention_mask": torch.ones((1, 3), dtype=torch.long),
    }
    inactive = torch.zeros((1, 2))
    result = subject.gradient_parity(module, tokens, inactive, inactive, {})
    assert result["active_trap_tokens"] == 0 and result["trap_penalty"] == 0
    with torch.no_grad():
        values, _ = subject.independent_tokens(module(**tokens).logits, tokens["labels"])
    fixture = values - 0.25
    result = subject.gradient_parity(module, tokens, fixture, fixture, {})
    assert result["active_trap_tokens"] == result["valid_tokens"] == 2
    assert result["gradient_tensors"] == 1 and result["trap_penalty"] == pytest.approx(1.0)
