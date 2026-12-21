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

import csv
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from shutil import copytree

import pytest

RESULT_FIELDS = [
    "status",
    "name",
    "score",
    "runtime_seconds",
    "changed_files",
    "diff_summary",
    "run_command",
    "artifacts",
    "failure_reason",
    "candidate_manifest",
    "base_candidate",
    "patch_sha256",
    "metric_name",
    "metric_source",
    "metric_artifact",
    "candidate_kind",
    "algorithm_family",
    "literature_event_id",
]


def _load_script(name, script_path):
    spec = importlib.util.spec_from_file_location(name, script_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_reporter():
    repo_root = Path(__file__).parents[3]
    script_path = repo_root / "skills" / "nvflare-autofl-report" / "scripts" / "generate_report.py"
    return _load_script("nvflare_autofl_skill_report", script_path)


def _load_autofl_script(name):
    repo_root = Path(__file__).parents[3]
    script_path = repo_root / "skills" / "nvflare-autofl" / "scripts" / f"{name}.py"
    return _load_script(f"nvflare_autofl_{name}", script_path)


def _row(status, name, score="", **kwargs):
    row = {field: "" for field in RESULT_FIELDS}
    row.update(
        {
            "status": status,
            "name": name,
            "score": score,
            "runtime_seconds": kwargs.pop("runtime_seconds", "10"),
            "changed_files": kwargs.pop("changed_files", "none"),
            "diff_summary": kwargs.pop("diff_summary", name),
            "run_command": kwargs.pop("run_command", "python job.py"),
            "artifacts": kwargs.pop("artifacts", f"runs/{name}"),
        }
    )
    row.update(kwargs)
    return row


def _write_rows(tmp_path, rows):
    with tmp_path.joinpath("results.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _write_campaign(tmp_path, *, active=False):
    rows = [
        _row(
            "baseline",
            "baseline",
            "0.500000",
            run_command=("python job.py --n_clients 8 --num_rounds 10 --aggregation_epochs 1 --name autofl_baseline"),
            metric_name="test_accuracy",
            metric_source="json:metrics_summary.json",
            metric_artifact="runs/baseline/metrics_summary.json",
        ),
        _row(
            "literature",
            "literature_review_1",
            diff_summary="Review FedProx [src: Li18 arXiv:1812.06127] and SCAFFOLD [src: Karimireddy19].",
            run_command="agent literature review",
            literature_event_id="lit-0001",
        ),
        _row(
            "discard",
            "weak_prox",
            "0.490000",
            base_candidate="baseline",
            diff_summary="Small FedProx term did not help.",
            literature_event_id="lit-0001",
        ),
        _row(
            "keep",
            "algorithm_code",
            "0.600000",
            changed_files="client.py,job.py",
            base_candidate="baseline",
            candidate_manifest=".nvflare/autofl/candidates/algorithm_code/candidate_manifest.json",
            patch_sha256="a" * 64,
            metric_name="test_accuracy",
            metric_source="json:cross_val_results.json",
            metric_artifact="runs/algorithm_code/cross_val_results.json",
            candidate_kind="source_edit",
            algorithm_family="drift_correction",
            literature_event_id="lit-0001",
            diff_summary="Implement an agent-authored drift correction algorithm.",
            run_command=(
                "python job.py --n_clients 8 --num_rounds 10 --aggregation_epochs 2 --name autofl_algorithm_code"
            ),
        ),
        _row(
            "keep",
            "inherited_tuning",
            "0.650000",
            changed_files="none",
            base_candidate="algorithm_code",
            candidate_manifest=".nvflare/autofl/candidates/inherited_tuning/candidate_manifest.json",
            patch_sha256="b" * 64,
            metric_name="test_accuracy",
            metric_source="json:cross_val_results.json",
            metric_artifact="runs/inherited_tuning/cross_val_results.json",
            candidate_kind="argument_only",
            algorithm_family="drift_correction",
            literature_event_id="lit-0001",
            diff_summary="Tune the retained algorithm without another source patch.",
            run_command=(
                "python job.py --n_clients 8 --num_rounds 10 --aggregation_epochs 2 --lr 0.01 "
                "--name autofl_inherited_tuning"
            ),
        ),
        _row(
            "crash",
            "unstable_branch",
            failure_reason="exit_code=1",
            base_candidate="inherited_tuning",
            diff_summary="A larger update was unstable.",
            literature_event_id="lit-0001",
        ),
    ]
    _write_rows(tmp_path, rows)

    tmp_path.joinpath("autofl.yaml").write_text(
        "schema_version: nvflare.autofl.config.v1\n"
        "objective:\n"
        "  requested_metric: accuracy\n"
        "  optimization_metric: test_accuracy\n"
        "  metric_source: held-out test set\n"
        "  mode: max\n"
        "environment:\n"
        "  requested: sim\n"
        "budget:\n"
        "  fixed_training_budget:\n"
        "    num_clients: 8\n"
        "    num_rounds: 20\n",
        encoding="utf-8",
    )
    state = {
        "reason": "running" if active else "manual_interrupt",
        "final_response_allowed": not active,
        "candidate_cap": None,
        "candidate_cap_source": "uncapped",
        "mode": "max",
    }
    tmp_path.joinpath(".nvflare/autofl").mkdir(parents=True)
    tmp_path.joinpath(".nvflare/autofl/campaign_state.json").write_text(json.dumps(state), encoding="utf-8")
    tmp_path.joinpath("progress.png").write_bytes(b"\x89PNG\r\n\x1a\nexisting plot")
    return rows


def _generate(reporter, tmp_path, monkeypatch, *extra):
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args, **kwargs: None)
    args = reporter.parse_args([str(tmp_path), *extra])
    return reporter.generate(args)


def test_stopped_campaign_eval_fixture_generates_a_report(tmp_path, monkeypatch):
    evals_root = Path(__file__).parents[3] / "skills" / "nvflare-autofl-report" / "evals"
    evals = json.loads((evals_root / "evals.json").read_text(encoding="utf-8"))["evals"]
    case = next(case for case in evals if case["id"] == "autofl-report-stopped-campaign")
    assert case["files"] == ["files/job"]
    job = tmp_path / "job"
    copytree(evals_root / case["files"][0], job)

    summary = _generate(_load_reporter(), job, monkeypatch)

    assert summary["baseline"]["score"] == 0.6875
    assert summary["best"]["name"] == "learn_bias"
    assert summary["best"]["score"] == 0.9375
    assert summary["best"]["literature_event_id"] == "lit-0001"
    assert (job / "autofl_final_report.md").is_file()
    assert (job / "autofl_report_summary.json").is_file()


def _set_minimization_contract(tmp_path):
    tmp_path.joinpath("autofl.yaml").write_text(
        "objective:\n"
        "  metric: val_loss\n"
        "  requested_metric: val_loss\n"
        "  optimization_metric: val_loss\n"
        "  mode: min\n"
        "  mode_contract_source: job:key_metric_mode\n",
        encoding="utf-8",
    )
    state_path = tmp_path / ".nvflare/autofl/campaign_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state.update({"mode": "min", "baseline_score": 1.0, "improvement": 0.4})
    state_path.write_text(json.dumps(state), encoding="utf-8")


def test_atomic_write_text_removes_temp_file_after_write_failure(tmp_path, monkeypatch):
    reporter = _load_reporter()
    named_temporary_file = reporter.tempfile.NamedTemporaryFile
    created_paths = []

    class FailingTemporaryFile:
        def __init__(self, *args, **kwargs):
            self._file = named_temporary_file(*args, **kwargs)
            self.name = self._file.name
            created_paths.append(Path(self.name))

        def __enter__(self):
            self._file.__enter__()
            return self

        def __exit__(self, *args):
            return self._file.__exit__(*args)

        def write(self, text):
            raise OSError("injected write failure")

    monkeypatch.setattr(reporter.tempfile, "NamedTemporaryFile", FailingTemporaryFile)
    output_path = tmp_path / "report.md"

    with pytest.raises(OSError, match="injected write failure"):
        reporter.atomic_write_text(output_path, "report")

    assert not output_path.exists()
    assert created_paths
    assert all(not path.exists() for path in created_paths)


def test_report_rejects_output_paths_that_alias_campaign_evidence_before_plotting(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    manifest_path = tmp_path / ".nvflare/autofl/candidates/finalized/candidate_manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(json.dumps({"candidate_id": "finalized", "status": "keep"}), encoding="utf-8")
    agent_context_path = tmp_path / "agent_context.json"
    agent_context_path.write_text(json.dumps({"model": "test-agent"}), encoding="utf-8")
    protected_paths = [
        tmp_path / "results.tsv",
        tmp_path / ".nvflare/autofl/campaign_state.json",
        tmp_path / "autofl.yaml",
        manifest_path,
        agent_context_path,
    ]
    original_contents = {path: path.read_bytes() for path in protected_paths}

    def unexpected_plot(*args, **kwargs):
        pytest.fail("path validation must run before plotting")

    monkeypatch.setattr(reporter, "refresh_plot", unexpected_plot)
    cases = [
        ["--output", "results.tsv"],
        ["--summary-json", ".nvflare/autofl/campaign_state.json"],
        ["--progress", "autofl.yaml"],
        ["--output", str(manifest_path.relative_to(tmp_path))],
        ["--output", "agent_context.json", "--agent-context", "agent_context.json"],
        ["--output", ".nvflare/autofl/campaign.lock"],
    ]

    for extra_args in cases:
        with pytest.raises(ValueError, match="aliases protected campaign input"):
            reporter.generate(reporter.parse_args([str(tmp_path), *extra_args]))

    assert {path: path.read_bytes() for path in protected_paths} == original_contents
    assert not tmp_path.joinpath("autofl_final_report.md").exists()
    assert not tmp_path.joinpath("autofl_report_summary.json").exists()


@pytest.mark.parametrize(
    "left_flag,right_flag",
    [
        ("--progress", "--output"),
        ("--progress", "--summary-json"),
        ("--output", "--summary-json"),
    ],
)
def test_report_rejects_mutually_aliased_output_paths(tmp_path, monkeypatch, left_flag, right_flag):
    reporter = _load_reporter()
    _write_campaign(tmp_path)

    def unexpected_plot(*args, **kwargs):
        pytest.fail("path validation must run before plotting")

    monkeypatch.setattr(reporter, "refresh_plot", unexpected_plot)

    with pytest.raises(ValueError, match="must be distinct"):
        reporter.generate(
            reporter.parse_args([str(tmp_path), left_flag, "combined-report", right_flag, "combined-report"])
        )

    assert not tmp_path.joinpath("combined-report").exists()


def test_report_rejects_case_folded_output_aliases(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args, **kwargs: pytest.fail("plot must not run"))

    with pytest.raises(ValueError, match="must be distinct"):
        reporter.generate(
            reporter.parse_args([str(tmp_path), "--output", "Combined.MD", "--summary-json", "combined.md"])
        )

    assert not tmp_path.joinpath("Combined.MD").exists()
    assert not tmp_path.joinpath("combined.md").exists()


def test_report_rejects_output_alias_to_plotter_before_loading_it(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    plotter_path = tmp_path / "tools/plot_progress.py"
    plotter_path.parent.mkdir()
    plotter_path.write_text("raise AssertionError('plotter must not load')\n", encoding="utf-8")

    monkeypatch.setattr(reporter, "default_plotter_path", lambda: plotter_path)
    with pytest.raises(ValueError, match="aliases protected campaign input progress plotter"):
        reporter.generate(
            reporter.parse_args(
                [
                    str(tmp_path),
                    "--plotter",
                    str(plotter_path.relative_to(tmp_path)),
                    "--output",
                    str(plotter_path.relative_to(tmp_path)),
                ]
            )
        )

    assert plotter_path.read_text(encoding="utf-8") == "raise AssertionError('plotter must not load')\n"


@pytest.mark.parametrize(
    "flag,filename,content",
    [
        ("--output", ".npmrc", "registry=https://example.test"),
        ("--progress", "pip.conf", "[global]\n"),
        ("--summary-json", "package.json", '{"name": "application"}'),
        ("--output", "README.md", "# Project documentation"),
    ],
)
def test_report_preserves_unrelated_output_destinations(tmp_path, monkeypatch, flag, filename, content):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    path = tmp_path / filename
    path.write_text(content, encoding="utf-8")
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args: pytest.fail("unexpected plot"))
    with pytest.raises(ValueError, match="report output"):
        reporter.generate(reporter.parse_args([str(tmp_path), flag, filename]))
    assert path.read_text(encoding="utf-8") == content
    assert not (tmp_path / "autofl_report_summary.json").exists()


@pytest.mark.parametrize("linked_parent", [False, True])
def test_report_rejects_symlinked_export_paths(tmp_path, monkeypatch, linked_parent):
    reporter = _load_reporter()
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    _write_campaign(campaign)
    config = tmp_path / "settings.json"
    config.write_text("{}", encoding="utf-8")
    if linked_parent:
        (campaign / "exports").symlink_to(tmp_path, target_is_directory=True)
        destination = "exports/settings.json"
    else:
        (campaign / "summary.json").symlink_to(config)
        destination = "summary.json"
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args: pytest.fail("unexpected plot"))
    with pytest.raises(ValueError, match="contains a symlink"):
        reporter.generate(reporter.parse_args([str(campaign), "--summary-json", destination]))
    assert config.read_text(encoding="utf-8") == "{}"
    assert not (campaign / "autofl_final_report.md").exists()


def test_report_can_refresh_custom_export_from_previous_run(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    flags = ["--output", "exports/report.md", "--summary-json", "exports/summary.json"]
    _generate(reporter, tmp_path, monkeypatch, *flags)
    _generate(reporter, tmp_path, monkeypatch, *flags, "--agent-model", "updated-model")
    previous = json.loads((tmp_path / "exports/summary.json").read_text(encoding="utf-8"))
    assert previous["agent_context"]["model"] == "updated-model"
    assert "updated-model" in (tmp_path / "exports/report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("shared", ["report", "summary", "both"])
def test_report_preserves_another_campaigns_custom_exports(tmp_path, monkeypatch, shared):
    reporter = _load_reporter()
    first = tmp_path / "first"
    second = tmp_path / "second"
    for campaign in (first, second):
        campaign.mkdir()
        _write_campaign(campaign)
    report = tmp_path / "shared.md"
    summary = tmp_path / "shared.json"
    _generate(reporter, first, monkeypatch, "--output", str(report), "--summary-json", str(summary))
    before = (report.read_bytes(), summary.read_bytes())
    flags = []
    if shared in {"report", "both"}:
        flags.extend(["--output", str(report)])
    if shared in {"summary", "both"}:
        flags.extend(["--summary-json", str(summary)])

    with pytest.raises(ValueError, match="would replace an unrecognized file"):
        _generate(reporter, second, monkeypatch, *flags)
    assert (report.read_bytes(), summary.read_bytes()) == before
    assert not (second / "autofl_final_report.md").exists()
    assert not (second / "autofl_report_summary.json").exists()


def test_same_campaign_can_retry_after_only_markdown_was_published(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    flags = ["--output", "exports/report.md", "--summary-json", "exports/summary.json"]
    _generate(reporter, tmp_path, monkeypatch, *flags)
    (tmp_path / "exports/summary.json").unlink()

    _generate(reporter, tmp_path, monkeypatch, *flags, "--agent-model", "recovered")
    assert "recovered" in (tmp_path / "exports/report.md").read_text()
    assert json.loads((tmp_path / "exports/summary.json").read_bytes())["agent_context"]["model"] == "recovered"


@pytest.mark.parametrize("interrupt_after_link", [False, True])
def test_interrupted_custom_plot_publication_can_be_retried(tmp_path, monkeypatch, interrupt_after_link):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    plot = tmp_path / "loss.png"
    summary = tmp_path / "summary.json"
    args = reporter.parse_args([str(tmp_path), "--progress", str(plot), "--summary-json", str(summary)])
    png = reporter.PNG_SIGNATURE + b"current campaign"

    def render(ledger, output, metric, mode):
        output.write_bytes(png)

    monkeypatch.setattr(reporter, "refresh_plot", render)
    link = reporter.link_new_export

    def interrupt_plot_link(staged, output):
        if output != plot or interrupt_after_link:
            link(staged, output)
        if output == plot:
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(reporter, "link_new_export", interrupt_plot_link)
        with pytest.raises(KeyboardInterrupt):
            reporter.generate(args)
    assert plot.exists() is interrupt_after_link
    assert json.loads(summary.read_text())["artifacts"]["progress_plot_available"] is False

    result = reporter.generate(args)
    assert result["artifacts"]["progress_plot_available"] is True
    assert "pending_progress_plot" not in result["artifacts"]
    assert plot.read_bytes() == png
    assert json.loads(summary.read_text()) == result


def test_interrupted_custom_export_cannot_claim_identical_plot_from_another_writer(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    plot = tmp_path / "shared.png"
    args = reporter.parse_args([str(tmp_path), "--progress", str(plot)])
    png = reporter.PNG_SIGNATURE + b"identical plot"

    def render(ledger, output, metric, mode):
        output.write_bytes(png)

    monkeypatch.setattr(reporter, "refresh_plot", render)
    link = reporter.link_new_export

    def competing_plot(staged, output):
        if output == plot:
            output.write_bytes(staged.read_bytes())
        link(staged, output)

    with monkeypatch.context() as patch:
        patch.setattr(reporter, "link_new_export", competing_plot)
        with pytest.raises(ValueError, match="destination appeared"):
            reporter.generate(args)
    with pytest.raises(ValueError, match="would replace an unrecognized file"):
        reporter.generate(args)
    assert plot.read_bytes() == png


@pytest.mark.parametrize(
    "destination,legacy_summary", [("shared.png", False), ("shared.png", True), ("first/progress.png", False)]
)
def test_plot_path_reused_by_another_campaign_is_not_owned_by_the_previous_export(
    tmp_path, monkeypatch, destination, legacy_summary
):
    reporter = _load_reporter()
    plot = tmp_path / destination
    commands = []
    for name in ["first", "second"]:
        campaign = tmp_path / name
        campaign.mkdir()
        _write_campaign(campaign)
        commands.append(reporter.parse_args([str(campaign), "--progress", str(plot)]))

    def render(ledger, output, metric, mode):
        output.write_bytes(reporter.PNG_SIGNATURE + b"identical plot")

    monkeypatch.setattr(reporter, "refresh_plot", render)
    first = reporter.generate(commands[0])
    if legacy_summary:
        path = Path(first["artifacts"]["summary_json"])
        previous = json.loads(path.read_text())
        del previous["artifacts"]["progress_plot_receipt"]
        path.write_text(json.dumps(previous))
    plot.rename(tmp_path / "archived.png")
    second = reporter.generate(commands[1])
    assert first["artifacts"]["progress_plot_receipt"] != second["artifacts"]["progress_plot_receipt"]
    with pytest.raises(ValueError, match="would replace an unrecognized file"):
        reporter.generate(commands[0])
    assert reporter.plot_receipt(plot) == second["artifacts"]["progress_plot_receipt"]


@pytest.mark.parametrize("interrupt_after_replace", [False, True])
@pytest.mark.parametrize("filename", ["loss.png", "progress.png"])
def test_interrupted_plot_refresh_preserves_ownership_on_both_sides_of_replace(
    tmp_path, monkeypatch, interrupt_after_replace, filename
):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    plot = tmp_path / filename
    args = reporter.parse_args([str(tmp_path), "--progress", str(plot)])
    first_refresh = filename == "progress.png"
    plots = iter([b"interrupted", b"retried"] if first_refresh else [b"first", b"interrupted", b"retried"])

    def render(ledger, output, metric, mode):
        output.write_bytes(reporter.PNG_SIGNATURE + next(plots))

    monkeypatch.setattr(reporter, "refresh_plot", render)
    if not first_refresh:
        reporter.generate(args)
    original = plot.read_bytes()
    replace = os.replace

    def interrupt_refresh(staged, destination):
        if destination != plot or interrupt_after_replace:
            replace(staged, destination)
        if destination == plot:
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(reporter.os, "replace", interrupt_refresh)
        with pytest.raises(KeyboardInterrupt):
            reporter.generate(args)
    assert plot.read_bytes() == (reporter.PNG_SIGNATURE + b"interrupted" if interrupt_after_replace else original)
    result = reporter.generate(args)
    assert plot.read_bytes() == reporter.PNG_SIGNATURE + b"retried"
    assert reporter.plot_receipt(plot) == result["artifacts"]["progress_plot_receipt"]
    assert "pending_progress_plot" not in result["artifacts"]


def test_custom_plot_stays_unpublished_when_another_writer_creates_the_summary(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    plot = tmp_path / "metric.png"
    summary = tmp_path / "shared.json"

    def render(ledger, output, metric, mode):
        output.write_bytes(reporter.PNG_SIGNATURE + b"campaign plot")
        summary.write_text("other campaign")

    monkeypatch.setattr(reporter, "refresh_plot", render)
    args = reporter.parse_args([str(tmp_path), "--progress", str(plot), "--summary-json", str(summary)])
    with pytest.raises(FileExistsError):
        reporter.generate(args)
    assert summary.read_text() == "other campaign"
    assert not plot.exists()
    assert not (tmp_path / "autofl_final_report.md").exists()


@pytest.mark.parametrize("flag,name", [("--output", "shared.md"), ("--summary-json", "shared.json")])
def test_report_preserves_export_created_after_validation(tmp_path, monkeypatch, flag, name):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    destination = tmp_path / name

    validate = reporter.validate_report_destinations

    def concurrent_export(*args):
        destinations = validate(*args)
        destination.write_text("other campaign")
        return destinations

    monkeypatch.setattr(reporter, "validate_report_destinations", concurrent_export)
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args: None)
    with pytest.raises(FileExistsError):
        reporter.generate(reporter.parse_args([str(tmp_path), flag, str(destination)]))
    assert destination.read_text() == "other campaign"


@pytest.mark.parametrize(
    "flag,name,render_png",
    [
        pytest.param("--output", "shared.md", False, id="markdown"),
        pytest.param("--summary-json", "shared.json", False, id="final-summary"),
        pytest.param("--summary-json", "shared.json", True, id="pending-summary"),
    ],
)
def test_report_preserves_export_replaced_during_render(tmp_path, monkeypatch, flag, name, render_png):
    reporter = _load_reporter()
    first = tmp_path / "first"
    second = tmp_path / "second"
    for campaign in (first, second):
        campaign.mkdir()
        _write_campaign(campaign)
    destination = tmp_path / name
    # Prepare the other campaign's export at the same path, then move it aside.
    _generate(reporter, second, monkeypatch, flag, str(destination))
    replacement = destination.rename(tmp_path / "replacement")
    expected = replacement.read_bytes()
    plot = first / "custom.png"
    flags = [flag, str(destination), "--progress", str(plot)]
    _generate(reporter, first, monkeypatch, *flags)
    assert destination.read_bytes() != expected

    def swap_during_render(ledger, output, metric, mode):
        replacement.replace(destination)
        if render_png:
            output.write_bytes(reporter.PNG_SIGNATURE + b"first campaign")

    monkeypatch.setattr(reporter, "refresh_plot", swap_during_render)
    with pytest.raises(ValueError, match="destination changed during export"):
        reporter.generate(reporter.parse_args([str(first), *flags]))
    assert destination.read_bytes() == expected
    assert not plot.exists()


@pytest.mark.parametrize("existing", [False, True], ids=["new-summary", "existing-summary"])
def test_report_preserves_replacement_after_pending_summary(tmp_path, monkeypatch, existing):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    destination = tmp_path / "shared.json"
    flags = ["--summary-json", str(destination), "--progress", "custom.png"]
    if existing:
        _generate(reporter, tmp_path, monkeypatch, *flags)

    def render(ledger, output, metric, mode):
        output.write_bytes(reporter.PNG_SIGNATURE + b"campaign plot")

    markdown = reporter.report_markdown

    def swap_before_final_summary(summary, records):
        assert "pending_progress_plot" in json.loads(destination.read_bytes())["artifacts"]
        destination.rename(tmp_path / "archived.json")
        destination.write_text("other campaign")
        return markdown(summary, records)

    monkeypatch.setattr(reporter, "refresh_plot", render)
    monkeypatch.setattr(reporter, "report_markdown", swap_before_final_summary)
    with pytest.raises(ValueError, match="destination changed during export"):
        reporter.generate(reporter.parse_args([str(tmp_path), *flags]))
    assert destination.read_text() == "other campaign"


@pytest.mark.parametrize("plot_available", [False, True])
def test_new_plot_preserves_other_campaigns_concurrent_export(tmp_path, monkeypatch, plot_available):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    destination = tmp_path / "shared.png"
    other_plot = reporter.PNG_SIGNATURE + b"other campaign"

    def concurrent_plot(results, output, metric, mode):
        destination.write_bytes(other_plot)
        if not plot_available:
            return "Plotting dependency unavailable"
        output.write_bytes(reporter.PNG_SIGNATURE + b"current campaign")

    monkeypatch.setattr(reporter, "refresh_plot", concurrent_plot)
    args = reporter.parse_args([str(tmp_path), "--progress", str(destination)])
    if plot_available:
        with pytest.raises(ValueError, match="progress plot destination appeared during export"):
            reporter.generate(args)
        assert not (tmp_path / "autofl_report_summary.json").exists()
    else:
        summary = reporter.generate(args)
        assert summary["artifacts"]["progress_plot_available"] is False
        assert "Plotting dependency unavailable" in summary["warnings"]
    assert destination.read_bytes() == other_plot


def test_custom_plot_refresh_requires_matching_campaign_evidence(tmp_path, monkeypatch):
    reporter = _load_reporter()
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    _write_campaign(campaign)
    export = tmp_path / "exports"
    export.mkdir()
    plot = export / "loss.png"
    logo = export / "logo.png"
    logo.write_bytes(reporter.PNG_SIGNATURE + b"other application")
    summary_path = export / "summary.json"

    def render(results, path, metric, mode):
        path.write_bytes(reporter.PNG_SIGNATURE + metric.encode())

    monkeypatch.setattr(reporter, "refresh_plot", render)
    flags = ["--summary-json", str(summary_path), "--progress", str(plot)]
    reporter.generate(reporter.parse_args([str(campaign), *flags]))
    first_plot = plot.read_bytes()
    reporter.generate(reporter.parse_args([str(campaign), *flags, "--agent-model", "second run"]))
    assert plot.read_bytes() == first_plot
    assert json.loads(summary_path.read_text())["agent_context"]["model"] == "second run"

    with pytest.raises(ValueError, match="--progress would replace"):
        reporter.generate(
            reporter.parse_args([str(campaign), "--progress", str(logo), "--summary-json", str(summary_path)])
        )
    assert logo.read_bytes() == reporter.PNG_SIGNATURE + b"other application"
    other_campaign = tmp_path / "other"
    other_campaign.mkdir()
    _write_campaign(other_campaign)
    with pytest.raises(ValueError, match="--progress would replace"):
        reporter.generate(reporter.parse_args([str(other_campaign), *flags]))
    assert plot.read_bytes() == first_plot


@pytest.mark.parametrize("placeholder", [False, True])
def test_first_report_accepts_runner_custom_progress(tmp_path, monkeypatch, placeholder):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    custom_plot = tmp_path / "loss.png"
    content = reporter.PROGRESS_PLACEHOLDER if placeholder else reporter.PNG_SIGNATURE + b"runner plot"
    custom_plot.write_bytes(content)
    if not placeholder:
        metadata = {
            "schema_version": "nvflare.autofl.campaign.v1",
            "workspace_root": str(tmp_path),
            "settings": {"progress": "loss.png"},
        }
        (tmp_path / ".nvflare/autofl/campaign.json").write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setattr(reporter, "default_plotter_path", lambda: tmp_path / "missing_plotter.py")
    summary = reporter.generate(reporter.parse_args([str(tmp_path), "--progress", "loss.png"]))
    assert custom_plot.read_bytes() == content
    assert summary["artifacts"]["progress_plot_available"] is not placeholder
    assert any("plotter not found" in warning for warning in summary["warnings"])
    assert (tmp_path / "autofl_final_report.md").is_file()
    assert (tmp_path / "autofl_report_summary.json").is_file()


@pytest.mark.parametrize("legacy_summary", [False, True])
@pytest.mark.parametrize("absolute_progress", [False, True])
def test_report_refreshes_campaign_local_artifacts_after_copy(tmp_path, monkeypatch, absolute_progress, legacy_summary):
    reporter = _load_reporter()
    source = tmp_path / "source"
    source.mkdir()
    _write_campaign(source)
    name = "metric.png" if absolute_progress else "progress.png"
    original = source / name
    if absolute_progress:
        (source / "progress.png").rename(original)
    metadata = {
        "schema_version": "nvflare.autofl.campaign.v1",
        "workspace_root": str(source),
        "settings": {"progress": str(original) if absolute_progress else name},
    }
    (source / ".nvflare/autofl/campaign.json").write_text(json.dumps(metadata))
    flags = ["--progress", name] if absolute_progress else []
    if legacy_summary:
        previous = _generate(reporter, source, monkeypatch, *flags)
        del previous["artifacts"]["progress_plot_receipt"]
        (source / "autofl_report_summary.json").write_text(json.dumps(previous))
    copied = tmp_path / "copy"
    shutil.copytree(source, copied)
    before = original.read_bytes()
    refreshed = reporter.PNG_SIGNATURE + b"refreshed plot"

    def render(results, path, metric, mode):
        path.write_bytes(refreshed)

    monkeypatch.setattr(reporter, "refresh_plot", render)
    summary = reporter.generate(reporter.parse_args([str(copied), *flags]))
    assert (copied / name).read_bytes() == refreshed
    assert original.read_bytes() == before
    assert summary["artifacts"]["results"] == str(copied / "results.tsv")
    assert json.loads((copied / "autofl_report_summary.json").read_bytes()) == summary
    assert str(copied / name) in (copied / "autofl_final_report.md").read_text()


def test_first_local_plot_refresh_checks_the_file_opened_for_the_receipt(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    plot = tmp_path / "progress.png"
    validate = reporter.validate_report_destinations

    def swap_after_validation(*args):
        destinations = validate(*args)
        plot.rename(tmp_path / "archived.png")
        plot.write_bytes(reporter.PNG_SIGNATURE + b"replacement")
        return destinations

    monkeypatch.setattr(reporter, "validate_report_destinations", swap_after_validation)
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args: pytest.fail("plot must not run"))
    with pytest.raises(ValueError, match="progress plot destination changed during export"):
        reporter.generate(reporter.parse_args([str(tmp_path)]))
    assert plot.read_bytes() == reporter.PNG_SIGNATURE + b"replacement"
    assert not (tmp_path / "autofl_report_summary.json").exists()


@pytest.mark.parametrize("staging_error", [False, True])
def test_first_plot_warning_preserves_ownership_on_later_retry(tmp_path, monkeypatch, staging_error):
    reporter = _load_reporter()
    first, second = tmp_path / "first", tmp_path / "second"
    for campaign in (first, second):
        campaign.mkdir()
        _write_campaign(campaign)
    plot = first / "progress.png"
    original = reporter.plot_receipt(plot)
    local = reporter.parse_args([str(first)])
    shared = reporter.parse_args([str(second), "--progress", str(plot)])

    def fail_staging(**kwargs):
        raise PermissionError("cannot stage plot")

    with monkeypatch.context() as patch:
        if staging_error:
            patch.setattr(reporter.tempfile, "TemporaryDirectory", fail_staging)
        else:
            patch.setattr(reporter, "default_plotter_path", lambda: tmp_path / "missing.py")
        summary = reporter.generate(local)
    warning = "cannot stage plot" if staging_error else "plotter not found"
    assert any(warning in message for message in summary["warnings"])
    assert reporter.plot_receipt(plot) == original
    saved = json.loads((first / "autofl_report_summary.json").read_text())
    assert saved["artifacts"]["progress_plot_receipt"] == original

    def render(results, output, metric, mode):
        output.write_bytes(reporter.PNG_SIGNATURE + results.parent.name.encode())

    monkeypatch.setattr(reporter, "refresh_plot", render)
    plot.rename(first / "archived.png")
    exported = reporter.generate(shared)
    with pytest.raises(ValueError, match="--progress would replace an unrecognized file"):
        reporter.generate(local)
    assert exported["artifacts"]["progress_plot_receipt"] == reporter.plot_receipt(plot)
    refreshed = reporter.generate(shared)
    assert refreshed["artifacts"]["progress_plot_receipt"] == reporter.plot_receipt(plot)


@pytest.fixture(params=[False, True], ids=["without_metadata", "with_metadata"])
def local_plot_exports(tmp_path, monkeypatch, request):
    reporter = _load_reporter()
    first, second = tmp_path / "first", tmp_path / "second"
    for campaign in (first, second):
        campaign.mkdir()
        _write_campaign(campaign)
    plot = first / "progress.png"
    if request.param:
        metadata = {
            "schema_version": "nvflare.autofl.campaign.v1",
            "workspace_root": str(first),
            "settings": {"progress": plot.name},
        }
        (first / ".nvflare/autofl/campaign.json").write_text(json.dumps(metadata))

    def render(results, output, metric, mode):
        output.write_bytes(reporter.PNG_SIGNATURE + results.parent.name.encode())

    monkeypatch.setattr(reporter, "refresh_plot", render)
    local = reporter.parse_args([str(first)])
    shared = reporter.parse_args([str(second), "--progress", str(plot)])
    return reporter, plot, local, shared


def test_retry_after_missing_plot_preserves_another_campaigns_export(local_plot_exports, monkeypatch):
    reporter, plot, local, shared = local_plot_exports
    plot.unlink()
    with monkeypatch.context() as patch:
        patch.setattr(reporter, "refresh_plot", lambda *args: "Plotting dependency unavailable")
        summary = reporter.generate(local)
    assert summary["artifacts"]["progress_plot_available"] is False
    assert "progress_plot_receipt" not in summary["artifacts"]

    exported = reporter.generate(shared)
    with pytest.raises(ValueError, match="--progress would replace an unrecognized file"):
        reporter.generate(local)
    assert reporter.plot_receipt(plot) == exported["artifacts"]["progress_plot_receipt"]
    refreshed = reporter.generate(shared)
    assert reporter.plot_receipt(plot) == refreshed["artifacts"]["progress_plot_receipt"]


def test_retry_after_alternative_plot_preserves_another_campaigns_export(local_plot_exports):
    reporter, plot, local, shared = local_plot_exports
    reporter.generate(local)
    plot.rename(plot.with_name("archived.png"))
    exported = reporter.generate(shared)
    with pytest.raises(ValueError, match="--progress would replace an unrecognized file"):
        reporter.generate(local)

    summary = reporter.generate(reporter.parse_args([str(plot.parent), "--progress", "alternative.png"]))
    assert summary["artifacts"]["progress_plot"] == str(plot.with_name("alternative.png"))
    assert summary["artifacts"]["progress_plot_available"] is True
    with pytest.raises(ValueError, match="--progress would replace an unrecognized file"):
        reporter.generate(local)
    assert reporter.plot_receipt(plot) == exported["artifacts"]["progress_plot_receipt"]
    refreshed = reporter.generate(shared)
    assert reporter.plot_receipt(plot) == refreshed["artifacts"]["progress_plot_receipt"]


@pytest.mark.parametrize(
    "prior_reports,outcome", [(0, "rendered"), (2, "rendered"), (0, "warning"), (0, "interrupted")]
)
def test_local_plot_refresh_preserves_another_campaigns_export_on_retry(
    local_plot_exports, monkeypatch, prior_reports, outcome
):
    reporter, plot, local, shared = local_plot_exports
    first = plot.parent
    render = reporter.refresh_plot
    for _ in range(prior_reports):
        summary = reporter.generate(local)
        assert plot.read_bytes() == reporter.PNG_SIGNATURE + b"first"
        assert summary["artifacts"]["progress_plot_receipt"] == reporter.plot_receipt(plot)

    def swap_during_render(results, output, metric, mode):
        if results.parent == first:
            plot.rename(first / "archived.png")
            reporter.generate(shared)
            if outcome == "warning":
                return "Plotting dependency unavailable"
            if outcome == "interrupted":
                raise KeyboardInterrupt
        render(results, output, metric, mode)

    with monkeypatch.context() as patch:
        patch.setattr(reporter, "refresh_plot", swap_during_render)
        if outcome == "interrupted":
            with pytest.raises(KeyboardInterrupt):
                reporter.generate(local)
        else:
            with pytest.raises(ValueError, match="progress plot destination changed during export"):
                reporter.generate(local)
    assert plot.read_bytes() == reporter.PNG_SIGNATURE + b"second"
    refreshed = reporter.generate(shared)
    with pytest.raises(ValueError, match="--progress would replace an unrecognized file"):
        reporter.generate(local)
    assert refreshed["artifacts"]["progress_plot_receipt"] == reporter.plot_receipt(plot)
    retried = reporter.generate(shared)
    assert retried["artifacts"]["progress_plot_receipt"] == reporter.plot_receipt(plot)


@pytest.mark.parametrize("progress", ["../shared.png", "absolute"])
def test_saved_progress_path_cannot_claim_another_campaigns_external_plot(tmp_path, monkeypatch, progress):
    reporter = _load_reporter()
    owner = tmp_path / "owner"
    other = tmp_path / "other"
    for campaign in (owner, other):
        campaign.mkdir()
        _write_campaign(campaign)
    shared = tmp_path / "shared.png"
    metadata = {
        "schema_version": "nvflare.autofl.campaign.v1",
        "workspace_root": str(other),
        "settings": {"progress": str(shared) if progress == "absolute" else progress},
    }
    (other / ".nvflare/autofl/campaign.json").write_text(json.dumps(metadata))

    def render(results, path, metric, mode):
        path.write_bytes(reporter.PNG_SIGNATURE + results.parent.name.encode() + revision)

    monkeypatch.setattr(reporter, "refresh_plot", render)
    revision = b"1"
    owner_args = reporter.parse_args([str(owner), "--progress", str(shared)])
    reporter.generate(owner_args)
    assert shared.read_bytes() == reporter.PNG_SIGNATURE + b"owner1"
    with pytest.raises(ValueError, match="choose a new filename"):
        reporter.generate(reporter.parse_args([str(other), "--progress", str(shared)]))
    assert shared.read_bytes() == reporter.PNG_SIGNATURE + b"owner1"
    assert not (other / "autofl_report_summary.json").exists()
    assert not (other / "autofl_final_report.md").exists()

    revision = b"2"
    reporter.generate(owner_args)
    assert shared.read_bytes() == reporter.PNG_SIGNATURE + b"owner2"


@pytest.mark.parametrize("replace_during", ["report", "runner"])
def test_runner_and_reporter_share_external_plot_receipts_and_recheck_before_publish(
    tmp_path, monkeypatch, replace_during
):
    runner = _load_autofl_script("run_job_campaign")
    reporter = _load_reporter()
    root = tmp_path / "job"
    root.mkdir()
    _write_campaign(root)
    plot = tmp_path / "shared.png"
    metadata = {
        "schema_version": runner.CAMPAIGN_METADATA_SCHEMA_VERSION,
        "workspace_root": str(root),
        "settings": {"progress": str(plot)},
    }
    (root / runner.CAMPAIGN_METADATA_PATH).write_text(json.dumps(metadata))
    command = reporter.parse_args([str(root), "--progress", str(plot), "--summary-json", "custom.json"])

    def render(output, marker):
        output.write_bytes(reporter.PNG_SIGNATURE + marker)
        if swap:
            plot.rename(tmp_path / "archived.png")
            plot.write_bytes(reporter.PNG_SIGNATURE + b"other")

    monkeypatch.setattr(runner, "write_progress", lambda path, *args: render(path, b"runner"))
    monkeypatch.setattr(reporter, "refresh_plot", lambda ledger, path, *args: render(path, b"report"))
    swap = False
    runner.publish_progress(root, plot, [], "accuracy", "max")
    for _ in range(2):
        summary = reporter.generate(command)
        assert plot.read_bytes() == reporter.PNG_SIGNATURE + b"report"
        assert reporter.plot_receipt(plot) == summary["artifacts"]["progress_plot_receipt"]
        runner.publish_progress(root, plot, [], "accuracy", "max")
        assert plot.read_bytes() == reporter.PNG_SIGNATURE + b"runner"

    swap = True
    with pytest.raises(ValueError, match="destination changed|cannot verify ownership"):
        if replace_during == "report":
            reporter.generate(command)
        else:
            runner.publish_progress(root, plot, [], "accuracy", "max")
    assert plot.read_bytes() == reporter.PNG_SIGNATURE + b"other"
    with pytest.raises(ValueError, match="choose a new filename"):
        reporter.generate(command)


@pytest.mark.parametrize("progress", ["../shared.png", "absolute"])
def test_relocated_campaign_cannot_refresh_an_external_runner_plot(tmp_path, monkeypatch, progress):
    reporter = _load_reporter()
    original = tmp_path / "original"
    copied = tmp_path / "copy"
    copied.mkdir()
    _write_campaign(copied)
    shared = tmp_path / "shared.png"
    content = reporter.PNG_SIGNATURE + b"other campaign"
    shared.write_bytes(content)
    metadata = {
        "schema_version": "nvflare.autofl.campaign.v1",
        "workspace_root": str(original),
        "settings": {"progress": str(shared) if progress == "absolute" else progress},
    }
    (copied / ".nvflare/autofl/campaign.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="--progress would replace"):
        _generate(reporter, copied, monkeypatch, "--progress", str(shared))
    assert shared.read_bytes() == content


@pytest.mark.parametrize("source_plot", ["new", "refreshed", "preserved"])
def test_copied_campaign_preserves_plot_with_receipt_across_repeated_copies(tmp_path, monkeypatch, source_plot):
    reporter = _load_reporter()
    source = tmp_path / "source"
    source.mkdir()
    _write_campaign(source)
    if source_plot == "new":
        (source / "progress.png").unlink()
    metadata = {
        "schema_version": "nvflare.autofl.campaign.v1",
        "workspace_root": str(source),
        "settings": {"progress": "progress.png"},
    }
    (source / ".nvflare/autofl/campaign.json").write_text(json.dumps(metadata))
    png = reporter.PNG_SIGNATURE + b"report-generated plot"

    def render(results, path, metric, mode):
        path.write_bytes(png)

    if source_plot == "preserved":
        png = (source / "progress.png").read_bytes()
        monkeypatch.setattr(reporter, "default_plotter_path", lambda: tmp_path / "missing.py")
    else:
        monkeypatch.setattr(reporter, "refresh_plot", render)
    first = reporter.generate(reporter.parse_args([str(source)]))
    assert first["artifacts"]["progress_plot_receipt"] == reporter.plot_receipt(source / "progress.png")
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args: pytest.fail("copied plot must stay untouched"))

    previous = source
    for copied in (tmp_path / "first-copy", tmp_path / "second-copy", source):
        if copied == source:
            source.rename(tmp_path / "original-backup")
        shutil.copytree(previous, copied)
        plot = copied / "progress.png"
        before = plot.stat()
        for _ in range(2):
            summary = reporter.generate(reporter.parse_args([str(copied)]))
            assert summary["artifacts"]["progress_plot_available"]
            assert any("copied plot" in warning.lower() for warning in summary["warnings"])
            assert json.loads((copied / "autofl_report_summary.json").read_bytes()) == summary
            assert str(plot) in (copied / "autofl_final_report.md").read_text()
        assert (plot.stat().st_ino, plot.stat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
        assert plot.read_bytes() == png
        previous = copied

    plot.write_bytes(reporter.PNG_SIGNATURE + b"replacement")
    with pytest.raises(ValueError, match="--progress would replace"):
        reporter.generate(reporter.parse_args([str(previous)]))


def test_copied_summary_cannot_authorize_refresh_of_the_original_campaigns_external_export(tmp_path, monkeypatch):
    reporter = _load_reporter()
    source = tmp_path / "source"
    source.mkdir()
    _write_campaign(source)
    metadata = {
        "schema_version": "nvflare.autofl.campaign.v1",
        "workspace_root": str(source),
        "settings": {"progress": "progress.png"},
    }
    (source / ".nvflare/autofl/campaign.json").write_text(json.dumps(metadata))
    external = tmp_path / "shared.png"
    content = reporter.PNG_SIGNATURE + b"original export"

    def render(results, path, metric, mode):
        path.write_bytes(content)

    monkeypatch.setattr(reporter, "refresh_plot", render)
    reporter.generate(reporter.parse_args([str(source), "--progress", str(external)]))
    copied = tmp_path / "copy"
    shutil.copytree(source, copied)
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args: pytest.fail("original export must stay untouched"))
    with pytest.raises(ValueError, match="--progress would replace"):
        reporter.generate(reporter.parse_args([str(copied), "--progress", str(external)]))
    assert external.read_bytes() == content


def test_report_preserves_default_named_plot_when_campaign_uses_a_custom_path(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    metadata = {
        "schema_version": "nvflare.autofl.campaign.v1",
        "workspace_root": str(tmp_path),
        "settings": {"progress": "loss.png"},
    }
    (tmp_path / ".nvflare/autofl/campaign.json").write_text(json.dumps(metadata))
    plot = tmp_path / "progress.png"
    original = plot.read_bytes()
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args: pytest.fail("plot must not run"))
    with pytest.raises(ValueError, match="--progress would replace an unrecognized file"):
        reporter.generate(reporter.parse_args([str(tmp_path)]))
    assert plot.read_bytes() == original


def test_report_checks_summary_link_before_reading_plot_provenance(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    (tmp_path / "graph.png").write_bytes(reporter.PNG_SIGNATURE + b"unrelated")
    (tmp_path / "other.json").write_text("{}", encoding="utf-8")
    (tmp_path / "summary.json").symlink_to(tmp_path / "other.json")
    monkeypatch.setattr(reporter, "read_provenance", lambda path: pytest.fail("read through a summary symlink"))
    with pytest.raises(ValueError, match="--summary-json contains a symlink"):
        reporter.generate(
            reporter.parse_args([str(tmp_path), "--progress", "graph.png", "--summary-json", "summary.json"])
        )


def test_report_preserves_oversized_unrecognized_summary(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    monkeypatch.setattr(reporter, "MAX_PROVENANCE_BYTES", 32)
    path = tmp_path / "existing.json"
    value = json.dumps({"schema_version": reporter.SUMMARY_SCHEMA_VERSION, "value": "x" * 100})
    path.write_text(value)
    with pytest.raises(ValueError, match="--summary-json would replace"):
        reporter.generate(reporter.parse_args([str(tmp_path), "--summary-json", path.name]))
    assert path.read_text() == value


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS system directory aliases")
def test_report_accepts_mac_system_alias_above_export_directory(tmp_path, monkeypatch):
    reporter = _load_reporter()
    root = tmp_path.resolve()
    if not root.is_relative_to("/private/var") and not root.is_relative_to("/private/tmp"):
        pytest.skip("temporary root is outside the macOS system aliases")
    _write_campaign(root)
    output = Path("/") / root.relative_to("/private") / "reports/report.md"
    _generate(reporter, root, monkeypatch, "--output", str(output))
    assert (root / "reports/report.md").is_file()


def test_report_rejects_outputs_that_overwrite_campaign_source(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    job_path = tmp_path / "job.py"
    client_path = tmp_path / "client.py"
    job_path.write_text("print('job')\n", encoding="utf-8")
    client_path.write_text("print('client')\n", encoding="utf-8")
    config_path = tmp_path / "autofl.yaml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8")
        + "trust_contract:\n"
        + "  allowed_edit_paths:\n"
        + "    - job.py\n"
        + "    - client.py\n"
        + "  allowed_create_patterns:\n"
        + "    - '**/*.py'\n",
        encoding="utf-8",
    )
    original = {job_path: job_path.read_bytes(), client_path: client_path.read_bytes()}
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args, **kwargs: pytest.fail("plot must not run"))

    cases = [
        (["--output", "job.py"], "job source"),
        (["--summary-json", "client.py"], "managed source"),
        (["--progress", "new_algorithm.py"], "allowed_create_patterns"),
        (["--output", "algorithms/new_aggregator.py"], "allowed_create_patterns"),
    ]
    for extra_args, message in cases:
        with pytest.raises(ValueError, match=message):
            reporter.generate(reporter.parse_args([str(tmp_path), *extra_args]))

    assert {path: path.read_bytes() for path in original} == original
    assert not tmp_path.joinpath("new_algorithm.py").exists()
    assert not tmp_path.joinpath("algorithms").exists()


def test_report_rejects_filesystem_alias_to_managed_source(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    source_path = tmp_path / "client.py"
    source_path.write_text("print('client')\n", encoding="utf-8")
    config_path = tmp_path / "autofl.yaml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8")
        + "trust_contract:\n"
        + "  allowed_edit_paths: [client.py]\n"
        + "  allowed_create_patterns: []\n",
        encoding="utf-8",
    )
    alias_path = tmp_path / "report-alias.md"
    alias_path.symlink_to(source_path)
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args, **kwargs: pytest.fail("plot must not run"))

    with pytest.raises(ValueError, match="managed source"):
        reporter.generate(reporter.parse_args([str(tmp_path), "--output", alias_path.name]))

    assert source_path.read_text(encoding="utf-8") == "print('client')\n"
    assert alias_path.is_symlink()


def test_report_rejects_escaping_trust_contract_source_path(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    config_path = tmp_path / "autofl.yaml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8")
        + "trust_contract:\n"
        + "  allowed_edit_paths: [../outside.py]\n"
        + "  allowed_create_patterns: []\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args, **kwargs: pytest.fail("plot must not run"))

    with pytest.raises(ValueError, match="escapes the campaign directory"):
        reporter.generate(reporter.parse_args([str(tmp_path)]))


@pytest.mark.parametrize(
    "trust_contract,error",
    [
        ("trust_contract: []\n", "trust_contract must be a mapping"),
        (
            "trust_contract:\n  allowed_edit_paths: job.py\n",
            "allowed_edit_paths must be a list",
        ),
        (
            "trust_contract:\n  allowed_edit_paths: ['']\n",
            "allowed_edit_paths must contain non-empty strings",
        ),
        (
            "trust_contract:\n  allowed_edit_paths: ['.']\n",
            "trust-contract source path must name a file",
        ),
        (
            "trust_contract:\n  allowed_create_patterns: '*.py'\n",
            "allowed_create_patterns must be a list of patterns",
        ),
    ],
)
def test_report_rejects_malformed_trust_contract_source_permissions(tmp_path, monkeypatch, trust_contract, error):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    config_path = tmp_path / "autofl.yaml"
    config_path.write_text(config_path.read_text(encoding="utf-8") + trust_contract, encoding="utf-8")
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args, **kwargs: pytest.fail("plot must not run"))

    with pytest.raises(ValueError, match=error):
        reporter.generate(reporter.parse_args([str(tmp_path)]))

    assert not tmp_path.joinpath("autofl_final_report.md").exists()
    assert not tmp_path.joinpath("autofl_report_summary.json").exists()


@pytest.mark.parametrize("link_kind", ["symlink", "hardlink"])
def test_report_rejects_filesystem_aliases_to_campaign_evidence(tmp_path, monkeypatch, link_kind):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    results_path = tmp_path / "results.tsv"
    original_results = results_path.read_bytes()
    alias_path = tmp_path / f"{link_kind}-report.md"
    if link_kind == "symlink":
        alias_path.symlink_to(results_path)
    else:
        reporter.os.link(results_path, alias_path)
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args, **kwargs: pytest.fail("plot must not run"))

    with pytest.raises(ValueError, match="aliases protected campaign input results ledger"):
        reporter.generate(reporter.parse_args([str(tmp_path), "--output", alias_path.name]))

    assert results_path.read_bytes() == original_results
    assert alias_path.exists()


def test_report_refuses_while_campaign_workspace_lock_is_held(tmp_path, monkeypatch, capsys):
    reporter = _load_reporter()
    runner = _load_autofl_script("run_job_campaign")
    _write_campaign(tmp_path)
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args, **kwargs: pytest.fail("plot must not run"))

    assert reporter.CAMPAIGN_LOCK_PATH == runner.CAMPAIGN_LOCK_PATH
    with runner.locked_campaign_workspace(tmp_path, "prepare"):
        assert reporter.main([str(tmp_path)]) == 2

    assert "campaign workspace is already in use" in capsys.readouterr().err
    assert not tmp_path.joinpath("autofl_final_report.md").exists()
    assert not tmp_path.joinpath("autofl_report_summary.json").exists()


def test_report_does_not_create_lock_tree_for_invalid_campaign_path(tmp_path):
    reporter = _load_reporter()
    missing_campaign = tmp_path / "missing-campaign"

    with pytest.raises(ValueError, match="campaign directory not found"):
        reporter.generate(reporter.parse_args([str(missing_campaign)]))

    assert not missing_campaign.exists()

    empty_campaign = tmp_path / "empty-campaign"
    empty_campaign.mkdir()
    with pytest.raises(ValueError, match="ledger not found"):
        reporter.generate(reporter.parse_args([str(empty_campaign)]))

    assert not empty_campaign.joinpath(".nvflare").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX read-only flock behavior")
def test_report_can_lock_read_only_campaign_evidence(tmp_path, monkeypatch):
    reporter = _load_reporter()
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    _write_campaign(campaign)
    lock_path = campaign / reporter.CAMPAIGN_LOCK_PATH
    lock_path.write_text(
        json.dumps({"pid": 1, "action": "status", "workspace": str(campaign.resolve())}) + "\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    lock_path.chmod(0o400)
    campaign.chmod(0o500)
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args, **kwargs: None)

    try:
        summary = reporter.generate(
            reporter.parse_args(
                [
                    str(campaign),
                    "--progress",
                    str(output_dir / "progress.png"),
                    "--output",
                    str(output_dir / "report.md"),
                    "--summary-json",
                    str(output_dir / "summary.json"),
                ]
            )
        )
    finally:
        campaign.chmod(0o700)
        lock_path.chmod(0o600)

    assert summary["best"]["name"] == "inherited_tuning"
    assert output_dir.joinpath("report.md").is_file()
    assert output_dir.joinpath("summary.json").is_file()


def test_report_rejects_platform_without_fcntl(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    monkeypatch.setattr(reporter, "fcntl", None)
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args, **kwargs: pytest.fail("plot must not run"))

    with pytest.raises(ValueError, match="platform without fcntl is unsupported"):
        reporter.generate(reporter.parse_args([str(tmp_path)]))

    assert not tmp_path.joinpath(reporter.CAMPAIGN_LOCK_PATH).exists()
    assert not tmp_path.joinpath("autofl_final_report.md").exists()


def test_report_refuses_active_campaign_without_confirmation(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path, active=True)
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args, **kwargs: None)

    with pytest.raises(ValueError, match="final_response_allowed=false"):
        reporter.generate(reporter.parse_args([str(tmp_path)]))

    assert not tmp_path.joinpath("autofl_final_report.md").exists()


def test_confirm_interrupted_reports_without_mutating_state(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path, active=True)
    state_path = tmp_path / ".nvflare/autofl/campaign_state.json"
    original_state = state_path.read_bytes()

    summary = _generate(reporter, tmp_path, monkeypatch, "--confirm-interrupted")

    assert summary["termination"] == {
        "reason": "user_confirmed_interruption",
        "state_allowed_final_response": False,
        "user_confirmed_interruption": True,
    }
    assert state_path.read_bytes() == original_state


@pytest.mark.parametrize("score", ["", "0.900000"])
def test_report_refuses_pending_ledger_rows_even_when_interruption_is_confirmed(tmp_path, monkeypatch, score):
    reporter = _load_reporter()
    rows = _write_campaign(tmp_path, active=True)
    rows.append(_row("candidate", "pending_algo", score, base_candidate="baseline"))
    _write_rows(tmp_path, rows)
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args, **kwargs: None)

    with pytest.raises(ValueError, match="finalize or abandon pending candidates"):
        reporter.generate(reporter.parse_args([str(tmp_path), "--confirm-interrupted"]))

    assert not tmp_path.joinpath("autofl_final_report.md").exists()


def test_report_refuses_pending_campaign_state(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    state_path = tmp_path / ".nvflare/autofl/campaign_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["pending_candidates"] = 1
    state["pending_candidate_manifest"] = ".nvflare/autofl/candidates/pending/candidate_manifest.json"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args, **kwargs: None)

    with pytest.raises(ValueError, match="campaign state reports pending_candidates=1"):
        reporter.generate(reporter.parse_args([str(tmp_path), "--confirm-interrupted"]))


def test_report_refuses_pending_manifest_named_only_in_campaign_state(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    state_path = tmp_path / ".nvflare/autofl/campaign_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["pending_candidate_manifest"] = ".nvflare/autofl/candidates/pending/candidate_manifest.json"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args, **kwargs: None)

    with pytest.raises(ValueError, match="campaign state names"):
        reporter.generate(reporter.parse_args([str(tmp_path), "--confirm-interrupted"]))


@pytest.mark.parametrize(
    "manifest",
    [
        {"status": "prepared"},
        {"status": "ready_for_external_execution"},
        {},
        {"status": "future_runner_status"},
    ],
)
def test_report_refuses_unfinished_or_unknown_candidate_manifests(tmp_path, monkeypatch, manifest):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    manifest_path = tmp_path / ".nvflare/autofl/candidates/pending/candidate_manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args, **kwargs: None)

    with pytest.raises(ValueError, match="candidate manifests have unfinished or unknown status"):
        reporter.generate(reporter.parse_args([str(tmp_path), "--confirm-interrupted"]))


@pytest.mark.parametrize("content", ["", '{"status":', "[]"])
def test_report_refuses_unreadable_candidate_manifests(tmp_path, monkeypatch, content):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    manifest_path = tmp_path / ".nvflare/autofl/candidates/unreadable/candidate_manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(content, encoding="utf-8")
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args, **kwargs: None)

    with pytest.raises(ValueError, match="candidate manifests could not be read"):
        reporter.generate(reporter.parse_args([str(tmp_path), "--confirm-interrupted"]))


def test_report_checks_ledger_referenced_candidate_manifest(tmp_path, monkeypatch):
    reporter = _load_reporter()
    rows = _write_campaign(tmp_path)
    manifest_path = tmp_path / "external/candidate_manifest.json"
    manifest_path.parent.mkdir()
    manifest_path.write_text(json.dumps({"status": "prepared"}), encoding="utf-8")
    rows[2]["candidate_manifest"] = str(manifest_path.relative_to(tmp_path))
    _write_rows(tmp_path, rows)
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args, **kwargs: None)

    with pytest.raises(ValueError, match="candidate manifests have unfinished or unknown status"):
        reporter.generate(reporter.parse_args([str(tmp_path)]))


@pytest.mark.parametrize("status", ["keep", "discard", "crash", "abandoned"])
def test_report_accepts_recognized_terminal_candidate_manifest_statuses(tmp_path, monkeypatch, status):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    manifest_path = tmp_path / ".nvflare/autofl/candidates/finalized/candidate_manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(json.dumps({"status": status}), encoding="utf-8")

    summary = _generate(reporter, tmp_path, monkeypatch)

    assert summary["schema_version"] == reporter.SUMMARY_SCHEMA_VERSION


def test_pending_refusal_does_not_refresh_progress_plot(tmp_path, monkeypatch):
    reporter = _load_reporter()
    rows = _write_campaign(tmp_path)
    rows.append(_row("candidate", "pending_algo"))
    _write_rows(tmp_path, rows)
    progress_path = tmp_path / "progress.png"
    original_progress = progress_path.read_bytes()

    def mutate_progress(*args, **kwargs):
        progress_path.write_bytes(b"mutated")

    monkeypatch.setattr(reporter, "refresh_plot", mutate_progress)

    with pytest.raises(ValueError, match="finalize or abandon pending candidates"):
        reporter.generate(reporter.parse_args([str(tmp_path)]))

    assert progress_path.read_bytes() == original_progress


def test_pending_candidate_returns_cli_exit_2(tmp_path, monkeypatch, capsys):
    reporter = _load_reporter()
    rows = _write_campaign(tmp_path)
    rows.append(_row("candidate", "pending_algo"))
    _write_rows(tmp_path, rows)
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args, **kwargs: None)

    assert reporter.main([str(tmp_path)]) == 2
    assert "finalize or abandon pending candidates" in capsys.readouterr().err


def test_report_generates_product_artifacts_and_candidate_lineage(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)

    summary = _generate(reporter, tmp_path, monkeypatch)
    report = tmp_path.joinpath("autofl_final_report.md").read_text(encoding="utf-8")
    saved_summary = json.loads(tmp_path.joinpath("autofl_report_summary.json").read_text(encoding="utf-8"))

    assert summary["schema_version"] == "nvflare.autofl.report.v1"
    assert summary["baseline"]["score"] == 0.5
    assert summary["best"]["name"] == "inherited_tuning"
    assert summary["best"]["score"] == 0.65
    assert summary["best_lineage"] == {
        "candidates": ["baseline", "algorithm_code", "inherited_tuning"],
        "changed_files": ["client.py", "job.py"],
        "complete": True,
    }
    assert summary["selection"]["candidate"] == "inherited_tuning"
    assert summary["selection"]["delta_from_baseline"] == pytest.approx(0.15)
    assert [item["name"] for item in summary["outcome_summary"]["helped"]] == [
        "algorithm_code",
        "inherited_tuning",
    ]
    assert summary["outcome_summary"]["not_confirmed"][0]["name"] == "weak_prox"
    assert summary["outcome_summary"]["not_confirmed"][0]["algorithm_family"] == "unclassified"
    assert summary["outcome_summary"]["failures"][0]["candidates"] == ["unstable_branch"]
    assert saved_summary["best"]["name"] == "inherited_tuning"
    assert summary["artifacts"]["progress_plot_available"] is True
    assert "## Executive Summary" in report
    assert "## Selected Candidate And Why" in report
    assert "## What Helped" in report
    assert "## What Did Not Help" in report
    assert "Select `inherited_tuning`" in report
    assert "## Literature Review Outcomes" in report
    assert "## Validation And Comparability Notes" in report
    assert "Product Findings" not in report
    assert "![Auto-FL progress](progress.png)" in report
    assert f"![Auto-FL progress]({tmp_path.joinpath('progress.png').resolve()})" not in report
    assert str(tmp_path.joinpath("progress.png").resolve()) in report
    assert "Metric extraction source: `json:cross_val_results.json`" in report
    assert "Metric artifact: `runs/inherited_tuning/cross_val_results.json`" in report


def test_markdown_artifact_path_escapes_image_destination(tmp_path):
    reporter = _load_reporter()
    report_path = tmp_path / "reports" / "final report (1)#.md"
    progress_path = tmp_path / "artifacts" / "progress plot (1)#.png"

    assert reporter.markdown_artifact_path(str(progress_path), str(report_path)) == (
        "../artifacts/progress%20plot%20%281%29%23.png"
    )


def test_report_synthesizes_literature_against_checkpoint_incumbent(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)

    summary = _generate(reporter, tmp_path, monkeypatch)

    literature = summary["literature_reviews"]
    assert len(literature) == 1
    assert literature[0]["sources"] == ["Li18 arXiv:1812.06127", "Karimireddy19"]
    assert literature[0]["outcome"] == "helped"
    assert literature[0]["incumbent_score"] == 0.5
    assert literature[0]["best_candidate"] == "inherited_tuning"
    assert literature[0]["delta_from_incumbent"] == pytest.approx(0.15)
    assert literature[0]["improvement_from_incumbent"] == pytest.approx(0.15)
    assert summary["outcome_summary"]["literature"] == {
        "counts": {"helped": 1},
        "strongest_helped": {
            "event": "literature_review_1",
            "literature_event_id": "lit-0001",
            "best_candidate": "inherited_tuning",
            "best_score": 0.65,
            "incumbent_score": 0.5,
            "delta_from_incumbent": pytest.approx(0.15),
            "improvement_from_incumbent": pytest.approx(0.15),
            "sources": ["Li18 arXiv:1812.06127", "Karimireddy19"],
        },
    }


def test_report_marks_cap_truncated_literature_batch_incomplete(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    _write_rows(
        tmp_path,
        [
            _row("baseline", "baseline", "0.500000"),
            _row("literature", "literature_review_1", literature_event_id="lit-0001"),
            _row("discard", "literature_candidate_1", "0.490000", literature_event_id="lit-0001"),
            _row("discard", "literature_candidate_2", "0.495000", literature_event_id="lit-0001"),
        ],
    )
    state_path = tmp_path / ".nvflare/autofl/campaign_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state.update(
        {
            "reason": "candidate_cap_exhausted",
            "candidate_cap": 2,
            "candidate_cap_source": "explicit",
            "exploration_batch": {
                "literature_event_id": "lit-0001",
                "completed": 2,
                "required": 3,
                "completion_index": None,
            },
        }
    )
    state_path.write_text(json.dumps(state), encoding="utf-8")

    summary = _generate(reporter, tmp_path, monkeypatch)
    report = tmp_path.joinpath("autofl_final_report.md").read_text(encoding="utf-8")
    review = summary["literature_reviews"][0]

    assert review["outcome"] == "incomplete"
    assert review["completion"] == {
        "completed": 2,
        "required": 3,
        "complete": False,
        "reason": "candidate_cap_exhausted",
    }
    assert summary["outcome_summary"]["literature"]["counts"] == {"incomplete": 1}
    assert any("2 of 3 required candidates completed" in warning for warning in summary["warnings"])
    assert "incomplete (2/3; candidate_cap_exhausted)" in report


def test_report_keeps_completed_literature_batch_outcome(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    _write_rows(
        tmp_path,
        [
            _row("baseline", "baseline", "0.500000"),
            _row("literature", "literature_review_1", literature_event_id="lit-0001"),
            _row("discard", "literature_candidate_1", "0.490000", literature_event_id="lit-0001"),
        ],
    )
    state_path = tmp_path / ".nvflare/autofl/campaign_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["exploration_batch"] = {
        "literature_event_id": "lit-0001",
        "completed": 1,
        "required": 1,
    }
    state_path.write_text(json.dumps(state), encoding="utf-8")

    summary = _generate(reporter, tmp_path, monkeypatch)
    review = summary["literature_reviews"][0]

    assert review["outcome"] == "not_confirmed"
    assert review["completion"] == {
        "completed": 1,
        "required": 1,
        "complete": True,
        "reason": None,
    }
    assert not any("exploration batch" in warning for warning in summary["warnings"])


@pytest.mark.parametrize(
    "exploration_batch",
    [
        {"literature_event_id": "lit-0001", "completed": "2", "required": 3},
        {"literature_event_id": "lit-0001", "completed": 0, "required": 0},
        {"literature_event_id": "lit-0001", "completed": True, "required": 3},
    ],
)
def test_report_ignores_malformed_exploration_batch(tmp_path, monkeypatch, exploration_batch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    state_path = tmp_path / ".nvflare/autofl/campaign_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["exploration_batch"] = exploration_batch
    state_path.write_text(json.dumps(state), encoding="utf-8")

    summary = _generate(reporter, tmp_path, monkeypatch)

    assert summary["literature_reviews"][0]["outcome"] == "helped"
    assert summary["literature_reviews"][0]["completion"] is None
    assert not any("exploration batch" in warning for warning in summary["warnings"])


def test_report_does_not_match_empty_exploration_batch_id(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    _write_rows(
        tmp_path,
        [
            _row("baseline", "baseline", "0.500000"),
            _row("literature", "literature_review_without_id"),
            _row("discard", "unattributed_candidate", "0.490000"),
        ],
    )
    state_path = tmp_path / ".nvflare/autofl/campaign_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["exploration_batch"] = {"literature_event_id": "", "completed": 1, "required": 2}
    state_path.write_text(json.dumps(state), encoding="utf-8")

    summary = _generate(reporter, tmp_path, monkeypatch)

    assert summary["literature_reviews"][0]["outcome"] == "not_evaluated"
    assert summary["literature_reviews"][0]["completion"] is None
    assert not any("exploration batch" in warning for warning in summary["warnings"])


def test_report_escapes_literature_completion_reason_in_markdown_table(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    state_path = tmp_path / ".nvflare/autofl/campaign_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state.update(
        {
            "reason": "candidate_cap|exhausted",
            "exploration_batch": {"literature_event_id": "lit-0001", "completed": 2, "required": 3},
        }
    )
    state_path.write_text(json.dumps(state), encoding="utf-8")

    _generate(reporter, tmp_path, monkeypatch)
    report = tmp_path.joinpath("autofl_final_report.md").read_text(encoding="utf-8")
    outcome_row = next(line for line in report.splitlines() if "literature_review_1" in line and line.startswith("|"))

    assert "incomplete (2/3; candidate_cap\\|exhausted)" in outcome_row
    assert outcome_row.replace("\\|", "").count("|") == 6


def test_report_warns_about_unmatched_incomplete_exploration_batch(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    state_path = tmp_path / ".nvflare/autofl/campaign_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state.update(
        {
            "reason": "candidate_cap_exhausted",
            "exploration_batch": {"literature_event_id": "lit-missing", "completed": 2, "required": 3},
        }
    )
    state_path.write_text(json.dumps(state), encoding="utf-8")

    summary = _generate(reporter, tmp_path, monkeypatch)

    assert summary["literature_reviews"][0]["completion"] is None
    assert any(
        "batch lit-missing was incomplete at candidate_cap_exhausted: 2 of 3 required candidates completed" in warning
        and "no matching literature checkpoint" in warning
        for warning in summary["warnings"]
    )


def test_report_selects_first_final_and_largest_milestone_jumps(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    rows = [
        _row("baseline", "baseline", "0.500000"),
        _row("keep", "small_early", "0.510000", algorithm_family="tuning"),
        _row("keep", "largest_jump", "0.800000", algorithm_family="optimizer"),
        _row("keep", "small_late", "0.810000", algorithm_family="tuning"),
        _row("keep", "final_best", "0.820000", algorithm_family="calibration"),
    ]
    _write_rows(tmp_path, rows)

    summary = _generate(reporter, tmp_path, monkeypatch, "--max-milestones", "3")

    assert [item["name"] for item in summary["milestones"]] == ["baseline", "largest_jump", "final_best"]
    assert summary["milestones"][1]["improvement_from_previous_best"] == pytest.approx(0.29)
    assert summary["milestones"][1]["algorithm_family"] == "optimizer"


def test_report_summarizes_helped_mixed_unconfirmed_and_failed_families(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    rows = [
        _row("baseline", "baseline", "0.500000"),
        _row("keep", "fedavgm_gain", "0.600000", algorithm_family="fedavgm", candidate_kind="argument_only"),
        _row("discard", "fedavgm_followup", "0.590000", algorithm_family="fedavgm"),
        _row("discard", "fedprox_trial", "0.550000", algorithm_family="fedprox"),
        _row("discard", "fedprox_worse", "0.520000", algorithm_family="fedprox"),
        _row(
            "crash",
            "fednova_crash_1",
            algorithm_family="fednova",
            failure_reason="exit_code=1",
        ),
        _row(
            "crash",
            "fednova_crash_2",
            algorithm_family="fednova",
            failure_reason="exit_code=1",
        ),
        _row("keep", "tta_gain", "0.650000", algorithm_family="tta", candidate_kind="source_edit"),
    ]
    _write_rows(tmp_path, rows)

    summary = _generate(reporter, tmp_path, monkeypatch)
    report = tmp_path.joinpath("autofl_final_report.md").read_text(encoding="utf-8")
    outcomes = summary["outcome_summary"]

    assert [item["name"] for item in outcomes["helped"]] == ["fedavgm_gain", "tta_gain"]
    assert {item["name"] for item in outcomes["not_confirmed"]} == {"fedavgm_followup", "fedprox_trial"}
    assert outcomes["failures"] == [
        {
            "reason": "exit_code=1",
            "count": 2,
            "candidates": ["fednova_crash_1", "fednova_crash_2"],
            "statuses": ["crash"],
            "algorithm_families": ["fednova"],
            "candidate_kinds": ["argument_only"],
        }
    ]
    assert {item["algorithm_family"]: item["outcome"] for item in outcomes["families"]} == {
        "fedavgm": "mixed",
        "tta": "helped",
        "fedprox": "not_confirmed",
        "fednova": "failed",
    }
    assert summary["selection"]["candidate"] == "tta_gain"
    assert "Outcome by recorded algorithm family" in report
    assert "**2 attempt(s):** exit_code=1" in report


def test_unscored_keep_makes_otherwise_helpful_family_mixed(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    _write_rows(
        tmp_path,
        [
            _row("baseline", "baseline", "0.500000"),
            _row("keep", "gain", "0.600000", algorithm_family="fedavgm"),
            _row("keep", "unscored_followup", "", algorithm_family="fedavgm"),
        ],
    )

    summary = _generate(reporter, tmp_path, monkeypatch)

    assert summary["outcome_summary"]["families"][0]["outcome"] == "mixed"


def test_first_keep_without_baseline_is_not_claimed_as_helped(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    _write_rows(tmp_path, [_row("keep", "first_retained", "0.600000", algorithm_family="new_algorithm")])

    summary = _generate(reporter, tmp_path, monkeypatch)

    assert summary["best"]["name"] == "first_retained"
    assert summary["outcome_summary"]["helped"] == []
    assert summary["outcome_summary"]["families"][0]["outcome"] == "not_confirmed"


def test_report_uses_explicit_literature_links_across_later_events(tmp_path, monkeypatch):
    reporter = _load_reporter()
    rows = [
        _row("baseline", "baseline", "0.500000"),
        _row("literature", "literature_review_1", literature_event_id="lit-0001"),
        _row("literature", "literature_review_2", literature_event_id="lit-0002"),
        _row(
            "keep",
            "late_candidate_for_first_review",
            "0.700000",
            candidate_kind="source_edit",
            literature_event_id="lit-0001",
        ),
        _row(
            "discard",
            "candidate_for_second_review",
            "0.600000",
            candidate_kind="source_edit",
            literature_event_id="lit-0002",
        ),
        _row("discard", "unlinked_candidate", "0.650000", candidate_kind="source_edit"),
    ]
    _write_rows(tmp_path, rows)
    tmp_path.joinpath("autofl.yaml").write_text("objective:\n  metric: accuracy\n", encoding="utf-8")
    state_path = tmp_path / ".nvflare/autofl/campaign_state.json"
    state_path.parent.mkdir(parents=True)
    state_path.write_text(json.dumps({"final_response_allowed": True}), encoding="utf-8")
    tmp_path.joinpath("progress.png").write_bytes(b"\x89PNG\r\n\x1a\nplot")

    summary = _generate(reporter, tmp_path, monkeypatch)

    first, second = summary["literature_reviews"]
    assert first["literature_event_id"] == "lit-0001"
    assert first["candidate_attempts"] == ["late_candidate_for_first_review"]
    assert second["literature_event_id"] == "lit-0002"
    assert second["candidate_attempts"] == ["candidate_for_second_review"]
    assert all("unlinked_candidate" not in item["candidate_attempts"] for item in summary["literature_reviews"])


def test_candidate_name_containing_literature_is_not_a_checkpoint(tmp_path, monkeypatch):
    reporter = _load_reporter()
    rows = [
        _row("baseline", "baseline", "0.500000"),
        _row("literature", "review_fedprox", literature_event_id="lit-0001"),
        _row(
            "keep",
            "literature_review_based_init",
            "0.600000",
            candidate_kind="source_edit",
            literature_event_id="lit-0001",
        ),
        _row(
            "discard",
            "fedprox_followup",
            "0.550000",
            candidate_kind="source_edit",
            literature_event_id="lit-0001",
        ),
    ]
    _write_rows(tmp_path, rows)
    tmp_path.joinpath("autofl.yaml").write_text("objective:\n  metric: accuracy\n", encoding="utf-8")
    state_path = tmp_path / ".nvflare/autofl/campaign_state.json"
    state_path.parent.mkdir(parents=True)
    state_path.write_text(json.dumps({"final_response_allowed": True}), encoding="utf-8")
    tmp_path.joinpath("progress.png").write_bytes(b"\x89PNG\r\n\x1a\nplot")

    summary = _generate(reporter, tmp_path, monkeypatch)

    assert len(summary["literature_reviews"]) == 1
    assert summary["literature_reviews"][0]["event"] == "review_fedprox"
    assert summary["literature_reviews"][0]["incumbent_score"] == 0.5
    assert summary["literature_reviews"][0]["candidate_attempts"] == [
        "literature_review_based_init",
        "fedprox_followup",
    ]


@pytest.mark.parametrize("status", ["checkpoint", "event", "keep", "discard", "crash"])
def test_only_literal_literature_status_opens_a_checkpoint(tmp_path, monkeypatch, status):
    reporter = _load_reporter()
    rows = [
        _row("baseline", "baseline", "0.500000"),
        _row(status, "literature_review_like_name", "0.600000", literature_event_id="lit-false"),
    ]
    _write_rows(tmp_path, rows)
    tmp_path.joinpath("autofl.yaml").write_text("objective:\n  metric: accuracy\n", encoding="utf-8")
    state_path = tmp_path / ".nvflare/autofl/campaign_state.json"
    state_path.parent.mkdir(parents=True)
    state_path.write_text(json.dumps({"final_response_allowed": True}), encoding="utf-8")
    tmp_path.joinpath("progress.png").write_bytes(b"\x89PNG\r\n\x1a\nplot")

    summary = _generate(reporter, tmp_path, monkeypatch)

    assert summary["literature_reviews"] == []


def test_literature_evidence_preserves_crash_and_blank_discard_status(tmp_path, monkeypatch):
    reporter = _load_reporter()
    rows = _write_campaign(tmp_path)
    rows[-1]["score"] = "0.990000"
    rows.append(
        _row(
            "discard",
            "blank_discard",
            "",
            diff_summary="No metric artifact was produced.",
            literature_event_id="lit-0001",
        )
    )
    _write_rows(tmp_path, rows)

    summary = _generate(reporter, tmp_path, monkeypatch)
    report = tmp_path.joinpath("autofl_final_report.md").read_text(encoding="utf-8")

    assert summary["best"]["name"] == "inherited_tuning"
    assert summary["best_observed"]["name"] == "inherited_tuning"
    assert all(item["name"] != "unstable_branch" for item in summary["milestones"])
    assert "unstable_branch=crash" in report
    assert "blank_discard=n/a" in report


def test_discard_only_campaign_has_observed_but_no_retained_best(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    _write_rows(tmp_path, [_row("discard", "unretained_gain", "0.700000")])

    summary = _generate(reporter, tmp_path, monkeypatch)
    report = tmp_path.joinpath("autofl_final_report.md").read_text(encoding="utf-8")

    assert summary["best"] is None
    assert summary["best_observed"]["name"] == "unretained_gain"
    assert "No scored result was retained" in report
    assert "Best retained candidate" not in report


def test_baseline_named_discard_cannot_become_baseline_or_retained_best(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    _write_rows(
        tmp_path,
        [
            _row("discard", "baseline_plus_prox", "0.900000"),
            _row("baseline", "control", "0.500000"),
            _row("keep", "retained_candidate", "0.700000", base_candidate="control"),
        ],
    )

    summary = _generate(reporter, tmp_path, monkeypatch)
    report = tmp_path.joinpath("autofl_final_report.md").read_text(encoding="utf-8")

    assert summary["baseline"]["name"] == "control"
    assert summary["best"]["name"] == "retained_candidate"
    assert summary["best_observed"]["name"] == "baseline_plus_prox"
    assert any("baseline_plus_prox was not retained" in warning for warning in summary["warnings"])
    assert "Best retained candidate: `retained_candidate`" in report


def test_zero_runtime_is_rendered_as_not_available(tmp_path, monkeypatch):
    reporter = _load_reporter()
    rows = _write_campaign(tmp_path)
    for row in rows:
        row["runtime_seconds"] = ""
    _write_rows(tmp_path, rows)

    summary = _generate(reporter, tmp_path, monkeypatch)
    report = tmp_path.joinpath("autofl_final_report.md").read_text(encoding="utf-8")

    assert summary["runtime_seconds"] == 0
    assert f"across `{len(rows)}` ledger rows in `n/a`." in report
    assert "- Total recorded runtime: `n/a`" in report


def test_report_warns_about_executed_budget_and_test_metric(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)

    summary = _generate(reporter, tmp_path, monkeypatch)
    warnings = "\n".join(summary["warnings"])

    assert "aggregation_epochs" in warnings
    assert "autofl.yaml=20, executed=10" in warnings
    assert "test-like metric" in warnings
    assert summary["best_command_changes"]["aggregation_epochs"] == {"baseline": "1", "best": "2"}


def test_report_warns_when_aggregation_or_evaluation_population_changes(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    _write_rows(
        tmp_path,
        [
            _row(
                "baseline",
                "baseline",
                "0.500000",
                run_command=(
                    "python job.py --aggregator weighted --aggregator_data_kind weight "
                    "--final_eval_clients site-1 --cross_site_eval"
                ),
            ),
            _row(
                "keep",
                "changed_comparison",
                "0.700000",
                base_candidate="baseline",
                run_command=(
                    "python job.py --aggregator median --aggregator_data_kind statistics --final_eval_clients all"
                ),
            ),
        ],
    )

    summary = _generate(reporter, tmp_path, monkeypatch)
    warnings = "\n".join(summary["warnings"])

    assert "aggregator" in warnings
    assert "aggregator_data_kind" in warnings
    assert "cross_site_eval" in warnings
    assert "final_eval_clients" in warnings
    assert summary["best_command_changes"]["aggregator"] == {"baseline": "weighted", "best": "median"}
    assert summary["best_command_changes"]["aggregator_data_kind"] == {
        "baseline": "weight",
        "best": "statistics",
    }
    assert summary["best_command_changes"]["cross_site_eval"] == {"baseline": True, "best": None}
    assert summary["best_command_changes"]["final_eval_clients"] == {"baseline": "site-1", "best": "all"}


def test_report_surfaces_abandoned_candidates_and_state_ledger_disagreements(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    state_path = tmp_path / ".nvflare/autofl/campaign_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state.update(
        {
            "abandoned_candidates": 3,
            "candidate_attempts": 99,
            "baseline_score": 0.4,
            "improvement": 0.1,
        }
    )
    state_path.write_text(json.dumps(state), encoding="utf-8")

    summary = _generate(reporter, tmp_path, monkeypatch)
    report = tmp_path.joinpath("autofl_final_report.md").read_text(encoding="utf-8")
    warnings = "\n".join(summary["warnings"])

    assert summary["abandoned_candidates"] == 3
    assert summary["state_accounting"]["consistent"] is False
    assert summary["state_accounting"]["ledger"] == {
        "candidate_attempts": 4,
        "baseline_score": 0.5,
        "improvement": pytest.approx(0.15),
    }
    assert "candidate_attempts disagrees" in warnings
    assert "baseline_score disagrees" in warnings
    assert "improvement disagrees" in warnings
    assert "- Abandoned candidates: `3`" in report


def test_report_state_accounting_matches_authoritative_state(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    state_path = tmp_path / ".nvflare/autofl/campaign_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state.update(
        {
            "abandoned_candidates": 0,
            "candidate_attempts": 4,
            "baseline_score": 0.5,
            "improvement": 0.15,
        }
    )
    state_path.write_text(json.dumps(state), encoding="utf-8")

    summary = _generate(reporter, tmp_path, monkeypatch)

    assert summary["state_accounting"]["consistent"] is True
    assert not any("disagrees with the ledger" in warning for warning in summary["warnings"])


def test_report_state_accounting_matches_authoritative_ledger_path(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    state_path = tmp_path / ".nvflare/autofl/campaign_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["results"] = "results.tsv"
    state_path.write_text(json.dumps(state), encoding="utf-8")

    summary = _generate(reporter, tmp_path, monkeypatch)

    assert summary["state_accounting"]["consistent"] is True
    assert summary["state_accounting"]["campaign_state"]["results"] == "results.tsv"
    assert not any("Campaign state names ledger" in warning for warning in summary["warnings"])


def test_report_state_accounting_warns_on_authoritative_ledger_path_mismatch(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    state_path = tmp_path / ".nvflare/autofl/campaign_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["results"] = "other-results.tsv"
    state_path.write_text(json.dumps(state), encoding="utf-8")

    summary = _generate(reporter, tmp_path, monkeypatch)
    warnings = "\n".join(summary["warnings"])

    assert summary["state_accounting"]["consistent"] is False
    assert f"Campaign state names ledger {(tmp_path / 'other-results.tsv').resolve()}" in warnings
    assert f"report was generated from {(tmp_path / 'results.tsv').resolve()}" in warnings


def test_report_state_accounting_warns_on_unresolvable_authoritative_ledger_path(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    state_path = tmp_path / ".nvflare/autofl/campaign_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["results"] = "~nvflare-user-that-does-not-exist-4845/results.tsv"
    state_path.write_text(json.dumps(state), encoding="utf-8")

    summary = _generate(reporter, tmp_path, monkeypatch)
    warnings = "\n".join(summary["warnings"])

    assert summary["state_accounting"]["consistent"] is False
    assert "Campaign state results is invalid" in warnings
    assert "~nvflare-user-that-does-not-exist-4845/results.tsv" in warnings


def test_report_state_accounting_matches_campaign_guard_output(tmp_path, monkeypatch):
    reporter = _load_reporter()
    guard = _load_autofl_script("campaign_guard")
    rows = _write_campaign(tmp_path)
    results_path = tmp_path / "results.tsv"
    state = guard.guard_state_for_rows(
        rows,
        results_path=str(results_path.resolve()),
        max_candidates=4,
    )
    tmp_path.joinpath(".nvflare/autofl/campaign_state.json").write_text(json.dumps(state), encoding="utf-8")

    summary = _generate(reporter, tmp_path, monkeypatch)

    assert state["final_response_allowed"] is True
    assert summary["state_accounting"]["consistent"] is True
    assert summary["state_accounting"]["ledger"] == {
        "candidate_attempts": state["candidate_attempts"],
        "baseline_score": state["baseline_score"],
        "improvement": pytest.approx(state["improvement"]),
    }
    assert summary["state_accounting"]["campaign_state"]["results"] == str(results_path.resolve())


@pytest.mark.parametrize("value", ["three", -1])
def test_report_omits_invalid_abandoned_candidate_count(tmp_path, monkeypatch, value):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    state_path = tmp_path / ".nvflare/autofl/campaign_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["abandoned_candidates"] = value
    state_path.write_text(json.dumps(state), encoding="utf-8")

    summary = _generate(reporter, tmp_path, monkeypatch)

    assert summary["abandoned_candidates"] is None
    assert summary["state_accounting"]["consistent"] is False
    assert any(
        f"Campaign state abandoned_candidates is invalid: {value!r}; it was not reported." == warning
        for warning in summary["warnings"]
    )


def test_report_records_agent_context_without_git(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    context = tmp_path / "agent.json"
    context.write_text(json.dumps({"provider": "codex", "notes": "stopped by user"}), encoding="utf-8")

    summary = _generate(
        reporter,
        tmp_path,
        monkeypatch,
        "--metric",
        "loss",
        "--agent-context",
        str(context),
        "--agent-model",
        "gpt-test",
        "--reasoning-effort",
        "high",
    )

    assert not tmp_path.joinpath(".git").exists()
    assert summary["objective"]["mode"] == "max"
    assert summary["best"]["name"] == "inherited_tuning"
    assert summary["agent_context"] == {
        "model": "gpt-test",
        "notes": "stopped by user",
        "provider": "codex",
        "reasoning_effort": "high",
    }


def test_report_supports_native_minimization_contract(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    _write_rows(
        tmp_path,
        [
            _row("baseline", "baseline", "1.0"),
            _row("keep", "lower_loss", "0.6", base_candidate="baseline"),
            _row("discard", "higher_loss", "0.8", base_candidate="lower_loss"),
        ],
    )
    _set_minimization_contract(tmp_path)

    summary = _generate(reporter, tmp_path, monkeypatch)
    report = tmp_path.joinpath("autofl_final_report.md").read_text(encoding="utf-8")

    assert summary["objective"]["mode"] == "min"
    assert summary["objective"]["mode_contract_source"] == "job:key_metric_mode"
    assert summary["best"]["name"] == "lower_loss"
    assert summary["selection"]["improvement_from_baseline"] == pytest.approx(0.4)
    assert summary["state_accounting"]["consistent"] is True
    assert summary["literature_reviews"] == []
    assert summary["outcome_summary"]["literature"] == {"counts": {}, "strongest_helped": None}
    assert "`min` direction" in report
    assert "No literature checkpoints were recorded in the ledger." in report


def test_report_adjusts_literature_improvement_for_minimization(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    _write_rows(
        tmp_path,
        [
            _row("baseline", "baseline", "1.0"),
            _row("literature", "loss_review", literature_event_id="lit-min"),
            _row("keep", "lower_loss", "0.6", base_candidate="baseline", literature_event_id="lit-min"),
            _row("discard", "higher_loss", "0.8", base_candidate="lower_loss", literature_event_id="lit-min"),
        ],
    )
    _set_minimization_contract(tmp_path)

    summary = _generate(reporter, tmp_path, monkeypatch)
    report = tmp_path.joinpath("autofl_final_report.md").read_text(encoding="utf-8")

    literature = summary["outcome_summary"]["literature"]["strongest_helped"]
    assert literature["incumbent_score"] == pytest.approx(1.0)
    assert literature["delta_from_incumbent"] == pytest.approx(-0.4)
    assert literature["improvement_from_incumbent"] == pytest.approx(0.4)
    assert (
        "Strongest literature-linked improvement: `loss_review` led to `lower_loss` with objective improvement "
        "`+0.400000` versus its incumbent."
    ) in report


def test_report_omits_strongest_literature_headline_without_incumbent(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    _write_rows(
        tmp_path,
        [
            _row("baseline", "baseline"),
            _row("literature", "early_review", literature_event_id="lit-early"),
            _row("keep", "early_candidate", "0.7", literature_event_id="lit-early"),
        ],
    )

    summary = _generate(reporter, tmp_path, monkeypatch)
    report = tmp_path.joinpath("autofl_final_report.md").read_text(encoding="utf-8")

    literature = summary["literature_reviews"][0]
    assert literature["outcome"] == "helped"
    assert literature["incumbent_score"] is None
    assert literature["improvement_from_incumbent"] is None
    assert summary["outcome_summary"]["literature"]["strongest_helped"] is None
    assert "Strongest literature-linked improvement:" not in report


def test_report_keeps_strict_improvement_independent_of_plateau_tolerance(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    _write_rows(
        tmp_path,
        [
            _row("baseline", "baseline", "0.5000"),
            _row("keep", "small_retained_gain", "0.5002", base_candidate="baseline"),
        ],
    )
    state_path = tmp_path / ".nvflare/autofl/campaign_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state.update(
        {
            "baseline_score": 0.5,
            "best_score": 0.5002,
            "improvement": 0.0002,
            "plateau": {"min_delta": 0.0005},
        }
    )
    state_path.write_text(json.dumps(state), encoding="utf-8")

    summary = _generate(reporter, tmp_path, monkeypatch)

    assert summary["best"]["name"] == "small_retained_gain"
    assert summary["selection"]["improvement_from_baseline"] == pytest.approx(0.0002)
    assert [item["name"] for item in summary["outcome_summary"]["helped"]] == ["small_retained_gain"]


def test_report_rejects_legacy_minimization_without_provenance(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    tmp_path.joinpath("autofl.yaml").write_text("objective:\n  metric: loss\n  mode: min\n", encoding="utf-8")
    state_path = tmp_path / ".nvflare/autofl/campaign_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["mode"] = "min"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args, **kwargs: pytest.fail("plot must not run"))

    with pytest.raises(ValueError, match="lacks native metric-direction provenance"):
        reporter.generate(reporter.parse_args([str(tmp_path)]))


def test_report_rejects_conflicting_metric_directions(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    tmp_path.joinpath("autofl.yaml").write_text(
        "objective:\n  metric: loss\n  mode: min\n  mode_contract_source: job:key_metric_mode\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(reporter, "refresh_plot", lambda *args, **kwargs: pytest.fail("plot must not run"))

    with pytest.raises(ValueError, match="metric direction disagrees"):
        reporter.generate(reporter.parse_args([str(tmp_path)]))


def test_report_keeps_existing_plot_when_refresh_fails(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    monkeypatch.setattr(reporter, "default_plotter_path", lambda: tmp_path / "missing_plotter.py")

    summary = reporter.generate(reporter.parse_args([str(tmp_path)]))

    assert tmp_path.joinpath("progress.png").read_bytes() == b"\x89PNG\r\n\x1a\nexisting plot"
    assert any("plotter not found" in warning for warning in summary["warnings"])
    assert summary["artifacts"]["progress_plot_available"] is True


def test_report_keeps_local_plot_when_replace_fails(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    plot = tmp_path / "progress.png"
    original = plot.read_bytes()
    replace = os.replace

    def render(results, output, metric, mode):
        output.write_bytes(reporter.PNG_SIGNATURE + b"new plot")

    def deny_plot_replace(staged, output):
        if output == plot:
            raise PermissionError("plot is read-only")
        replace(staged, output)

    monkeypatch.setattr(reporter, "refresh_plot", render)
    monkeypatch.setattr(reporter.os, "replace", deny_plot_replace)
    summary = reporter.generate(reporter.parse_args([str(tmp_path)]))

    assert plot.read_bytes() == original
    assert any("plot is read-only" in warning for warning in summary["warnings"])
    assert summary["artifacts"]["progress_plot_available"] is True


def test_report_reads_best_candidate_manifest_when_available(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    manifest_path = tmp_path / ".nvflare/autofl/candidates/inherited_tuning/candidate_manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "nvflare.autofl.candidate.v1",
                "candidate_id": "inherited_tuning",
                "base_candidate": "algorithm_code",
                "hypothesis": "tune retained algorithm",
                "run_args": ["--lr", "0.01"],
                "changed_files": [],
                "created_files": [],
                "candidate_kind": "argument_only",
                "algorithm_family": "drift_correction",
                "literature_event_id": "lit-0001",
                "candidate_source_sha256": "c" * 64,
                "fixed_budget_sha256": "d" * 64,
                "patch_sha256": "b" * 64,
                "status": "keep",
            }
        ),
        encoding="utf-8",
    )

    summary = _generate(reporter, tmp_path, monkeypatch)

    assert summary["best_manifest"]["available"] is True
    assert summary["best_manifest"]["candidate_id"] == "inherited_tuning"
    assert summary["best_manifest"]["budget_sha256"] == "d" * 64
    assert summary["best_manifest"]["candidate_kind"] == "argument_only"
    assert summary["best_manifest"]["literature_event_id"] == "lit-0001"
    assert summary["best_manifest"]["recorded_path"] == (
        ".nvflare/autofl/candidates/inherited_tuning/candidate_manifest.json"
    )
    assert summary["best_manifest"]["resolved_path"] == str(manifest_path.resolve())
    assert summary["best_manifest"]["resolution"] == "recorded"


def test_report_resolves_relocated_best_candidate_manifest(tmp_path, monkeypatch):
    reporter = _load_reporter()
    rows = _write_campaign(tmp_path)
    recorded_path = "/workspace/job/.nvflare/autofl/candidates/inherited_tuning/candidate_manifest.json"
    rows[4]["candidate_manifest"] = recorded_path
    _write_rows(tmp_path, rows)
    manifest_path = tmp_path / ".nvflare/autofl/candidates/inherited_tuning/candidate_manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "nvflare.autofl.candidate.v1",
                "candidate_id": "inherited_tuning",
                "fixed_budget_sha256": "d" * 64,
                "status": "keep",
            }
        ),
        encoding="utf-8",
    )

    summary = _generate(reporter, tmp_path, monkeypatch)

    assert summary["best_manifest"]["available"] is True
    assert summary["best_manifest"]["candidate_id"] == "inherited_tuning"
    assert summary["best_manifest"]["budget_sha256"] == "d" * 64
    assert summary["best_manifest"]["recorded_path"] == recorded_path
    assert summary["best_manifest"]["resolved_path"] == str(manifest_path.resolve())
    assert summary["best_manifest"]["path"] == str(manifest_path.resolve())
    assert summary["best_manifest"]["resolution"] == "campaign_local"
    report = tmp_path.joinpath("autofl_final_report.md").read_text(encoding="utf-8")
    assert recorded_path in report
    assert str(manifest_path.resolve()) in report


def test_report_rejects_relocated_manifest_with_mismatched_candidate_id(tmp_path, monkeypatch):
    reporter = _load_reporter()
    rows = _write_campaign(tmp_path)
    rows[4]["candidate_manifest"] = "/workspace/job/.nvflare/autofl/candidates/inherited_tuning/candidate_manifest.json"
    _write_rows(tmp_path, rows)
    manifest_path = tmp_path / ".nvflare/autofl/candidates/inherited_tuning/candidate_manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "nvflare.autofl.candidate.v1",
                "candidate_id": "different_candidate",
                "fixed_budget_sha256": "d" * 64,
                "status": "keep",
            }
        ),
        encoding="utf-8",
    )

    summary = _generate(reporter, tmp_path, monkeypatch)

    assert summary["best_manifest"]["available"] is False
    assert summary["best_manifest"]["resolution"] == "campaign_local"
    assert summary["best_manifest"]["resolved_path"] == str(manifest_path.resolve())
    assert "candidate manifest ID mismatch" in summary["best_manifest"]["error"]
    assert "budget_sha256" not in summary["best_manifest"]


@pytest.mark.parametrize("invalid_content", [None, b"not a png"])
def test_report_degrades_when_progress_artifact_is_unavailable(tmp_path, monkeypatch, invalid_content):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    progress_path = tmp_path.joinpath("progress.png")
    if invalid_content is None:
        progress_path.unlink()
    else:
        progress_path.write_bytes(invalid_content)
    monkeypatch.setattr(reporter, "default_plotter_path", lambda: tmp_path / "missing_plotter.py")

    summary = reporter.generate(reporter.parse_args([str(tmp_path)]))
    report = tmp_path.joinpath("autofl_final_report.md").read_text(encoding="utf-8")

    assert summary["artifacts"]["progress_plot_available"] is False
    assert "Progress plot unavailable" in report
    assert "![Auto-FL progress]" not in report
    assert tmp_path.joinpath("autofl_report_summary.json").is_file()
    if invalid_content is not None:
        assert progress_path.read_bytes() == invalid_content


def test_report_normalizes_malformed_optional_contract_sections(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    tmp_path.joinpath("autofl.yaml").write_text(
        "objective: []\nenvironment: sim\nbudget: null\n",
        encoding="utf-8",
    )

    summary = _generate(reporter, tmp_path, monkeypatch)
    warnings = "\n".join(summary["warnings"])

    assert summary["objective"]["optimization_metric"] == "score"
    assert summary["objective"]["metric_source"] == "NVFlare metric artifacts"
    assert summary["environment"] == "not declared"
    assert summary["declared_fixed_budget"] == {}
    assert "section 'objective' is list" in warnings
    assert "section 'environment' is str" in warnings
    assert "section 'budget' is null" in warnings


def test_report_separates_metric_measurement_and_contract_sources(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    tmp_path.joinpath("autofl.yaml").write_text(
        "objective:\n"
        "  requested_metric: accuracy\n"
        "  optimization_metric: test_accuracy\n"
        "  metric_contract_source: arg:key_metric\n",
        encoding="utf-8",
    )

    summary = _generate(reporter, tmp_path, monkeypatch)

    assert summary["objective"]["metric_source"] == "NVFlare metric artifacts"
    assert summary["objective"]["metric_contract_source"] == "arg:key_metric"


def test_crash_only_attempts_do_not_trigger_test_metric_selection_warning(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    rows = [
        _row("baseline", "baseline", "0.500000", metric_name="test_accuracy"),
        _row("crash", "candidate_1", failure_reason="exit_code=1"),
        _row("crash", "candidate_2", failure_reason="exit_code=1"),
    ]
    _write_rows(tmp_path, rows)

    summary = _generate(reporter, tmp_path, monkeypatch)

    assert not any("selected against a test-like metric" in warning for warning in summary["warnings"])


def test_campaign_cannot_supply_an_executable_plotter(tmp_path):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    plotter = tmp_path / "plot_progress.py"
    plotter.write_text("from pathlib import Path\nPath(__file__).with_suffix('.executed').touch()\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must identify the installed Auto-FL plotter"):
        reporter.generate(reporter.parse_args([str(tmp_path), "--plotter", plotter.name]))
    assert not plotter.with_suffix(".executed").exists()
    assert not (tmp_path / "autofl_final_report.md").exists()


def test_relative_reference_to_installed_plotter_is_accepted(tmp_path, monkeypatch):
    reporter = _load_reporter()
    _write_campaign(tmp_path)
    relative = os.path.relpath(reporter.default_plotter_path(), tmp_path)
    summary = _generate(reporter, tmp_path, monkeypatch, "--plotter", relative)
    assert summary["artifacts"]["progress_plot_available"] is True


def test_refresh_plot_reloads_plotter_without_leaking_module(tmp_path, monkeypatch):
    reporter = _load_reporter()
    results_path = tmp_path / "results.tsv"
    results_path.write_text("status\tname\n", encoding="utf-8")
    output_path = tmp_path / "progress.png"
    module_name = "nvflare_autofl_report_plotter"

    for marker in ("first", "second"):
        plotter_path = tmp_path / f"plot_{marker}.py"
        plotter_path.write_text(
            "from pathlib import Path\n"
            "def load_results(path):\n"
            "    return []\n"
            "def plot_progress(records, output, metric_label, mode='max', max_labels=6):\n"
            "    assert metric_label == 'accuracy'\n"
            "    assert mode == 'max'\n"
            f"    Path(output).write_text('{marker}', encoding='utf-8')\n",
            encoding="utf-8",
        )

        monkeypatch.setattr(reporter, "default_plotter_path", lambda: plotter_path)
        assert reporter.refresh_plot(results_path, output_path, "accuracy") is None
        assert output_path.read_text(encoding="utf-8") == marker
        assert module_name not in sys.modules


def test_refresh_plot_tolerates_legacy_plotter_only_for_max_mode(tmp_path, monkeypatch):
    reporter = _load_reporter()
    results_path = tmp_path / "results.tsv"
    results_path.write_text("status\tname\n", encoding="utf-8")
    output_path = tmp_path / "progress.png"
    plotter_path = tmp_path / "legacy_plotter.py"
    plotter_path.write_text(
        "from pathlib import Path\n"
        "def load_results(path):\n"
        "    return []\n"
        "def plot_progress(records, output, metric_label):\n"
        "    Path(output).write_text(f'refreshed:{metric_label}', encoding='utf-8')\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(reporter, "default_plotter_path", lambda: plotter_path)
    assert reporter.refresh_plot(results_path, output_path, "accuracy", mode="max") is None
    assert output_path.read_text(encoding="utf-8") == "refreshed:accuracy"

    output_path.write_text("existing", encoding="utf-8")
    warning = reporter.refresh_plot(results_path, output_path, "loss", mode="min")
    assert "cannot represent mode='min'" in warning
    assert output_path.read_text(encoding="utf-8") == "existing"


def test_refresh_plot_uses_merged_product_plotter_contract(tmp_path):
    pytest.importorskip("matplotlib")
    reporter = _load_reporter()
    results_path = tmp_path / "results.tsv"
    _write_rows(
        tmp_path,
        [
            _row("baseline", "baseline", "0.5"),
            _row("keep", "candidate", "0.6"),
        ],
    )
    output_path = tmp_path / "progress.png"

    assert reporter.refresh_plot(results_path, output_path, "test_accuracy") is None
    assert reporter.is_png(output_path)


def test_candidate_lineage_marks_cycles_incomplete():
    reporter = _load_reporter()
    fields = {
        "score": 0.5,
        "runtime_seconds": 1.0,
        "changed_files": "none",
        "diff_summary": "candidate",
        "run_command": "python job.py",
        "artifacts": "runs/candidate",
        "failure_reason": "",
        "candidate_manifest": "",
        "patch_sha256": "",
    }
    first = reporter.RunRecord(index=0, status="keep", name="first", base_candidate="second", **fields)
    second = reporter.RunRecord(index=1, status="keep", name="second", base_candidate="first", **fields)

    assert reporter.candidate_lineage(second, [first, second])["complete"] is False


def test_candidate_lineage_requires_baseline_status_not_name():
    reporter = _load_reporter()
    fields = {
        "score": 0.5,
        "runtime_seconds": 1.0,
        "changed_files": "none",
        "diff_summary": "candidate",
        "run_command": "python job.py",
        "artifacts": "runs/candidate",
        "failure_reason": "",
        "candidate_manifest": "",
        "patch_sha256": "",
    }
    named_baseline = reporter.RunRecord(
        index=0,
        status="keep",
        name="baseline",
        base_candidate="",
        **fields,
    )

    assert reporter.candidate_lineage(named_baseline, [named_baseline])["complete"] is False


def test_campaign_local_manifest_path_rejects_traversal_identifiers(tmp_path):
    reporter = _load_reporter()

    for candidate_id in ("../outside", "/tmp/outside", r"..\outside", ".", ".."):
        assert reporter.campaign_local_manifest_path(tmp_path, candidate_id) is None


def test_budget_comparison_accepts_numeric_equivalence():
    reporter = _load_reporter()

    assert reporter.values_equal("8.0", 8)
    assert not reporter.values_equal("8.1", 8)


def test_report_attempt_and_baseline_rules_match_campaign_guard():
    reporter = _load_reporter()
    guard = _load_autofl_script("campaign_guard")
    cases = [
        {"status": "baseline", "name": "control", "run_command": "python job.py"},
        {"status": "keep", "name": "baseline", "run_command": "python job.py"},
        {"status": "discard", "name": "baseline_seed_1", "run_command": "python job.py"},
        {"status": "discard", "name": "control", "run_command": "python job.py --name baseline"},
        {"status": "keep", "name": "candidate_1", "run_command": "python job.py"},
    ]

    assert reporter.ATTEMPT_STATUSES == guard.ATTEMPT_STATUSES
    for index, case in enumerate(cases):
        record = reporter.RunRecord(
            index=index,
            score=0.5,
            runtime_seconds=1.0,
            changed_files="",
            diff_summary="",
            artifacts="",
            failure_reason="",
            candidate_manifest="",
            base_candidate="",
            patch_sha256="",
            **case,
        )
        assert reporter.is_baseline(record) == guard.is_baseline(case)


def test_report_training_budget_vocabulary_matches_campaign_runner():
    reporter = _load_reporter()
    runner = _load_autofl_script("run_job_campaign")
    expected = (
        set(runner.COMPARISON_BUDGET_TO_CLI)
        | set(runner.COMPARISON_BUDGET_TO_CLI.values())
        | set(runner.FIXED_BUDGET_TO_CLI)
        | set(runner.FIXED_BUDGET_TO_CLI.values())
        | {"aggregator_data_kind", "cross_site_eval"}
    )

    assert reporter.TRAINING_BUDGET_ARGS == expected
    assert reporter.FALLBACK_TRAINING_BUDGET_ARGS == expected


@pytest.mark.parametrize(
    ("score", "incumbent", "mode", "expected_better", "expected_improvement"),
    [
        (0.8, 0.7, "max", True, 0.1),
        (0.6, 0.7, "min", True, 0.1),
        (0.7, 0.7, "max", False, 0.0),
    ],
)
def test_report_comparison_contract_matches_campaign_guard(
    score, incumbent, mode, expected_better, expected_improvement
):
    reporter = _load_reporter()
    guard = _load_autofl_script("campaign_guard")

    assert reporter.campaign_guard_contract() is not None
    assert reporter.validate_mode(mode) == guard.validate_mode(mode)
    assert reporter.better(score, incumbent, mode) is expected_better
    assert reporter.better(score, incumbent, mode) == guard.better(score, incumbent, mode)
    assert reporter.improvement_amount(score, incumbent, mode) == pytest.approx(expected_improvement)
    assert reporter.improvement_amount(score, incumbent, mode) == pytest.approx(
        guard.improvement_over_baseline(incumbent, score, mode)
    )


def test_report_comparison_contract_has_standalone_fallback(monkeypatch):
    reporter = _load_reporter()
    monkeypatch.setattr(reporter, "campaign_guard_contract", lambda: None)

    assert reporter.validate_mode(" MIN ") == "min"
    assert reporter.better(0.6, 0.7, "min") is True
    assert reporter.improvement_amount(0.6, 0.7, "min") == pytest.approx(0.1)


def test_report_training_budget_vocabulary_falls_back_when_runner_is_missing(tmp_path, monkeypatch):
    reporter = _load_reporter()
    monkeypatch.setattr(reporter, "product_autofl_script_path", lambda _name: tmp_path / "missing_runner.py")

    assert reporter.load_training_budget_args() == reporter.FALLBACK_TRAINING_BUDGET_ARGS


def test_report_training_budget_vocabulary_falls_back_when_runner_spec_is_unavailable(tmp_path, monkeypatch):
    reporter = _load_reporter()
    runner_path = tmp_path / "run_job_campaign.py"
    runner_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(reporter, "product_autofl_script_path", lambda _name: runner_path)
    monkeypatch.setattr(reporter.importlib.util, "spec_from_file_location", lambda *_args, **_kwargs: None)

    assert reporter.load_training_budget_args() == reporter.FALLBACK_TRAINING_BUDGET_ARGS


def test_report_training_budget_vocabulary_falls_back_for_invalid_runner_contract(tmp_path, monkeypatch):
    reporter = _load_reporter()
    runner_path = tmp_path / "run_job_campaign.py"
    runner_path.write_text(
        "COMPARISON_BUDGET_TO_CLI = []\nFIXED_BUDGET_TO_CLI = {}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(reporter, "product_autofl_script_path", lambda _name: runner_path)

    assert reporter.load_training_budget_args() == reporter.FALLBACK_TRAINING_BUDGET_ARGS


def test_report_training_budget_vocabulary_falls_back_when_runner_import_fails(tmp_path, monkeypatch):
    reporter = _load_reporter()
    runner_path = tmp_path / "run_job_campaign.py"
    runner_path.write_text("raise RuntimeError('invalid runner')\n", encoding="utf-8")
    monkeypatch.setattr(reporter, "product_autofl_script_path", lambda _name: runner_path)

    assert reporter.load_training_budget_args() == reporter.FALLBACK_TRAINING_BUDGET_ARGS


def test_report_campaign_guard_contract_falls_back_on_system_exit(tmp_path, monkeypatch):
    reporter = _load_reporter()
    guard_path = tmp_path / "campaign_guard.py"
    guard_path.write_text("raise SystemExit(2)\n", encoding="utf-8")
    monkeypatch.setattr(reporter, "product_autofl_script_path", lambda _name: guard_path)

    assert reporter.load_campaign_guard_contract() is None


def test_report_campaign_guard_contract_load_is_lazy_and_cached(monkeypatch):
    reporter = _load_reporter()
    calls = []
    monkeypatch.setattr(reporter, "load_campaign_guard_contract", lambda: calls.append(True))

    assert calls == []
    assert reporter.campaign_guard_contract() is None
    assert reporter.campaign_guard_contract() is None
    assert calls == [True]


@pytest.mark.parametrize("seconds", [0.0, 45.0, 3599.0, 3600.0])
def test_report_runtime_format_matches_progress_plotter(seconds):
    reporter = _load_reporter()
    plotter = _load_autofl_script("plot_progress")

    assert reporter.format_runtime(seconds) == plotter.format_runtime(seconds)
