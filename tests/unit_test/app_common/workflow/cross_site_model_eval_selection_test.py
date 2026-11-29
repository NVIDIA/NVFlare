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

import json
from unittest.mock import Mock, call

import pytest

from nvflare.apis.dxo import DXO, DataKind, from_file
from nvflare.apis.fl_constant import FLContextKey
from nvflare.apis.fl_context import FLContext
from nvflare.app_common.workflows.cross_site_model_eval import CrossSiteModelEval
from nvflare.fuel.sec import model_audit, task_audit
from nvflare.fuel.sec.audit import Auditor, AuditService


@pytest.fixture
def selection_audit(tmp_path, monkeypatch):
    path = tmp_path / "audit.jsonl"
    writer = Auditor(str(path))
    monkeypatch.setattr(AuditService, "the_auditor", writer)
    controller = CrossSiteModelEval()
    model_dir = tmp_path / "private-storage"
    model_dir.mkdir()
    controller._cross_val_models_dir = str(model_dir)
    for method in ("log_info", "log_exception", "system_panic"):
        monkeypatch.setattr(controller, method, Mock())
    controller._model_locator = Mock()
    ctx = FLContext()
    ctx.get_job_id = Mock(return_value="job-1")
    ctx.set_prop(FLContextKey.EFFECTIVE_JOB_SCOPE_NAME, "original-scope", private=True, sticky=False)
    yield controller, ctx, path
    writer.close()


def _read_audit(path):
    raw = path.read_text()
    for marker in ("private-first", "private-last", "private-weight", "private-storage", "private-error"):
        assert marker not in raw
    records = [json.loads(line) for line in raw.splitlines()]
    fields = {"event_id", "reference", "timestamp", "user", "action", "job", "scope", "message"}
    for record in records:
        assert record.keys() <= fields and all(isinstance(value, str) for value in record.values())
        assert (record["user"], record["job"], record["scope"]) == ("unknown", "job-1", "original-scope")
    return [(record["action"], record.get("message", "")) for record in records]


@pytest.mark.parametrize(
    "outcome, prepared_count",
    [("empty", 0), ("prepared", 2), ("unusable_candidate", 1), ("candidate_storage_failed", 1)],
)
def test_model_selection_keeps_prepared_candidates_and_original_return(
    selection_audit, monkeypatch, outcome, prepared_count
):
    controller, ctx, path = selection_audit
    first, last = "private-first", "private-last"
    dxo = DXO(DataKind.WEIGHTS, {"private-weight": 3})

    def candidates():
        if outcome != "empty":
            yield first
            # The second name is requested only after the first was stored.
            assert controller._val_results == {"SRV_" + first: {}}
            yield last

    locator = controller._model_locator
    locator.get_model_names.return_value = candidates()
    locator.locate_model.side_effect = [dxo, None if outcome == "unusable_candidate" else dxo]
    original_save = controller._save_dxo_content

    def save(name, *args):
        if name == "SRV_" + last and outcome == "candidate_storage_failed":
            raise OSError("private-error")
        return original_save(name, *args)

    monkeypatch.setattr(controller, "_save_dxo_content", save)
    successful = outcome in ("empty", "prepared")
    with task_audit.collect():
        assert controller._locate_server_models(ctx) is successful
        assert path.read_text() == ""

    locator.get_model_names.assert_called_once_with(ctx)
    assert locator.locate_model.call_args_list == ([] if outcome == "empty" else [call(first, ctx), call(last, ctx)])
    expected_names = ["SRV_" + name for name in (first, last)[:prepared_count]]
    assert list(controller._server_models) == expected_names
    assert controller._val_results == {name: {} for name in expected_names}
    for file in controller._server_models.values():
        assert from_file(file).data == dxo.data
    assert controller.system_panic.call_count == int(not successful)

    records = [
        ("model.selection.started", ""),
        ("model.selection.stage_returned", "stage=list_candidates"),
    ]
    if prepared_count:
        records.append(("model.selection.stage_returned", "stage=prepare_candidate"))
    if successful:
        records.append(("model.selection.returned", f"status={outcome}"))
    else:
        records.append(("model.selection.rejected", f"reason={outcome}"))
    assert _read_audit(path) == records


def test_model_selection_preserves_listing_exception(selection_audit):
    controller, ctx, path = selection_audit
    error = RuntimeError("private-error")
    controller._model_locator.get_model_names.side_effect = error

    with pytest.raises(RuntimeError) as caught:
        controller._locate_server_models(ctx)

    assert caught.value is error
    controller._model_locator.locate_model.assert_not_called()
    assert _read_audit(path) == [
        ("model.selection.started", ""),
        ("model.selection.stage_error", "stage=list_candidates"),
        ("model.selection.error", "stage=list_candidates"),
    ]


def test_model_selection_does_not_collect_independent_retrievals_in_one_batch(selection_audit, monkeypatch):
    controller, ctx, path = selection_audit
    monkeypatch.setattr(task_audit, "_MAX_PENDING", 6)
    names = ["one", "two", "three", "four"]
    locator = controller._model_locator
    locator.get_model_names.return_value = iter(names)
    dxo = DXO(DataKind.WEIGHTS, {"private-weight": 3})
    visible = []

    def locate(name, context):
        with model_audit.operation("retrieve", context) as audit:
            audit.returned(dxo)
        visible.append(_read_audit(path).count(("model.retrieve.returned", "status=value_returned")))
        return dxo

    locator.locate_model.side_effect = locate
    assert controller._locate_server_models(ctx) is True
    assert visible == [1, 2, 3, 4]
    records = _read_audit(path)
    assert records.count(("model.selection.stage_returned", "stage=prepare_candidate")) == 1
    assert records[-1] == ("model.selection.returned", "status=prepared")
