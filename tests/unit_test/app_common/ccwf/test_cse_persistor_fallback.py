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

"""Unit tests for Bug 2 fix: _prepare_local_model() persistor-first path.

Root cause: _prepare_local_model() called submit_model_executor.execute() which
for per-task Client API execution that launches a fresh subprocess with no trained model
state.  The best model is already on disk (saved by PTFileModelPersistor during
_process_final_result()).

Try the persistor first and fall back to the executor if no trained checkpoint
is available. Initial checkpoints remain eligible for global evaluation.

Additional correctness fixes over PR #4263:
- isinstance guard (not assert) — safe under python -O
- Prefer "best" inventory key when model_name contains "best" (avoids returning
  last-round model instead of best model — insertion order: FL_global_model first)
- Logs which inventory key was selected for auditability

Tests verify:
  1. Persistor returns model directly → OK, executor NOT called.
  2. persistor.get(name) returns None, inventory has "best_" key → selects "best_" key.
  3. persistor.get(name) returns None, no "best_" key → selects first loadable key.
  4. Persistor raises exception → warning logged, falls back to executor.
  5. No persistor → executor used directly.
  6. Persistor is not ModelPersistor → warning logged, falls back to executor.
  7. Empty inventory → falls back to executor.
  8. Executor fallback succeeds → OK.
  9. No persistor + no executor → BAD_REQUEST_DATA.
"""

from unittest.mock import MagicMock, patch

import pytest

from nvflare.apis.dxo import DXO, DataKind, from_shareable
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey, ReturnCode
from nvflare.apis.fl_context import FLContext
from nvflare.apis.signal import Signal
from nvflare.app_common.abstract.model_persistor import ModelPersistor
from nvflare.app_common.app_constant import ModelName
from nvflare.app_common.ccwf.common import Constant, ModelType
from nvflare.app_common.ccwf.cse_client_ctl import CrossSiteEvalClientController
from nvflare.fuel.sec.audit import AuditService

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_controller(persistor=None, submit_model_executor=None):
    """Build CrossSiteEvalClientController with mocked components, bypassing __init__."""
    ctrl = CrossSiteEvalClientController.__new__(CrossSiteEvalClientController)
    ctrl.persistor = persistor
    ctrl.submit_model_executor = submit_model_executor
    ctrl.submit_model_task_name = "submit_model"
    ctrl.logger = MagicMock()
    ctrl.log_info = MagicMock()
    ctrl.log_warning = MagicMock()
    ctrl.log_error = MagicMock()
    ctrl.log_exception = MagicMock()
    ctrl._set_prepared_model = MagicMock()
    return ctrl


def _make_fl_ctx():
    return MagicMock()


def _make_abort_signal():
    return MagicMock()


def _make_model_persistor(inventory=None, get_result=None):
    """Return a MagicMock spec'd as ModelPersistor with isinstance() support.

    Setting __class__ = ModelPersistor makes isinstance(mock, ModelPersistor)
    return True, which is required for the isinstance guard in _prepare_local_model()
    to pass and reach the persistor code path.
    """
    persistor = MagicMock(spec=ModelPersistor)
    persistor.__class__ = ModelPersistor  # isinstance(persistor, ModelPersistor) → True
    persistor.get.return_value = get_result  # None by default
    persistor.get_model_inventory.return_value = inventory if inventory is not None else {}
    return persistor


def _make_model_learnable():
    from nvflare.app_common.abstract.model import ModelLearnable

    ml = MagicMock(spec=ModelLearnable)
    # ModelLearnable is dict-like; MagicMock(spec=...) auto-mocks __len__ → 0, making
    # bool(ml) == False. The production code uses "if not model_learnable:" to skip
    # None returns, so the mock must be truthy to simulate a loaded model.
    ml.__len__.return_value = 1
    return ml


def _mock_dxo_patch():
    """Context manager: patches model_learnable_to_dxo to return a mock shareable."""
    from nvflare.apis.shareable import Shareable

    mock_dxo = MagicMock()
    mock_dxo.to_shareable.return_value = MagicMock(spec=Shareable)
    return patch("nvflare.app_common.ccwf.cse_client_ctl.model_learnable_to_dxo", return_value=mock_dxo)


def _ok_executor_result():
    from nvflare.apis.shareable import Shareable

    result = Shareable()
    result.set_return_code(ReturnCode.OK)
    return result


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestPrepareLocalModelPersistorFirst:

    @pytest.mark.parametrize(
        "source_name, saved, expected",
        [
            ("pretrained.pt", "last", 7.0),
            ("best_initial.pt", "last", 7.0),
            ("best_model", "last", 7.0),
            ("pretrained.pt", "best_and_last", 5.0),
            ("pretrained.pt", "none", 9.0),
        ],
    )
    def test_initial_checkpoint_is_only_a_global_candidate(
        self, tmp_path, isolated_fobs, monkeypatch, source_name, saved, expected
    ):
        torch = pytest.importorskip("torch")
        from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor

        auditor = MagicMock()
        auditor.add_event.return_value = "event"
        monkeypatch.setattr(AuditService, "the_auditor", auditor)
        source = tmp_path / "custom" / source_name
        source.parent.mkdir()
        torch.save({"weight": torch.tensor([1.0])}, source)
        ctx = FLContext()
        ctx.set_prop(FLContextKey.APP_ROOT, str(tmp_path))
        persistor = PTFileModelPersistor(source_ckpt_file_full_name=source_name, load_device="cpu")
        persistor.handle_event(EventType.START_RUN, ctx)
        if saved != "none":
            torch.save({"weight": torch.tensor([7.0])}, tmp_path / persistor.global_model_file_name)
        if saved == "best_and_last":
            torch.save({"weight": torch.tensor([5.0])}, tmp_path / persistor.best_global_model_file_name)

        ctrl = CrossSiteEvalClientController()
        ctrl.persistor = persistor
        ctrl.submit_model_executor = MagicMock()
        submitted = DXO(DataKind.WEIGHTS, {"weight": torch.tensor([9.0])})
        ctrl.submit_model_executor.execute.return_value = submitted.to_shareable()
        ctrl.inventory = persistor.get_model_inventory(ctx)
        assert ctrl._prepare_global_model(source_name, ctx).get_return_code() == ReturnCode.OK
        initial = ctrl._get_prepared_model(ModelType.GLOBAL, source_name)
        assert from_shareable(initial).data["weight"].item() == 1.0

        result = ctrl._prepare_local_model(ModelName.BEST_MODEL, ctx, Signal())
        assert result.get_return_code() == ReturnCode.OK
        local = ctrl._get_prepared_model(ModelType.LOCAL, ModelName.BEST_MODEL)
        assert from_shareable(local).data["weight"].item() == expected
        if saved == "none":
            ctrl.submit_model_executor.execute.assert_called_once()
        else:
            ctrl.submit_model_executor.execute.assert_not_called()

    @pytest.mark.parametrize("inventory_error", [None, NotImplementedError])
    def test_persistor_returns_model_directly_no_executor_call(self, inventory_error):
        """A persistor can support direct lookup without listing its models."""
        ml = _make_model_learnable()
        persistor = _make_model_persistor(get_result=ml)
        persistor.get_model_inventory.return_value = None
        persistor.get_model_inventory.side_effect = inventory_error
        executor = MagicMock()
        executor.execute.return_value = _ok_executor_result()
        ctrl = _make_controller(persistor=persistor, submit_model_executor=executor)
        ctx = _make_fl_ctx()
        ctrl.me = "site-1"
        ctrl.config = {
            Constant.EVAL_GLOBAL: True,
            Constant.EVAL_LOCAL: True,
            Constant.GLOBAL_CLIENT: ctrl.me,
            Constant.EVALUATEES: [ctrl.me],
            Constant.EVALUATORS: ["site-2"],
        }

        reply = ctrl.process_config(ctx)
        assert reply.get_return_code() == ReturnCode.OK
        assert Constant.GLOBAL_NAMES not in reply

        with _mock_dxo_patch():
            result = ctrl._prepare_local_model(ModelName.BEST_MODEL, ctx, _make_abort_signal())

        assert result.get_return_code() == ReturnCode.OK
        persistor.get.assert_called_once_with(ModelName.BEST_MODEL, ctx)
        executor.execute.assert_not_called()

    def test_best_key_preferred_when_model_name_contains_best(self):
        """Inventory scan: last "best_" key preferred when model_name contains "best".

        PTFileModelPersistor insertion order is FL_global_model → best_FL_global_model.
        We take the LAST "best" key so that an initial checkpoint named "best_*" (added
        first by PTFileModelPersistor) cannot shadow the actual trained best model.
        """
        ml = _make_model_learnable()

        def _get(key, fl_ctx):
            # Simulate PTFileModelPersistor: semantic names like "best_model" return None;
            # only filesystem-derived inventory keys ("best_FL_global_model") return the model.
            if key == "best_FL_global_model":
                return ml
            return None

        persistor = _make_model_persistor(
            inventory={"FL_global_model": MagicMock(), "best_FL_global_model": MagicMock()}
        )
        persistor.get.side_effect = _get
        ctrl = _make_controller(persistor=persistor)

        with _mock_dxo_patch():
            result = ctrl._prepare_local_model("best_model", _make_fl_ctx(), _make_abort_signal())

        assert result.get_return_code() == ReturnCode.OK
        # Log must mention the selected "best_" key
        log_msgs = " ".join(str(c) for c in ctrl.log_info.call_args_list)
        assert "best_FL_global_model" in log_msgs, (
            "Expected 'best_FL_global_model' in log (preferred over 'FL_global_model' "
            "because model_name contains 'best')"
        )

    def test_initial_best_ckpt_not_picked_over_trained_best(self):
        """Initial checkpoint with "best" in name must NOT shadow the trained best model.

        PTFileModelPersistor adds the source/initial checkpoint FIRST.  If it is
        named "best_initial_model", a first-match scan would incorrectly return the
        untrained initialisation instead of the trained best model (pcnudde's review).
        Fix: scan takes the LAST "best" key, not the first.
        """
        ml = _make_model_learnable()

        def _get(key, fl_ctx):
            if key == "best_FL_global_model":
                return ml
            return None

        # Inventory order mirrors PTFileModelPersistor: initial ckpt first, trained last
        persistor = _make_model_persistor(
            inventory={
                "best_initial_model": MagicMock(),  # initial ckpt — must NOT be chosen
                "FL_global_model": MagicMock(),
                "best_FL_global_model": MagicMock(),  # trained best — must be chosen
            }
        )
        persistor.get.side_effect = _get
        ctrl = _make_controller(persistor=persistor)

        with _mock_dxo_patch():
            result = ctrl._prepare_local_model("best_model", _make_fl_ctx(), _make_abort_signal())

        assert result.get_return_code() == ReturnCode.OK
        log_msgs = " ".join(str(c) for c in ctrl.log_info.call_args_list)
        assert "best_FL_global_model" in log_msgs, (
            "Expected last 'best' key 'best_FL_global_model' to be selected, "
            "not the initial checkpoint 'best_initial_model'"
        )

    def test_first_key_used_when_model_name_has_no_best(self):
        """Inventory scan: first key used when model_name does not contain "best"."""
        ml = _make_model_learnable()

        def _get(key, fl_ctx):
            if key == "FL_global_model":
                return ml
            return None

        persistor = _make_model_persistor(
            inventory={"FL_global_model": MagicMock(), "best_FL_global_model": MagicMock()}
        )
        persistor.get.side_effect = _get
        ctrl = _make_controller(persistor=persistor)

        with _mock_dxo_patch():
            result = ctrl._prepare_local_model("local_model", _make_fl_ctx(), _make_abort_signal())

        assert result.get_return_code() == ReturnCode.OK

    @pytest.mark.parametrize("operation", ["get", "get_model_inventory"])
    def test_persistor_exception_warns_and_falls_back_to_executor(self, operation):
        """A persistor read failure triggers a warning and executor fallback.

        The executor fallback ensures backward-compatibility for setups where
        the persistor is misconfigured but the executor works.
        """
        persistor = _make_model_persistor()
        getattr(persistor, operation).side_effect = RuntimeError("disk read error")

        executor = MagicMock()
        executor.execute.return_value = _ok_executor_result()

        ctrl = _make_controller(persistor=persistor, submit_model_executor=executor)
        ctrl._prepare_local_model("best_model", _make_fl_ctx(), _make_abort_signal())

        ctrl.log_warning.assert_called()
        warning_text = " ".join(str(c) for c in ctrl.log_warning.call_args_list)
        assert "persistor" in warning_text.lower(), "Warning must mention persistor failure"
        executor.execute.assert_called_once()

    def test_no_persistor_uses_executor_directly(self):
        """No persistor configured → executor used directly without warning."""
        executor = MagicMock()
        executor.execute.return_value = _ok_executor_result()

        ctrl = _make_controller(persistor=None, submit_model_executor=executor)
        result = ctrl._prepare_local_model("best_model", _make_fl_ctx(), _make_abort_signal())

        assert result.get_return_code() == ReturnCode.OK
        executor.execute.assert_called_once()
        ctrl.log_warning.assert_not_called()

    def test_persistor_not_model_persistor_warns_and_falls_back(self):
        """Persistor is not ModelPersistor → isinstance guard logs warning, falls back.

        Uses if-not-isinstance (not assert) so it is safe under python -O.
        """
        bad_persistor = MagicMock()  # not spec'd as ModelPersistor — isinstance returns False
        executor = MagicMock()
        executor.execute.return_value = _ok_executor_result()

        ctrl = _make_controller(persistor=bad_persistor, submit_model_executor=executor)
        ctrl._prepare_local_model("best_model", _make_fl_ctx(), _make_abort_signal())

        ctrl.log_warning.assert_called()
        executor.execute.assert_called_once()

    def test_inventory_key_returns_none_warns_and_falls_back(self):
        """Inventory key selected but persistor.get(chosen_key) returns None → warning logged, executor used.

        Covers the edge case where the checkpoint file is deleted between the
        inventory query and the actual read (e.g. workspace cleanup race).
        """
        # get() returns None for all keys — simulates deleted checkpoint
        persistor = _make_model_persistor(
            inventory={"best_FL_global_model": MagicMock()},
            get_result=None,
        )
        executor = MagicMock()
        executor.execute.return_value = _ok_executor_result()

        ctrl = _make_controller(persistor=persistor, submit_model_executor=executor)
        ctrl._prepare_local_model("best_model", _make_fl_ctx(), _make_abort_signal())

        # Must warn that the key was found but returned None
        ctrl.log_warning.assert_called()
        warning_text = " ".join(str(c) for c in ctrl.log_warning.call_args_list)
        assert "best_FL_global_model" in warning_text, "Warning must name the inventory key that returned None"
        executor.execute.assert_called_once()

    def test_empty_inventory_falls_back_to_executor(self):
        """persistor.get() returns None and inventory is empty → executor used."""
        persistor = _make_model_persistor(inventory={}, get_result=None)
        executor = MagicMock()
        executor.execute.return_value = _ok_executor_result()

        ctrl = _make_controller(persistor=persistor, submit_model_executor=executor)
        ctrl._prepare_local_model("best_model", _make_fl_ctx(), _make_abort_signal())

        executor.execute.assert_called_once()

    def test_executor_bad_return_code_gives_execution_exception(self):
        """Executor returns non-OK return code → EXECUTION_EXCEPTION."""
        from nvflare.apis.shareable import Shareable

        bad = Shareable()
        bad.set_return_code(ReturnCode.EXECUTION_EXCEPTION)

        executor = MagicMock()
        executor.execute.return_value = bad

        ctrl = _make_controller(persistor=None, submit_model_executor=executor)
        result = ctrl._prepare_local_model("best_model", _make_fl_ctx(), _make_abort_signal())

        assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION

    def test_no_persistor_no_executor_returns_bad_request(self):
        """No persistor AND no executor → BAD_REQUEST_DATA (nothing to load from)."""
        ctrl = _make_controller(persistor=None, submit_model_executor=None)
        result = ctrl._prepare_local_model("best_model", _make_fl_ctx(), _make_abort_signal())
        assert result.get_return_code() == ReturnCode.BAD_REQUEST_DATA
