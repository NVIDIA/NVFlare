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

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pytest
import torch

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey, ReservedKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.workspace import Workspace
from nvflare.app_common.abstract.model import make_model_learnable
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.np.constants import NPConstants
from nvflare.app_common.np.np_model_persistor import NPModelPersistor
from nvflare.app_common.widgets.model_history import ModelHistory, model_history_path, validate_model_history
from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor
from nvflare.app_opt.sklearn.joblib_model_param_persistor import JoblibModelParamPersistor


@pytest.fixture
def context(tmp_path):
    (tmp_path / "startup").mkdir()
    (tmp_path / "local").mkdir()
    workspace = Workspace(str(tmp_path), site_name="server")
    ctx = FLContext()
    ctx.put(ReservedKey.ENGINE, SimpleNamespace(get_workspace=lambda: workspace), private=True, sticky=False)
    ctx.put(ReservedKey.RUN_NUM, "job", private=False, sticky=True)
    ctx.set_prop(FLContextKey.APP_ROOT, str(tmp_path), private=True, sticky=True)
    return ctx


@pytest.mark.parametrize("backend", ["pt", "numpy", "sklearn"])
@pytest.mark.parametrize("interval", [1, 2])
@pytest.mark.parametrize("enabled", [False, True])
def test_native_round_history_preserves_values(tmp_path, context, backend, interval, enabled):
    if backend == "pt":
        persistor = PTFileModelPersistor(model=torch.nn.Linear(1, 1), allow_numpy_conversion=False)
        persistor.handle_event(EventType.START_RUN, context)
        persistor.load_model(context)
        latest = tmp_path / "FL_global_model.pt"

        def learnable(value):
            return make_model_learnable({"weight": torch.tensor([[float(value)]])}, {})

        def read(path):
            return torch.load(path, weights_only=True)["model"]["weight"].item()

    elif backend == "numpy":
        persistor = NPModelPersistor()
        latest = Path(context.get_workspace().get_result_root("job")) / "models" / "server.npy"

        def learnable(value):
            return make_model_learnable({NPConstants.NUMPY_KEY: np.array([float(value)])}, {})

        def read(path):
            return np.load(path).item()

    else:
        persistor = JoblibModelParamPersistor()
        persistor.handle_event(EventType.START_RUN, context)
        latest = tmp_path / "model_param.joblib"

        def learnable(value):
            return make_model_learnable({"value": value}, {})

        def read(path):
            return joblib.load(path)["value"]

    if enabled:
        ModelHistory(interval).handle_event(EventType.START_RUN, context)
    context.set_prop(AppConstants.NUM_ROUNDS, 3, private=True, sticky=False)
    for round_index in range(3):
        context.set_prop(AppConstants.CURRENT_ROUND, round_index, private=True, sticky=False)
        persistor.save(learnable(round_index + 1), context)
    assert read(latest) == 3
    history = latest.parent / "model_history"
    snapshots = sorted(history.iterdir()) if history.exists() else []
    expected_rounds = [n for n in range(1, 4) if enabled and n % interval == 0]
    assert [p.name for p in snapshots] == [f"round_{n:06d}_{latest.name}" for n in expected_rounds]
    assert [read(p) for p in snapshots] == expected_rounds


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2", None])
def test_rejects_invalid_interval(value):
    with pytest.raises(ValueError, match="positive integer"):
        validate_model_history(False, value)


def test_preserves_keras_filename_suffix(context, tmp_path):
    context.set_prop(AppConstants.CURRENT_ROUND, 0, private=True, sticky=False)
    assert model_history_path(str(tmp_path / "model.weights.h5"), context).endswith("round_000001_model.weights.h5")


@pytest.mark.parametrize("backend", ["disk_pt", "ccwf_numpy"])
def test_additional_native_formats_keep_independent_history(tmp_path, context, backend):
    ModelHistory().handle_event(EventType.START_RUN, context)
    if backend == "disk_pt":
        from safetensors.torch import load_file, save_file

        from nvflare.app_opt.pt.disk_fedavg_components import CURRENT_MODEL, SAVED_MODEL, DiskFedAvgPersistor
        from nvflare.app_opt.pt.lazy_tensor_dict import safetensors_refs

        persistor = DiskFedAvgPersistor(str(tmp_path / "unused.safetensors"))
        latest = tmp_path / SAVED_MODEL
        for round_index in range(2):
            current = tmp_path / CURRENT_MODEL
            save_file({"weight": torch.tensor([round_index + 1.0])}, str(current))
            context.set_prop(AppConstants.CURRENT_ROUND, round_index, private=True, sticky=False)
            persistor.save(make_model_learnable(safetensors_refs(str(current)), {}), context)
        snapshots = sorted((latest.parent / "model_history").iterdir())
        assert [load_file(str(path))["weight"].item() for path in snapshots] == [1.0, 2.0]
        assert load_file(str(latest))["weight"].item() == 2.0
    else:
        from nvflare.app_common.ccwf.comps.np_file_model_persistor import NPFileModelPersistor

        context.set_prop(FLContextKey.WORKSPACE_OBJECT, context.get_workspace(), private=True, sticky=False)
        persistor = NPFileModelPersistor()
        for round_index in range(2):
            context.set_prop(AppConstants.CURRENT_ROUND, round_index, private=True, sticky=False)
            persistor.save(make_model_learnable({NPConstants.NUMPY_KEY: np.array([round_index + 1])}, {}), context)
        snapshots = sorted(tmp_path.rglob("round_*.npy"))
        assert [np.load(path).item() for path in snapshots] == [1, 2]


def test_tensorflow_history_uses_loadable_native_weights(tmp_path, context):
    tf = pytest.importorskip("tensorflow")
    from nvflare.app_opt.tf.model_persistor import TFModelPersistor

    model = tf.keras.Sequential([tf.keras.layers.Input(shape=(1,)), tf.keras.layers.Dense(1)])
    persistor = TFModelPersistor(model=model)
    persistor._model_save_path = str(tmp_path / "tf_model.weights.h5")
    initial = persistor.load_model(context)
    ModelHistory().handle_event(EventType.START_RUN, context)
    for round_index in range(2):
        context.set_prop(AppConstants.CURRENT_ROUND, round_index, private=True, sticky=False)
        weights = {key: np.full_like(value, round_index + 1) for key, value in initial["weights"].items()}
        persistor.save(make_model_learnable(weights, {}), context)
    snapshots = sorted((tmp_path / "model_history").iterdir())
    assert len(snapshots) == 2
    for value, path in enumerate(snapshots, 1):
        model.load_weights(path)
        for weight in model.get_weights():
            np.testing.assert_array_equal(weight, np.full_like(weight, value))


def test_history_directory_cannot_escape_model_directory(tmp_path, context):
    model_root = tmp_path / "model"
    model_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (model_root / "model_history").symlink_to(outside, target_is_directory=True)
    context.set_prop(AppConstants.CURRENT_ROUND, 0, private=True, sticky=False)
    with pytest.raises(ValueError):
        model_history_path(str(model_root / "model.pt"), context)
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("sticky", [False, True])
def test_swarm_result_history_uses_result_round_without_changing_training_round(tmp_path, context, sticky):
    from nvflare.app_common.ccwf.client_ctl import ClientSideController

    context.set_prop(AppConstants.CURRENT_ROUND, 0, private=True, sticky=sticky)
    ModelHistory().handle_event(EventType.START_RUN, context)
    controller = SimpleNamespace(
        persistor=NPModelPersistor(), log_info=lambda *args: None, log_error=lambda *args: None
    )
    result = make_model_learnable({NPConstants.NUMPY_KEY: np.array([5])}, {})
    ClientSideController.record_last_result(controller, context, 4, result)
    snapshots = list(tmp_path.rglob("round_*.npy"))
    assert [path.name for path in snapshots] == ["round_000005_server.npy"]
    assert np.load(snapshots[0]).item() == 5
    assert context.get_prop(AppConstants.CURRENT_ROUND) == 0
    assert context.get_prop_detail(AppConstants.CURRENT_ROUND)["sticky"] is sticky
    assert context.get_prop_detail(AppConstants.MODEL_HISTORY_ROUND) is None


def test_swarm_history_round_is_restored_on_save_failure(context):
    from nvflare.app_common.ccwf.client_ctl import ClientSideController

    context.set_prop(AppConstants.CURRENT_ROUND, 0, private=True, sticky=True)
    ModelHistory().handle_event(EventType.START_RUN, context)

    def fail_save(*args):
        raise OSError("storage failed")

    controller = SimpleNamespace(
        persistor=SimpleNamespace(save=fail_save), log_info=lambda *args: None, log_error=lambda *args: None
    )
    with pytest.raises(OSError, match="storage failed"):
        ClientSideController.record_last_result(controller, context, 4, make_model_learnable({"weight": 5}, {}))
    assert context.get_prop(AppConstants.CURRENT_ROUND) == 0
    assert context.get_prop_detail(AppConstants.MODEL_HISTORY_ROUND) is None


@pytest.mark.parametrize("history_fails", [False, True])
def test_in_place_filter_is_undone_when_history_write_fails(context, monkeypatch, history_fails):
    from nvflare.app_common.abstract.persistor_filter import PersistorFilter

    class DoublingFilter(PersistorFilter):
        def process_pre_save(self, learnable, fl_ctx):
            learnable["weights"][NPConstants.NUMPY_KEY] *= 2
            return learnable

        def process_post_save(self, learnable, fl_ctx):
            learnable["weights"][NPConstants.NUMPY_KEY] /= 2
            return learnable

    persistor = NPModelPersistor()
    persistor.filter_id = "doubling"
    engine = context.get_engine()
    engine.get_component = {"doubling": DoublingFilter()}.get
    if history_fails:

        def fail(*args):
            raise OSError("history storage is full")

        monkeypatch.setattr(persistor, "save_model_history", fail)
    ModelHistory().handle_event(EventType.START_RUN, context)
    context.set_prop(AppConstants.CURRENT_ROUND, 0, private=True, sticky=False)
    model = make_model_learnable({NPConstants.NUMPY_KEY: np.array([3.0])}, {})
    with pytest.raises(OSError, match="history storage is full") if history_fails else nullcontext():
        persistor.save(model, context)
    saved = Path(context.get_workspace().get_result_root("job")) / "models" / "server.npy"
    assert np.load(saved).item() == 6
    assert model["weights"][NPConstants.NUMPY_KEY].item() == 3
