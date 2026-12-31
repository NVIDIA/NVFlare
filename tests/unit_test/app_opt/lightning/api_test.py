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
import inspect
import logging
import threading
import weakref
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.trainer.states import TrainerFn
from torch.utils.data import DataLoader, TensorDataset

from nvflare.app_common.abstract.fl_model import FLModel, MetaKey
from nvflare.app_common.app_constant import AlgorithmConstants
from nvflare.app_common.utils.fl_model_utils import FLModelUtils
from nvflare.app_opt.lightning.algorithm import _AlgorithmHandlerManager, _AlgorithmResult
from nvflare.app_opt.lightning.api import FLCallback, _FLCallbackBase, _StepSyncFLCallback
from nvflare.app_opt.lightning.api import patch as lightning_patch
from nvflare.app_opt.lightning.callbacks import RestoreState
from nvflare.app_opt.lightning.fedprox import _FedProxHandler
from nvflare.app_opt.lightning.scaffold import _ScaffoldHandler, _StateDictSnapshot
from nvflare.app_opt.pt.fedproxloss import PTFedProxLoss
from nvflare.client import api as client_api
from nvflare.client.api_spec import CLIENT_API_KEY
from nvflare.client.config import ConfigKey
from nvflare.client.in_process.api import InProcessClientAPI
from nvflare.fuel.data_event.data_bus import DataBus


class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)
        self.automatic_optimization = True


class BatchNormNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4)
        self.bn = nn.BatchNorm1d(4)
        self.automatic_optimization = True


class TinyLightningNet(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2, 2)

    def training_step(self, batch, batch_idx):
        inputs, labels = batch
        return F.cross_entropy(self.fc(inputs), labels)

    def validation_step(self, batch, batch_idx):
        inputs, labels = batch
        logits = self.fc(inputs)
        loss = F.cross_entropy(logits, labels)
        self.log("val_loss", loss, on_epoch=True, batch_size=inputs.shape[0])
        self.log(
            "accuracy",
            (logits.argmax(dim=1) == labels).float().mean(),
            on_step=False,
            on_epoch=True,
            batch_size=inputs.shape[0],
        )
        return loss

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


def _make_callback(load_state_dict_strict: bool = False) -> FLCallback:
    with patch("nvflare.app_opt.lightning.api.init"):
        with patch("nvflare.app_opt.lightning.api.get_config", return_value={}):
            return FLCallback(rank=0, load_state_dict_strict=load_state_dict_strict)


def _clone_state_dict(model: nn.Module) -> dict:
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def _zero_controls(model: nn.Module) -> dict:
    return {key: torch.zeros_like(value) for key, value in model.state_dict().items()}


def _scaffold_model(model: nn.Module, controls=None) -> FLModel:
    if controls is None:
        controls = _zero_controls(model)
    return FLModel(meta={AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL: controls})


def _fedprox_model(mu=0.1) -> FLModel:
    return FLModel(meta={AlgorithmConstants.FEDPROX_MU: mu})


def _trainer(*optimizers, precision="32-true"):
    return SimpleNamespace(optimizers=list(optimizers), precision=precision)


@pytest.fixture
def ddp_trainer():
    # All distributed boundaries are mocked. The integration test exercises two real ranks.
    strategy = MagicMock(root_device=torch.device("cpu"))
    strategy.broadcast.side_effect = lambda obj, src: obj
    strategy.reduce_boolean_decision.side_effect = lambda decision: decision
    trainer = SimpleNamespace(
        strategy=strategy, global_rank=0, lightning_module=SimpleNet(), callbacks=[], global_step=0
    )
    with (
        patch("nvflare.app_opt.lightning.api.is_replicated_ddp", return_value=True),
        patch("nvflare.client.api.get_context") as context,
        patch("torch.distributed.broadcast") as broadcast,
    ):
        context.return_value.api.should_clear_cuda_cache_on_send.return_value = False
        yield trainer, broadcast


def test_ddp_partial_load_broadcasts_only_matching_storage_and_reloads_after_validation(ddp_trainer):
    trainer, broadcast = ddp_trainer
    module = trainer.lightning_module
    bias = module.fc.bias.detach().clone()
    callback = _make_callback()
    callback._diff_transfer = True
    params = {"fc.weight": torch.ones_like(module.fc.weight), "other": torch.zeros(1)}
    model = FLModel(params=params, optimizer_params={"state": torch.ones(1)}, current_round=3, meta={"key": 42})
    callback._receive_task = MagicMock(return_value=(model, (True, False, False)))
    trainer.state = SimpleNamespace(fn=TrainerFn.VALIDATING)
    callback.on_validation_start(trainer, module)

    header = trainer.strategy.broadcast.call_args.args[0][0]
    assert header.params is header.optimizer_params is None
    assert header.meta == model.meta and header.current_round == callback.current_round == 3
    assert model.params is params and model.optimizer_params is not None
    assert torch.equal(module.fc.weight, params["fc.weight"])
    assert torch.equal(module.fc.bias, bias)
    assert broadcast.call_count == 1
    assert broadcast.call_args.args[0].data_ptr() == module.fc.weight.data_ptr()

    # A checkpoint restored between validate() and fit() must not replace the pending weights.
    module = trainer.lightning_module = SimpleNet().double()
    module.fc.weight.detach().zero_()
    trainer.fit_loop = MagicMock()
    callback.on_train_start(trainer, module)
    callback._receive_task.assert_called_once()
    assert torch.all(module.fc.weight == 1)
    assert broadcast.call_count == 2


@pytest.mark.parametrize("failure", ["shape", "unexpected", "peer"])
def test_ddp_load_failure_stops_before_first_tensor(ddp_trainer, failure):
    trainer, broadcast = ddp_trainer
    module = trainer.lightning_module
    callback = _make_callback(load_state_dict_strict=True)
    params = _clone_state_dict(module)
    if failure == "shape":
        params["fc.weight"] = torch.zeros(1)
        message = "fc.weight: expected"
    elif failure == "unexpected":
        params["extra"] = torch.zeros(1)
        message = "unexpected"
    else:
        trainer.strategy.reduce_boolean_decision.side_effect = [True, False]
        message = "Another DDP rank"
    callback._receive_task = lambda: (FLModel(params=params), (True, False, False))
    with pytest.raises(RuntimeError, match=message):
        callback._receive_and_update_model(trainer, module)
    trainer.strategy.reduce_boolean_decision.assert_called_with(failure == "peer")
    broadcast.assert_not_called()


def test_ddp_broadcasts_batch_norm_running_stats_and_scalar_counter(ddp_trainer):
    trainer, broadcast = ddp_trainer
    module = trainer.lightning_module = BatchNormNet()
    # A one-element slice is contiguous even when the last stride is greater than one.
    module.register_buffer("sample", torch.zeros(4)[::4])
    params = _clone_state_dict(module)
    params["bn.num_batches_tracked"].fill_(7)
    callback = _make_callback(load_state_dict_strict=True)
    callback._receive_task = lambda: (FLModel(params=params), (True, False, False))
    callback._receive_and_update_model(trainer, module)
    assert module.bn.num_batches_tracked.item() == 7
    assert [call.args[0].data_ptr() for call in broadcast.call_args_list] == [
        tensor.data_ptr() for tensor in module.state_dict().values()
    ]


@pytest.mark.parametrize(
    "reason", ["on_fl_receive", "on_fl_model_loaded", "peer_hook", "load_hook", "custom_loader", "extra_state"]
)
def test_ddp_falls_back_to_full_payload_when_local_load_is_required(ddp_trainer, reason):
    trainer, broadcast = ddp_trainer
    module = trainer.lightning_module
    callback = _make_callback()
    if reason == "peer_hook":
        trainer.strategy.reduce_boolean_decision.side_effect = [False]
    elif reason == "load_hook":
        module.fc.register_load_state_dict_post_hook(lambda *args: None)
    elif reason == "custom_loader":

        class CustomLinear(nn.Linear):
            def _load_from_state_dict(self, *args, **kwargs):
                super()._load_from_state_dict(*args, **kwargs)
                self.loaded = True

        module.fc = CustomLinear(4, 2)
    elif reason == "extra_state":

        class WithExtraState(SimpleNet):
            def get_extra_state(self):
                return {"value": 2}

            def set_extra_state(self, state):
                self.value = state["value"]

        module = trainer.lightning_module = WithExtraState()
    else:
        trainer.callbacks.append(SimpleNamespace(**{reason: lambda *args: None}))

    model = FLModel(params=module.state_dict())
    callback._receive_task = lambda: (model, (True, False, False))
    callback._receive_and_update_model(trainer, module)
    payload = trainer.strategy.broadcast.call_args.args[0]
    assert (payload if reason == "peer_hook" else payload[0]) is model
    broadcast.assert_not_called()
    if reason == "extra_state":
        assert module.value == 2
    if reason == "custom_loader":
        assert module.fc.loaded


@pytest.mark.parametrize("reason", ["load_hook", "receive_hook", "noncontiguous", "peer_only"])
def test_ddp_peer_rechecks_prefetched_task_before_loading(ddp_trainer, reason):
    trainer, broadcast = ddp_trainer
    root = trainer.lightning_module
    peer = SimpleNet()
    params = _clone_state_dict(root)
    if reason == "noncontiguous":
        root.register_buffer("matrix", torch.zeros(2, 2))
        peer.register_buffer("matrix", torch.zeros(2, 2).t())
        params["matrix"] = torch.ones(2, 2)
    if reason == "peer_only":
        peer.register_buffer("matrix", torch.zeros(2, 2))
        params["matrix"] = torch.ones(2, 2)

    model = FLModel(params=params)
    callback = _make_callback()
    callback._receive_task = MagicMock(return_value=(model, (True, False, False)))
    callback._receive_model(trainer)
    header = trainer.strategy.broadcast.call_args.args[0][0]
    assert header.params is None
    trainer.global_rank = 1
    trainer.lightning_module = peer
    trainer.strategy.broadcast.side_effect = lambda obj, src: model
    called = []
    if reason == "load_hook":
        peer.register_load_state_dict_post_hook(lambda *_: called.append(True))
    if reason == "receive_hook":
        trainer.callbacks.append(SimpleNamespace(on_fl_receive=lambda t, m, task: called.append(bool(task.params))))
    callback._load_received_model(trainer, peer, header)

    trainer.strategy.reduce_boolean_decision.assert_called_once_with(False)
    callback._receive_task.assert_called_once()
    broadcast.assert_not_called()
    if reason.endswith("hook"):
        assert called == [True]
    else:
        assert torch.equal(peer.matrix, params["matrix"])


def test_ddp_logs_full_model_fallback_only_once_per_callback(ddp_trainer, caplog):
    trainer, broadcast = ddp_trainer
    module = trainer.lightning_module
    callback = _make_callback()
    module.fc.register_load_state_dict_post_hook(lambda *args: None)
    with caplog.at_level(logging.WARNING):
        model = FLModel(params=module.state_dict())
        callback._receive_task = lambda: (model, (True, False, False))
        for _ in range(2):
            callback._receive_and_update_model(trainer, module)
    assert caplog.text.count("broadcasting the full model") == 1
    broadcast.assert_not_called()


def test_receive_and_update_model_raises_when_no_keys_match_and_suggests_prefix():
    callback = _make_callback()
    module = SimpleNet()
    params = {
        "model.fc.weight": torch.ones_like(module.state_dict()["fc.weight"]),
        "model.fc.bias": torch.zeros_like(module.state_dict()["fc.bias"]),
    }
    callback._receive_model = lambda trainer: FLModel(params=params)

    with pytest.raises(RuntimeError, match="stripping common prefix 'model\\.'"):
        callback._receive_and_update_model(SimpleNamespace(), module)


def test_receive_and_update_model_raises_on_shape_mismatch():
    callback = _make_callback()
    module = SimpleNet()
    params = _clone_state_dict(module)
    params["fc.weight"] = torch.ones(3, 4)
    callback._receive_model = lambda trainer: FLModel(params=params)

    with pytest.raises(RuntimeError, match=r"fc.weight: expected \(2, 4\), got \(3, 4\)"):
        callback._receive_and_update_model(SimpleNamespace(), module)


def test_receive_and_update_model_warns_on_unexpected_keys_when_some_match(caplog):
    callback = _make_callback()
    module = SimpleNet()
    params = _clone_state_dict(module)
    params["fc.weight"] = torch.full_like(params["fc.weight"], 3.0)
    params["fc.bias"] = torch.full_like(params["fc.bias"], -2.0)
    params["model.fc.weight"] = torch.ones_like(module.state_dict()["fc.weight"])
    callback._receive_model = lambda trainer: FLModel(params=params)

    with caplog.at_level(logging.WARNING):
        callback._receive_and_update_model(SimpleNamespace(), module)

    assert "Ignoring 1 unexpected model parameter" in caplog.text
    assert torch.equal(module.state_dict()["fc.weight"], params["fc.weight"])
    assert torch.equal(module.state_dict()["fc.bias"], params["fc.bias"])


def test_receive_and_update_model_rejects_unexpected_keys_in_strict_mode(caplog):
    callback = _make_callback(load_state_dict_strict=True)
    module = SimpleNet()
    params = _clone_state_dict(module)
    params["model.fc.weight"] = torch.ones_like(module.state_dict()["fc.weight"])
    callback._receive_model = lambda trainer: FLModel(params=params)

    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match="Rejecting 1 unexpected model parameter"):
            callback._receive_and_update_model(SimpleNamespace(), module)

    assert "Ignoring 1 unexpected model parameter" not in caplog.text


def test_receive_and_update_model_logs_missing_keys_for_partial_loads(caplog):
    callback = _make_callback(load_state_dict_strict=False)
    module = SimpleNet()
    params = {"fc.weight": torch.full_like(module.state_dict()["fc.weight"], 4.0)}
    callback._receive_model = lambda trainer: FLModel(params=params)

    with caplog.at_level(logging.WARNING):
        callback._receive_and_update_model(SimpleNamespace(), module)

    assert "There were missing keys when loading the global state_dict: ['fc.bias']" in caplog.text
    assert torch.equal(module.state_dict()["fc.weight"], params["fc.weight"])


def test_receive_model_broadcasts_scaffold_metadata_to_non_root_rank():
    callback = _make_callback()
    callback.rank = 1
    module = SimpleNet()
    input_model = FLModel(
        params=_clone_state_dict(module),
        meta={AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL: _zero_controls(module)},
    )
    strategy = MagicMock()
    strategy.broadcast.side_effect = [input_model, True, False, False]

    with patch("nvflare.app_opt.lightning.api.receive") as receive:
        result = callback._receive_model(SimpleNamespace(strategy=strategy))

    receive.assert_not_called()
    assert result is input_model
    assert AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL in result.meta
    assert callback._is_training is True


@pytest.mark.parametrize(("runtime_rank", "expected_send_count"), [(0, 1), (1, 0)])
def test_train_end_sends_only_from_runtime_global_rank_zero(runtime_rank, expected_send_count):
    callback = _make_callback()
    callback._is_training = True
    callback._send_model = MagicMock()
    callback.reset_state = MagicMock()
    callback._round_start_global_step = 0
    trainer = SimpleNamespace(global_rank=runtime_rank, global_step=1)

    callback.on_train_end(trainer, SimpleNet())

    assert callback._send_model.call_count == expected_send_count
    callback.reset_state.assert_called_once_with(trainer)


@pytest.mark.parametrize(("runtime_rank", "expected_send_count"), [(0, 1), (1, 0)])
def test_validation_end_sends_only_from_runtime_global_rank_zero(runtime_rank, expected_send_count):
    callback = _make_callback()
    callback._is_evaluation = True
    callback._send_model = MagicMock()
    callback.reset_state = MagicMock()
    trainer = SimpleNamespace(
        global_rank=runtime_rank,
        callback_metrics={"val_loss": torch.tensor(0.5)},
        state=SimpleNamespace(fn=TrainerFn.VALIDATING),
    )

    with patch("nvflare.app_opt.lightning.api.clear") as clear:
        callback.on_validation_end(trainer, SimpleNet())

    assert callback._send_model.call_count == expected_send_count
    for call in callback._send_model.call_args_list:
        assert call.args[0].metrics == {"val_loss": 0.5}
    # The evaluate task clears the per-task state but never touches the training budget.
    callback.reset_state.assert_not_called()
    assert callback.metrics is None
    clear.assert_called_once_with()


@pytest.fixture
def lightning_client(monkeypatch):
    api = InProcessClientAPI({})
    bus = DataBus()
    previous = bus.get_data(CLIENT_API_KEY)
    monkeypatch.setattr(client_api, "default_context", None)
    monkeypatch.setattr(client_api, "context_dict", {})
    bus.put_data(CLIENT_API_KEY, api)
    try:
        yield api
    finally:
        api.close()
        bus.put_data(CLIENT_API_KEY, previous)


def test_patch_is_idempotent_without_explicit_client_init(lightning_client):
    trainer = SimpleNamespace(callbacks=[], global_rank=0)
    assert client_api.default_context is None
    lightning_patch(trainer)
    lightning_patch(trainer)

    assert client_api.get_context().api is lightning_client
    assert len([cb for cb in trainer.callbacks if isinstance(cb, FLCallback)]) == 1
    assert len([cb for cb in trainer.callbacks if isinstance(cb, RestoreState)]) == 1


def test_algorithm_handler_manager_does_not_load_handlers_for_fedavg():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    manager = _AlgorithmHandlerManager()

    with (
        patch("nvflare.app_opt.lightning.algorithm._create_scaffold_handler") as create_scaffold,
        patch("nvflare.app_opt.lightning.algorithm._create_fedprox_handler") as create_fedprox,
    ):
        manager.start_round(_trainer(optimizer), module, FLModel(meta={}))
        manager.before_optimizer_step(optimizer)
        manager.after_train_batch(module)
        result = manager.finish_round(module)

    create_scaffold.assert_not_called()
    create_fedprox.assert_not_called()
    assert manager._handlers == {}
    assert result == _AlgorithmResult()


def test_algorithm_handler_manager_loads_scaffold_lazily_and_preserves_later_round_validation():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    manager = _AlgorithmHandlerManager()

    manager.start_round(_trainer(optimizer), module, _scaffold_model(module))
    handler = manager._handlers[AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL]
    manager.before_optimizer_step(optimizer)
    manager.after_train_batch(module)
    result = manager.finish_round(module)

    assert isinstance(handler, _ScaffoldHandler)
    assert result.num_steps == 1
    assert AlgorithmConstants.SCAFFOLD_CTRL_DIFF in result.metadata
    with pytest.raises(RuntimeError, match="active in an earlier training round"):
        manager.start_round(_trainer(optimizer), module, FLModel(meta={}))


def test_algorithm_handler_manager_composes_scaffold_and_fedprox():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    manager = _AlgorithmHandlerManager()
    input_model = FLModel(
        meta={
            AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL: _zero_controls(module),
            AlgorithmConstants.FEDPROX_MU: 0.2,
        }
    )

    manager.start_round(_trainer(optimizer), module, input_model)
    manager.before_optimizer_step(optimizer)
    optimizer.step()
    manager.after_train_batch(module)
    result = manager.finish_round(module)

    assert list(manager._handlers) == [
        AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL,
        AlgorithmConstants.FEDPROX_MU,
    ]
    assert result.num_steps == 1
    assert AlgorithmConstants.SCAFFOLD_CTRL_DIFF in result.metadata


def test_algorithm_handler_manager_composes_scaffold_with_explicitly_disabled_fedprox():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    manager = _AlgorithmHandlerManager()
    input_model = FLModel(
        meta={
            AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL: _zero_controls(module),
            AlgorithmConstants.FEDPROX_MU: 0.0,
        }
    )

    manager.start_round(_trainer(optimizer), module, input_model)
    manager.before_optimizer_step(optimizer)
    optimizer.step()
    manager.after_train_batch(module)
    result = manager.finish_round(module)

    fedprox_handler = manager._handlers[AlgorithmConstants.FEDPROX_MU]
    assert fedprox_handler.active is False
    assert fedprox_handler._global_parameters is None
    assert result.num_steps == 1
    assert AlgorithmConstants.SCAFFOLD_CTRL_DIFF in result.metadata


class _FakeAlgorithmHandler:
    def __init__(self, num_steps, metadata=None, error=None):
        self.active = True
        self.num_steps = num_steps
        self.metadata = metadata or {}
        self.error = error
        self.finished = False

    def finish_round(self, pl_module):
        self.finished = True
        if self.error:
            raise self.error
        return self.metadata


class _FakeStartHandler:
    def __init__(self, error=None):
        self.active = False
        self.error = error
        self.started = False
        self.aborted = False

    def start_round(self, trainer, pl_module, input_model):
        self.started = True
        self.active = True
        if self.error:
            raise self.error

    def abort_round(self):
        self.aborted = True
        self.active = False


class _RecordingAlgorithmHandler:
    def __init__(self, name, calls):
        self.name = name
        self.calls = calls
        self.active = False
        self.num_steps = 1

    def start_round(self, trainer, pl_module, input_model):
        self.active = True
        self.calls.append(f"{self.name}.start")

    def before_optimizer_step(self, optimizer):
        self.calls.append(f"{self.name}.before")

    def after_train_batch(self, pl_module):
        self.calls.append(f"{self.name}.after")

    def finish_round(self, pl_module):
        self.active = False
        self.calls.append(f"{self.name}.finish")
        return {}

    def abort_round(self):
        self.active = False


def test_algorithm_handler_manager_uses_factory_order_when_handlers_activate_across_rounds():
    calls = []
    scaffold = _RecordingAlgorithmHandler("scaffold", calls)
    fedprox = _RecordingAlgorithmHandler("fedprox", calls)
    manager = _AlgorithmHandlerManager()

    with (
        patch("nvflare.app_opt.lightning.algorithm._create_scaffold_handler", return_value=scaffold),
        patch("nvflare.app_opt.lightning.algorithm._create_fedprox_handler", return_value=fedprox),
    ):
        manager.start_round(SimpleNamespace(), SimpleNet(), FLModel(meta={AlgorithmConstants.FEDPROX_MU: 0.1}))
        manager.before_optimizer_step(None)
        manager.after_train_batch(SimpleNet())
        manager.finish_round(SimpleNet())

        manager.start_round(
            SimpleNamespace(),
            SimpleNet(),
            FLModel(
                meta={
                    AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL: {},
                    AlgorithmConstants.FEDPROX_MU: 0.1,
                }
            ),
        )
        calls.clear()
        manager.before_optimizer_step(None)
        manager.after_train_batch(SimpleNet())
        manager.finish_round(SimpleNet())

    assert list(manager._handlers) == [
        AlgorithmConstants.FEDPROX_MU,
        AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL,
    ]
    assert calls == [
        "scaffold.before",
        "fedprox.before",
        "scaffold.after",
        "fedprox.after",
        "scaffold.finish",
        "fedprox.finish",
    ]


def test_algorithm_handler_manager_rolls_back_started_handlers_when_round_setup_fails():
    first = _FakeStartHandler()
    second = _FakeStartHandler(error=RuntimeError("second handler failed"))
    manager = _AlgorithmHandlerManager()
    manager._handlers = {"one": first, "two": second}

    with pytest.raises(RuntimeError, match="second handler failed"):
        manager.start_round(SimpleNamespace(), SimpleNet(), FLModel())

    assert first.started is True
    assert second.started is True
    assert first.aborted is True
    assert second.aborted is True
    assert first.active is False
    assert second.active is False


def test_algorithm_handler_manager_rejects_inconsistent_step_counts():
    manager = _AlgorithmHandlerManager()
    manager._handlers = {
        "one": _FakeAlgorithmHandler(1, {}),
        "two": _FakeAlgorithmHandler(2, {}),
    }

    with pytest.raises(RuntimeError, match="inconsistent completed optimizer step counts"):
        manager.finish_round(SimpleNet())


def test_algorithm_handler_manager_rejects_metadata_collisions():
    manager = _AlgorithmHandlerManager()
    manager._handlers = {
        "one": _FakeAlgorithmHandler(1, {"reserved": 1}),
        "two": _FakeAlgorithmHandler(1, {"reserved": 2}),
    }

    with pytest.raises(RuntimeError, match="conflicting metadata keys"):
        manager.finish_round(SimpleNet())


def test_algorithm_handler_manager_logs_secondary_errors_and_finishes_every_handler(caplog):
    first = _FakeAlgorithmHandler(1, error=RuntimeError("first handler failed"))
    second = _FakeAlgorithmHandler(1, error=ValueError("second handler failed"))
    manager = _AlgorithmHandlerManager()
    manager._handlers = {"one": first, "two": second}

    with caplog.at_level(logging.ERROR, logger="nvflare.app_opt.lightning.algorithm"):
        with pytest.raises(RuntimeError, match="first handler failed"):
            manager.finish_round(SimpleNet())

    assert first.finished is True
    assert second.finished is True
    assert "second handler failed" in caplog.text


def test_fedprox_handler_matches_explicit_loss_with_momentum():
    torch.manual_seed(7)
    automatic_model = SimpleNet()
    explicit_model = SimpleNet()
    explicit_model.load_state_dict(automatic_model.state_dict())
    global_model = SimpleNet()
    global_model.load_state_dict(automatic_model.state_dict())
    automatic_optimizer = torch.optim.SGD(automatic_model.parameters(), lr=0.05, momentum=0.9)
    explicit_optimizer = torch.optim.SGD(explicit_model.parameters(), lr=0.05, momentum=0.9)
    handler = _FedProxHandler()
    handler.start_round(_trainer(automatic_optimizer), automatic_model, _fedprox_model(mu=0.3))
    criterion = PTFedProxLoss(mu=0.3)

    inputs = torch.randn(3, 4)
    targets = torch.randn(3, 2)
    for _ in range(2):
        automatic_optimizer.zero_grad()
        F.mse_loss(automatic_model.fc(inputs), targets).backward()
        handler.before_optimizer_step(automatic_optimizer)
        automatic_optimizer.step()
        handler.after_train_batch(automatic_model)

        explicit_optimizer.zero_grad()
        explicit_loss = F.mse_loss(explicit_model.fc(inputs), targets) + criterion(explicit_model, global_model)
        explicit_loss.backward()
        explicit_optimizer.step()

    assert handler.num_steps == 2
    for automatic_parameter, explicit_parameter in zip(automatic_model.parameters(), explicit_model.parameters()):
        assert torch.allclose(automatic_parameter, explicit_parameter, atol=1e-7, rtol=1e-6)
    assert handler.finish_round(automatic_model) == {}
    assert handler._global_parameters is None


@pytest.mark.parametrize("invalid_mu", [-0.1, float("inf"), float("nan"), True, "0.1"])
def test_fedprox_handler_rejects_invalid_metadata(invalid_mu):
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)

    with pytest.raises(RuntimeError, match="finite non-negative number"):
        _FedProxHandler().start_round(_trainer(optimizer), module, _fedprox_model(invalid_mu))


def test_fedprox_handler_allows_positive_mu_change_but_rejects_later_missing_metadata():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    handler = _FedProxHandler()

    for mu in (0.1, 0.4):
        handler.start_round(_trainer(optimizer), module, _fedprox_model(mu))
        handler.before_optimizer_step(optimizer)
        optimizer.step()
        handler.after_train_batch(module)
        handler.finish_round(module)

    with pytest.raises(RuntimeError, match="metadata was received in an earlier training round"):
        handler.start_round(_trainer(optimizer), module, FLModel(meta={}))


def test_fedprox_handler_explicit_zero_disables_without_optimizer_validation_or_step():
    module = SimpleNet()
    module.automatic_optimization = False
    handler = _FedProxHandler()

    handler.start_round(_trainer(), module, _fedprox_model(0.0))
    module.fc.weight.grad = torch.ones_like(module.fc.weight)
    original_gradient = module.fc.weight.grad.clone()
    handler.before_optimizer_step(None)
    handler.after_train_batch(module)

    assert handler.active is False
    assert handler.num_steps == 0
    assert handler._global_parameters is None
    assert torch.equal(module.fc.weight.grad, original_gradient)
    assert handler.finish_round(module) == {}


def test_fedprox_handler_supports_zero_positive_zero_positive_schedule():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    handler = _FedProxHandler()

    handler.start_round(_trainer(), module, _fedprox_model(0.0))
    assert handler.active is False
    assert handler._global_parameters is None
    assert handler.finish_round(module) == {}

    handler.start_round(_trainer(optimizer), module, _fedprox_model(0.1))
    first_snapshot = {name: value.clone() for name, value in handler._global_parameters.items()}
    handler.before_optimizer_step(optimizer)
    optimizer.step()
    handler.after_train_batch(module)
    handler.finish_round(module)

    handler.start_round(_trainer(), module, _fedprox_model(0.0))
    assert handler.active is False
    assert handler._global_parameters is None
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.add_(1.0)
    assert handler.finish_round(module) == {}

    handler.start_round(_trainer(optimizer), module, _fedprox_model(0.4))
    assert handler.active is True
    assert handler._mu == 0.4
    assert any(
        not torch.equal(handler._global_parameters[name], first_snapshot[name]) for name in handler._global_parameters
    )
    handler.before_optimizer_step(optimizer)
    optimizer.step()
    handler.after_train_batch(module)
    handler.finish_round(module)


def test_fedprox_handler_rejects_missing_metadata_after_explicit_zero():
    handler = _FedProxHandler()
    handler.start_round(_trainer(), SimpleNet(), _fedprox_model(0.0))

    with pytest.raises(RuntimeError, match="explicit 0.0"):
        handler.start_round(_trainer(), SimpleNet(), FLModel(meta={}))


def test_fedprox_handler_snapshots_only_optimizer_owned_trainable_parameters():
    module = BatchNormNet()
    module.fc.bias.requires_grad_(False)
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    handler = _FedProxHandler()
    handler.start_round(_trainer(optimizer), module, _fedprox_model())

    snapshot_keys = set(handler._global_parameters)
    expected_keys = {name for name, parameter in module.named_parameters() if parameter.requires_grad}
    assert snapshot_keys == expected_keys
    assert snapshot_keys.isdisjoint(dict(module.named_buffers()))
    assert "fc.bias" not in snapshot_keys

    with torch.no_grad():
        for parameter in module.parameters():
            parameter.add_(1.0)
    handler.before_optimizer_step(optimizer)
    assert module.fc.bias.grad is None
    for name, parameter in module.named_parameters():
        if parameter.requires_grad:
            assert torch.allclose(parameter.grad, torch.full_like(parameter, 0.1))
    optimizer.step()
    handler.after_train_batch(module)
    handler.finish_round(module)


def test_fedprox_handler_rejects_manual_optimization():
    module = SimpleNet()
    module.automatic_optimization = False
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)

    with pytest.raises(RuntimeError, match="requires automatic optimization"):
        _FedProxHandler().start_round(_trainer(optimizer), module, _fedprox_model())


@pytest.mark.parametrize("precision", ["16-mixed", "64-true"])
def test_fedprox_handler_rejects_unsupported_precision(precision):
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)

    with pytest.raises(RuntimeError, match="requires trainer.precision"):
        _FedProxHandler().start_round(_trainer(optimizer, precision=precision), module, _fedprox_model())


def test_fedprox_handler_rejects_scaler_backed_precision():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    trainer = _trainer(optimizer)
    trainer.precision_plugin = SimpleNamespace(scaler=object())

    with pytest.raises(RuntimeError, match="scaler-backed precision"):
        _FedProxHandler().start_round(trainer, module, _fedprox_model())


def test_fedprox_handler_rejects_multiple_optimizers():
    module = SimpleNet()
    optimizers = [torch.optim.SGD(module.parameters(), lr=0.1) for _ in range(2)]

    with pytest.raises(RuntimeError, match="exactly one optimizer"):
        _FedProxHandler().start_round(_trainer(*optimizers), module, _fedprox_model())


@pytest.mark.parametrize("optimizer_class", [torch.optim.LBFGS, torch.optim.SparseAdam])
def test_fedprox_handler_rejects_unsupported_optimizer(optimizer_class):
    module = SimpleNet()
    optimizer = optimizer_class(module.parameters())

    with pytest.raises(RuntimeError, match="does not support"):
        _FedProxHandler().start_round(_trainer(optimizer), module, _fedprox_model())


def test_fedprox_handler_rejects_optimizer_parameters_outside_module():
    module = SimpleNet()
    optimizer = torch.optim.SGD([nn.Parameter(torch.ones(1))], lr=0.1)

    with pytest.raises(RuntimeError, match="not owned by the LightningModule"):
        _FedProxHandler().start_round(_trainer(optimizer), module, _fedprox_model())


def test_fedprox_handler_rejects_sparse_gradients_before_mutation():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    handler = _FedProxHandler()
    handler.start_round(_trainer(optimizer), module, _fedprox_model())
    module.fc.weight.grad = torch.sparse_coo_tensor(
        torch.tensor([[0], [0]]), torch.tensor([1.0]), size=module.fc.weight.shape
    )

    with pytest.raises(RuntimeError, match="requires dense gradients"):
        handler.before_optimizer_step(optimizer)


def test_fedprox_handler_rejects_mid_round_trainability_change():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    handler = _FedProxHandler()
    handler.start_round(_trainer(optimizer), module, _fedprox_model())
    module.fc.bias.requires_grad_(False)

    with pytest.raises(RuntimeError, match="trainability change"):
        handler.before_optimizer_step(optimizer)


def test_fedprox_handler_rejects_round_without_completed_step_and_cleans_snapshot():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    handler = _FedProxHandler()
    handler.start_round(_trainer(optimizer), module, _fedprox_model())

    with pytest.raises(RuntimeError, match="at least one completed optimizer step"):
        handler.finish_round(module)
    assert handler._global_parameters is None


def test_fedprox_handler_explains_interrupted_optimizer_hook_sequence():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    handler = _FedProxHandler()
    handler.start_round(_trainer(optimizer), module, _fedprox_model())
    handler.before_optimizer_step(optimizer)

    with pytest.raises(RuntimeError, match="did not call on_train_batch_end"):
        handler.finish_round(module)


def test_scaffold_handler_is_noop_without_scaffold_metadata():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    handler = _ScaffoldHandler()

    handler.start_round(_trainer(optimizer), module, FLModel(meta={}))

    assert handler.active is False
    assert handler.finish_round(module) == {}


def test_scaffold_handler_applies_post_step_update_and_returns_control_diff():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    controls = {key: torch.ones_like(value) for key, value in module.state_dict().items()}
    handler = _ScaffoldHandler()
    initial_state = _clone_state_dict(module)

    handler.start_round(_trainer(optimizer), module, _scaffold_model(module, controls))
    handler.before_optimizer_step(optimizer)
    handler.after_train_batch(module)
    result = handler.finish_round(module)

    for key, value in module.state_dict().items():
        assert torch.allclose(value, initial_state[key] - 0.1)
    assert AlgorithmConstants.SCAFFOLD_CTRL_DIFF in result
    assert set(result[AlgorithmConstants.SCAFFOLD_CTRL_DIFF]) == set(module.state_dict())


def test_scaffold_handler_corrects_parameters_without_modifying_batch_norm_buffers():
    module = BatchNormNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    controls = {key: torch.ones_like(value) for key, value in module.state_dict().items()}
    handler = _ScaffoldHandler()
    initial_state = _clone_state_dict(module)

    handler.start_round(_trainer(optimizer), module, _scaffold_model(module, controls))
    handler.before_optimizer_step(optimizer)
    handler.after_train_batch(module)
    result = handler.finish_round(module)

    parameter_keys = {key for key, parameter in module.named_parameters() if parameter.requires_grad}
    buffer_keys = set(module.state_dict()) - parameter_keys
    for key in parameter_keys:
        assert torch.allclose(module.state_dict()[key], initial_state[key] - 0.1)
    for key in buffer_keys:
        assert torch.equal(module.state_dict()[key], initial_state[key])
    assert set(result[AlgorithmConstants.SCAFFOLD_CTRL_DIFF]) == parameter_keys


def test_scaffold_handler_uses_average_step_lr_for_terms_update():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    handler = _ScaffoldHandler()
    handler.start_round(_trainer(optimizer), module, _scaffold_model(module))

    handler.before_optimizer_step(optimizer)
    handler.after_train_batch(module)
    optimizer.param_groups[0]["lr"] = 0.2
    handler.before_optimizer_step(optimizer)
    handler.after_train_batch(module)

    with patch.object(handler._helper, "terms_update", wraps=handler._helper.terms_update) as terms_update:
        handler.finish_round(module)

    assert terms_update.call_args.kwargs["curr_lr"] == pytest.approx(0.15)


def test_scaffold_handler_allows_zero_lr_warmup_when_round_has_positive_total_exposure():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.0)
    handler = _ScaffoldHandler()
    handler.start_round(_trainer(optimizer), module, _scaffold_model(module))

    handler.before_optimizer_step(optimizer)
    handler.after_train_batch(module)
    optimizer.param_groups[0]["lr"] = 0.2
    handler.before_optimizer_step(optimizer)
    handler.after_train_batch(module)

    with patch.object(handler._helper, "terms_update", wraps=handler._helper.terms_update) as terms_update:
        handler.finish_round(module)

    assert handler._helper.cnt == 2
    assert terms_update.call_args.kwargs["curr_lr"] == pytest.approx(0.1)


def test_scaffold_handler_rejects_round_with_zero_total_lr_exposure():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.0)
    handler = _ScaffoldHandler()
    handler.start_round(_trainer(optimizer), module, _scaffold_model(module))
    handler.before_optimizer_step(optimizer)
    handler.after_train_batch(module)

    with pytest.raises(RuntimeError, match="positive total learning-rate exposure"):
        handler.finish_round(module)


def test_scaffold_handler_skips_gradient_accumulation_batches_without_optimizer_step():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    handler = _ScaffoldHandler()
    handler.start_round(_trainer(optimizer), module, _scaffold_model(module))

    handler.after_train_batch(module)
    assert handler.num_steps == 0

    handler.before_optimizer_step(optimizer)
    handler.after_train_batch(module)
    assert handler.num_steps == 1


def test_scaffold_handler_preserves_local_controls_between_rounds_and_rejects_missing_controls():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    handler = _ScaffoldHandler()

    handler.start_round(_trainer(optimizer), module, _scaffold_model(module))
    helper = handler._helper
    handler.before_optimizer_step(optimizer)
    handler.after_train_batch(module)
    handler.finish_round(module)

    handler.start_round(_trainer(optimizer), module, _scaffold_model(module))
    assert handler._helper is helper

    handler.before_optimizer_step(optimizer)
    handler.after_train_batch(module)
    handler.finish_round(module)
    with pytest.raises(RuntimeError, match="active in an earlier training round"):
        handler.start_round(_trainer(optimizer), module, FLModel(meta={}))


def test_scaffold_handler_uses_cpu_controls_and_snapshot_without_deepcopying_module():
    module = SimpleNet()
    module.non_copyable = threading.Lock()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    handler = _ScaffoldHandler()

    handler.start_round(_trainer(optimizer), module, _scaffold_model(module))
    initial_snapshot = _clone_state_dict(module)
    assert all(value.device.type == "cpu" for value in handler._model_global.state_dict().values())
    assert all(value.device.type == "cpu" for value in handler._helper.c_global.state_dict().values())
    assert all(value.device.type == "cpu" for value in handler._helper.c_local.state_dict().values())
    handler.before_optimizer_step(optimizer)
    handler.after_train_batch(module)
    assert set(handler._helper._control_correction) == set(dict(module.named_parameters()))
    handler.finish_round(module)
    assert handler._helper._control_correction == {}

    handler.start_round(_trainer(optimizer), module, _scaffold_model(module))
    with torch.no_grad():
        module.fc.weight.add_(1)

    for key, value in handler._model_global.state_dict().items():
        assert torch.equal(value, initial_snapshot[key])


def test_scaffold_handler_rollback_releases_prior_global_and_delta_buffers():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    handler = _ScaffoldHandler()

    handler.start_round(_trainer(optimizer), module, _scaffold_model(module))
    handler.before_optimizer_step(optimizer)
    with torch.no_grad():
        module.fc.weight.add_(1)
        module.fc.bias.add_(1)
    handler.after_train_batch(module)
    handler.finish_round(module)

    c_local_after_round1 = {k: v.clone() for k, v in handler._helper.c_local.state_dict().items()}
    assert torch.count_nonzero(c_local_after_round1["fc.bias"]) > 0
    prior_global_ref = weakref.ref(handler._helper.c_global.state_dict()["fc.weight"])

    module.fc.bias.requires_grad_(False)
    next_controls = {k: torch.ones_like(v) for k, v in _zero_controls(module).items()}
    handler.start_round(_trainer(optimizer), module, _scaffold_model(module, next_controls))
    gc.collect()

    assert prior_global_ref() is None
    assert handler._helper.c_delta_para is None
    assert "c_global" not in handler._rollback_state
    assert "c_delta_para" not in handler._rollback_state

    handler.abort_round()
    assert handler._helper.c_delta_para is None
    assert all(torch.equal(handler._helper.c_local.state_dict()[k], v) for k, v in c_local_after_round1.items())

    module.fc.bias.requires_grad_(True)
    handler.start_round(_trainer(optimizer), module, _scaffold_model(module, next_controls))
    assert torch.equal(handler._helper.c_local.state_dict()["fc.bias"], c_local_after_round1["fc.bias"])


def test_state_dict_snapshot_is_independent_and_cpu_backed():
    module = SimpleNet()
    expected = _clone_state_dict(module)
    snapshot = _StateDictSnapshot(module.state_dict())

    with torch.no_grad():
        module.fc.weight.add_(1)

    for key, value in snapshot.state_dict().items():
        assert value.device.type == "cpu"
        assert torch.equal(value, expected[key])


def test_scaffold_handler_rejects_manual_optimization():
    module = SimpleNet()
    module.automatic_optimization = False
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)

    with pytest.raises(RuntimeError, match="requires automatic optimization"):
        _ScaffoldHandler().start_round(_trainer(optimizer), module, _scaffold_model(module))


def test_scaffold_handler_rejects_gradient_scaler_mixed_precision():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    trainer = _trainer(optimizer)
    trainer.scaler = MagicMock()

    with pytest.raises(RuntimeError, match="does not support mixed precision that uses a gradient scaler"):
        _ScaffoldHandler().start_round(trainer, module, _scaffold_model(module))


def test_scaffold_handler_rejects_unsupported_precision_without_scaler_attributes():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)

    with pytest.raises(RuntimeError, match="trainer.precision"):
        _ScaffoldHandler().start_round(_trainer(optimizer, precision="16-mixed"), module, _scaffold_model(module))


def test_scaffold_handler_accepts_bf16_mixed_precision_without_scaler():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    handler = _ScaffoldHandler()

    handler.start_round(_trainer(optimizer, precision="bf16-mixed"), module, _scaffold_model(module))

    assert handler.active is True


def test_scaffold_handler_rejects_multiple_optimizers():
    module = SimpleNet()
    optimizer_1 = torch.optim.SGD([module.fc.weight], lr=0.1)
    optimizer_2 = torch.optim.SGD([module.fc.bias], lr=0.1)

    with pytest.raises(RuntimeError, match="requires exactly one optimizer"):
        _ScaffoldHandler().start_round(_trainer(optimizer_1, optimizer_2), module, _scaffold_model(module))


def test_scaffold_handler_rejects_unequal_parameter_group_learning_rates():
    module = SimpleNet()
    optimizer = torch.optim.SGD([{"params": module.fc.weight, "lr": 0.1}, {"params": module.fc.bias, "lr": 0.2}])
    with pytest.raises(RuntimeError, match="all optimizer parameter groups"):
        _ScaffoldHandler().start_round(_trainer(optimizer), module, _scaffold_model(module))


def test_scaffold_handler_rejects_scheduler_induced_unequal_parameter_group_learning_rates():
    module = SimpleNet()
    optimizer = torch.optim.SGD([{"params": module.fc.weight}, {"params": module.fc.bias}], lr=0.1)
    handler = _ScaffoldHandler()
    handler.start_round(_trainer(optimizer), module, _scaffold_model(module))
    optimizer.param_groups[1]["lr"] = 0.2

    with pytest.raises(RuntimeError, match="all optimizer parameter groups"):
        handler.before_optimizer_step(optimizer)


@pytest.mark.parametrize("invalid_lr", [-0.1, float("inf"), float("nan")])
def test_scaffold_handler_rejects_negative_or_non_finite_learning_rate(invalid_lr):
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    handler = _ScaffoldHandler()
    handler.start_round(_trainer(optimizer), module, _scaffold_model(module))
    optimizer.param_groups[0]["lr"] = invalid_lr

    with pytest.raises(RuntimeError, match="finite non-negative learning rate"):
        handler.before_optimizer_step(optimizer)


def test_scaffold_handler_zero_fills_missing_parameter_controls_and_ignores_global_only_keys():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    controls = _zero_controls(module)
    controls.pop("fc.bias")
    controls["server_only.buffer"] = torch.ones(1)
    handler = _ScaffoldHandler()

    handler.start_round(_trainer(optimizer), module, _scaffold_model(module, controls))

    assert set(handler._c_global_para) == set(dict(module.named_parameters()))
    assert torch.count_nonzero(handler._c_global_para["fc.bias"]) == 0


def test_scaffold_handler_rejects_present_but_incomplete_control_metadata():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    input_model = FLModel(meta={AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL: None})

    with pytest.raises(RuntimeError, match="requires non-empty mapping metadata"):
        _ScaffoldHandler().start_round(_trainer(optimizer), module, input_model)


def test_scaffold_handler_rejects_control_shape_mismatch():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    controls = _zero_controls(module)
    controls["fc.weight"] = torch.zeros(3, 4)

    with pytest.raises(RuntimeError, match="expected shape"):
        _ScaffoldHandler().start_round(_trainer(optimizer), module, _scaffold_model(module, controls))


def test_scaffold_handler_rejects_controls_without_matching_parameters():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    controls = {"server_only.weight": torch.zeros_like(module.fc.weight)}

    with pytest.raises(RuntimeError, match="do not match any named parameters"):
        _ScaffoldHandler().start_round(_trainer(optimizer), module, _scaffold_model(module, controls))


def test_scaffold_handler_rejects_non_tensor_control_value():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    controls = _zero_controls(module)
    controls["fc.weight"] = object()

    with pytest.raises(RuntimeError, match="Failed to convert SCAFFOLD global control 'fc.weight'"):
        _ScaffoldHandler().start_round(_trainer(optimizer), module, _scaffold_model(module, controls))


def test_scaffold_handler_resets_newly_trainable_local_control_between_rounds():
    module = SimpleNet()
    module.fc.bias.requires_grad = False
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    handler = _ScaffoldHandler()
    handler.start_round(_trainer(optimizer), module, _scaffold_model(module))
    handler.before_optimizer_step(optimizer)
    handler.after_train_batch(module)
    handler.finish_round(module)

    handler._helper.c_local._values["fc.bias"].fill_(3)
    module.fc.bias.requires_grad = True
    handler.start_round(_trainer(optimizer), module, _scaffold_model(module))

    assert torch.count_nonzero(handler._c_local_para["fc.bias"]) == 0


def test_scaffold_handler_rejects_trainability_change_during_round():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    handler = _ScaffoldHandler()
    handler.start_round(_trainer(optimizer), module, _scaffold_model(module))
    module.fc.bias.requires_grad = False
    handler.before_optimizer_step(optimizer)

    with pytest.raises(RuntimeError, match="changing requires_grad during a training round"):
        handler.after_train_batch(module)


def test_scaffold_handler_rejects_round_without_optimizer_step():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    handler = _ScaffoldHandler()
    handler.start_round(_trainer(optimizer), module, _scaffold_model(module))

    with pytest.raises(RuntimeError, match="at least one completed optimizer step"):
        handler.finish_round(module)
    assert handler.active is False
    assert handler._model_global is None


def test_scaffold_handler_cleans_round_state_when_terms_update_fails():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    handler = _ScaffoldHandler()
    handler.start_round(_trainer(optimizer), module, _scaffold_model(module))
    handler.before_optimizer_step(optimizer)
    handler.after_train_batch(module)

    with patch.object(handler._helper, "terms_update", side_effect=RuntimeError("terms update failed")):
        with pytest.raises(RuntimeError, match="terms update failed"):
            handler.finish_round(module)

    assert handler.active is False
    assert handler._model_global is None


def test_scaffold_handler_explains_interrupted_optimizer_hook_sequence():
    module = SimpleNet()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    handler = _ScaffoldHandler()
    handler.start_round(_trainer(optimizer), module, _scaffold_model(module))
    handler.before_optimizer_step(optimizer)

    with pytest.raises(RuntimeError, match="did not call on_train_batch_end"):
        handler.finish_round(module)


def test_train_end_uses_scaffold_completed_steps_and_preserves_user_metadata():
    callback = _make_callback()
    callback._is_training = True
    callback._algorithm_handler_manager.finish_round = MagicMock(
        return_value=_AlgorithmResult(metadata={AlgorithmConstants.SCAFFOLD_CTRL_DIFF: {"fc": 1}}, num_steps=3)
    )
    callback._send_model = MagicMock()
    callback.reset_state = MagicMock()
    module = SimpleNet()
    module.__fl_meta__ = {"custom": "value"}
    trainer = SimpleNamespace(estimated_stepping_batches=6, global_rank=0)

    callback.on_train_end(trainer, module)

    output_model = callback._send_model.call_args.args[0]
    assert output_model.meta["custom"] == "value"
    assert output_model.meta[MetaKey.NUM_STEPS_CURRENT_ROUND] == 3
    assert output_model.meta[AlgorithmConstants.SCAFFOLD_CTRL_DIFF] == {"fc": 1}
    assert module.__fl_meta__ == {"custom": "value"}


def test_train_end_preserves_explicit_user_step_count_for_scaffold():
    callback = _make_callback()
    callback._is_training = True
    callback._algorithm_handler_manager.finish_round = MagicMock(
        return_value=_AlgorithmResult(metadata={AlgorithmConstants.SCAFFOLD_CTRL_DIFF: {"fc": 1}}, num_steps=3)
    )
    callback._send_model = MagicMock()
    callback.reset_state = MagicMock()
    module = SimpleNet()
    module.__fl_meta__ = {MetaKey.NUM_STEPS_CURRENT_ROUND: 5}
    trainer = SimpleNamespace(estimated_stepping_batches=6, global_rank=0)

    callback.on_train_end(trainer, module)

    output_model = callback._send_model.call_args.args[0]
    assert output_model.meta[MetaKey.NUM_STEPS_CURRENT_ROUND] == 5


def test_train_end_delivers_initial_metrics_when_train_with_evaluation_is_disabled():
    callback = _make_callback()
    callback._is_training = True
    callback._send_model = MagicMock()
    callback.reset_state = MagicMock()
    module = SimpleNet()
    metrics = {"val_auroc": 0.8}
    module.__fl_meta__ = {MetaKey.INITIAL_METRICS: metrics}
    trainer = SimpleNamespace(global_rank=0, global_step=3)
    callback._round_start_global_step = 0

    callback.on_train_end(trainer, module)

    outgoing_model = callback._send_model.call_args.args[0]
    assert outgoing_model.metrics is None
    assert outgoing_model.meta[MetaKey.INITIAL_METRICS] == metrics

    server_model = FLModelUtils.from_shareable(FLModelUtils.to_shareable(outgoing_model))
    assert server_model.metrics == metrics


@pytest.mark.parametrize("train_with_evaluation", [False, True])
def test_train_end_sends_captured_metrics_regardless_of_train_with_evaluation(train_with_evaluation):
    callback = _make_callback()
    callback.train_with_evaluation = train_with_evaluation
    callback._is_training = True
    callback._receive_and_update_model = MagicMock(return_value=FLModel())
    callback._send_model = MagicMock()
    callback.reset_state = MagicMock()
    callback._round_start_global_step = 0
    trainer = SimpleNamespace(
        global_rank=0,
        global_step=3,
        callback_metrics={"accuracy": torch.tensor(0.75)},
        state=SimpleNamespace(fn=TrainerFn.VALIDATING),
    )

    callback.on_validation_start(trainer, SimpleNet())
    callback.on_validation_end(trainer, SimpleNet())
    callback.on_train_end(trainer, SimpleNet())

    outgoing_model = callback._send_model.call_args.args[0]
    assert outgoing_model.metrics == {"accuracy": 0.75}
    server_model = FLModelUtils.from_shareable(FLModelUtils.to_shareable(outgoing_model))
    assert server_model.metrics == {"accuracy": 0.75}


def test_train_end_requires_captured_metrics_when_train_with_evaluation_is_enabled():
    callback = _make_callback()
    callback.train_with_evaluation = True
    callback._is_training = True
    callback._round_start_global_step = 0

    with pytest.raises(RuntimeError, match="train with evaluation requires validation metrics"):
        callback.on_train_end(SimpleNamespace(global_rank=0, global_step=3), SimpleNet())


def test_train_end_rejects_user_metadata_that_conflicts_with_automatic_algorithm_metadata():
    callback = _make_callback()
    callback._is_training = True
    callback._algorithm_handler_manager.finish_round = MagicMock(
        return_value=_AlgorithmResult(metadata={AlgorithmConstants.SCAFFOLD_CTRL_DIFF: {"fc": 1}}, num_steps=3)
    )
    module = SimpleNet()
    module.__fl_meta__ = {AlgorithmConstants.SCAFFOLD_CTRL_DIFF: {"manual": 1}}

    with pytest.raises(RuntimeError, match="conflicts with user-provided"):
        callback.on_train_end(SimpleNamespace(estimated_stepping_batches=3), module)


def test_train_end_fedavg_reports_completed_steps_for_each_round():
    callback = _make_callback()
    callback._is_training = True
    callback._send_model = MagicMock()
    callback.reset_state = MagicMock()
    trainer = SimpleNamespace(global_rank=0, global_step=5)
    callback._round_start_global_step = 2

    callback.on_train_end(trainer, SimpleNet())
    callback._round_start_global_step = 5
    trainer.global_step = 9
    callback.on_train_end(trainer, SimpleNet())

    assert callback._send_model.call_args_list[0].args[0].meta[MetaKey.NUM_STEPS_CURRENT_ROUND] == 3
    assert callback._send_model.call_args_list[1].args[0].meta[MetaKey.NUM_STEPS_CURRENT_ROUND] == 4


def test_validation_before_fit_reuses_pending_training_model():
    callback = _make_callback()
    input_model = _scaffold_model(SimpleNet())
    callback._receive_and_update_model = MagicMock(return_value=input_model)
    callback._update_model = MagicMock()
    callback._algorithm_handler_manager.start_round = MagicMock()
    callback._is_training = True
    module = SimpleNet()
    trainer = SimpleNamespace(global_step=0, state=SimpleNamespace(fn=TrainerFn.VALIDATING), fit_loop=MagicMock())

    callback.on_validation_start(trainer, module)
    callback._algorithm_handler_manager.start_round.assert_not_called()
    assert callback._pending_train_model is input_model

    callback.on_train_start(trainer, module)
    callback._receive_and_update_model.assert_called_once_with(trainer, module)
    callback._update_model.assert_called_once_with(trainer, module, input_model)
    callback._algorithm_handler_manager.start_round.assert_called_once_with(
        trainer=trainer, pl_module=module, input_model=input_model
    )
    assert callback._pending_train_model is None
    assert callback._training_round_started is True


def test_validation_before_fit_reapplies_pending_model_to_a_different_module():
    callback = _make_callback()
    input_model = _scaffold_model(SimpleNet())
    callback._receive_and_update_model = MagicMock(return_value=input_model)
    callback._update_model = MagicMock()
    callback._algorithm_handler_manager.start_round = MagicMock()
    callback._is_training = True
    validation_module = SimpleNet()
    training_module = SimpleNet()
    trainer = SimpleNamespace(global_step=0, state=SimpleNamespace(fn=TrainerFn.VALIDATING), fit_loop=MagicMock())

    callback.on_validation_start(trainer, validation_module)
    callback.on_train_start(trainer, training_module)

    callback._receive_and_update_model.assert_called_once_with(trainer, validation_module)
    callback._update_model.assert_called_once_with(trainer, training_module, input_model)
    callback._algorithm_handler_manager.start_round.assert_called_once_with(
        trainer=trainer, pl_module=training_module, input_model=input_model
    )


def test_validation_before_fit_reapplies_pending_model_to_same_module_after_mutation():
    callback = _make_callback()
    module = SimpleNet()
    global_params = {key: torch.full_like(value, 2) for key, value in module.state_dict().items()}
    input_model = FLModel(params=global_params)
    callback._receive_and_update_model = MagicMock(return_value=input_model)
    callback._is_training = True
    trainer = SimpleNamespace(global_step=0, state=SimpleNamespace(fn=TrainerFn.VALIDATING), fit_loop=MagicMock())

    callback.on_validation_start(trainer, module)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.zero_()
    callback.on_train_start(trainer, module)

    for key, value in module.state_dict().items():
        assert torch.equal(value, global_params[key])


def test_mid_fit_validation_does_not_collect_global_model_metrics_or_reload_model():
    callback = _make_callback()
    callback._training_round_started = True
    callback._receive_and_update_model = MagicMock()
    trainer = SimpleNamespace(
        callback_metrics={"val_loss": torch.tensor(0.5)}, state=SimpleNamespace(fn=TrainerFn.FITTING)
    )

    callback.on_validation_start(trainer, SimpleNet())
    callback.on_validation_end(trainer, SimpleNet())

    callback._receive_and_update_model.assert_not_called()
    assert callback.metrics is None


def test_sanity_validation_does_not_collect_global_model_metrics_or_receive_model():
    callback = _make_callback()
    callback._receive_and_update_model = MagicMock()
    trainer = SimpleNamespace(
        sanity_checking=True,
        callback_metrics={"val_loss": torch.tensor(0.5)},
        state=SimpleNamespace(fn=TrainerFn.FITTING),
    )

    callback.on_validation_start(trainer, SimpleNet())
    callback.on_validation_end(trainer, SimpleNet())

    callback._receive_and_update_model.assert_not_called()
    assert callback.metrics is None


def test_real_lightning_fit_with_fedprox_and_gradient_accumulation():
    module = TinyLightningNet()
    input_model = FLModel(
        params=_clone_state_dict(module),
        meta={AlgorithmConstants.FEDPROX_MU: 0.2},
    )
    train_loader = DataLoader(TensorDataset(torch.randn(4, 2), torch.tensor([0, 1, 0, 1])), batch_size=1)

    with (
        patch("nvflare.app_opt.lightning.api.init"),
        patch("nvflare.app_opt.lightning.api.get_config", return_value={}),
        patch("nvflare.app_opt.lightning.api.receive", return_value=input_model),
        patch("nvflare.app_opt.lightning.api.is_train", return_value=True),
        patch("nvflare.app_opt.lightning.api.is_evaluate", return_value=False),
        patch("nvflare.app_opt.lightning.api.is_submit_model", return_value=False),
        patch("nvflare.app_opt.lightning.api.send") as send,
        patch("nvflare.app_opt.lightning.api.clear"),
    ):
        callback = FLCallback(rank=0)
        trainer = pl.Trainer(
            max_epochs=1,
            accumulate_grad_batches=2,
            callbacks=[callback],
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )
        trainer.fit(module, train_dataloaders=train_loader)

    output_model = send.call_args.args[0]
    assert output_model.meta[MetaKey.NUM_STEPS_CURRENT_ROUND] == 2
    assert AlgorithmConstants.SCAFFOLD_CTRL_DIFF not in output_model.meta
    handler = callback._algorithm_handler_manager._handlers[AlgorithmConstants.FEDPROX_MU]
    assert handler.active is False
    assert handler._global_parameters is None


def test_real_lightning_fit_with_scaffold_fedprox_and_gradient_accumulation_returns_controls():
    module = TinyLightningNet()
    input_model = FLModel(
        params=_clone_state_dict(module),
        meta={
            AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL: _zero_controls(module),
            AlgorithmConstants.FEDPROX_MU: 0.2,
        },
    )
    train_loader = DataLoader(TensorDataset(torch.randn(4, 2), torch.tensor([0, 1, 0, 1])), batch_size=1, shuffle=False)

    with (
        patch("nvflare.app_opt.lightning.api.init"),
        patch("nvflare.app_opt.lightning.api.get_config", return_value={}),
        patch("nvflare.app_opt.lightning.api.receive", return_value=input_model),
        patch("nvflare.app_opt.lightning.api.is_train", return_value=True),
        patch("nvflare.app_opt.lightning.api.is_evaluate", return_value=False),
        patch("nvflare.app_opt.lightning.api.is_submit_model", return_value=False),
        patch("nvflare.app_opt.lightning.api.send") as send,
        patch("nvflare.app_opt.lightning.api.clear"),
    ):
        callback = FLCallback(rank=0)
        trainer = pl.Trainer(
            max_epochs=1,
            accumulate_grad_batches=2,
            callbacks=[callback],
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )
        trainer.fit(module, train_dataloaders=train_loader)

    output_model = send.call_args.args[0]
    assert AlgorithmConstants.SCAFFOLD_CTRL_DIFF in output_model.meta
    assert output_model.meta[MetaKey.NUM_STEPS_CURRENT_ROUND] == 2
    scaffold_handler = callback._algorithm_handler_manager._handlers[AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL]
    fedprox_handler = callback._algorithm_handler_manager._handlers[AlgorithmConstants.FEDPROX_MU]
    assert scaffold_handler._helper.cnt == 2
    assert fedprox_handler.active is False


def test_real_lightning_train_with_evaluation_reuses_scaffold_model_and_returns_metrics():
    module = TinyLightningNet()
    input_model = FLModel(
        params=_clone_state_dict(module),
        meta={
            AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL: _zero_controls(module),
            AlgorithmConstants.FEDPROX_MU: 0.2,
        },
    )
    loader = DataLoader(TensorDataset(torch.randn(4, 2), torch.tensor([0, 1, 0, 1])), batch_size=1, shuffle=False)

    with (
        patch("nvflare.app_opt.lightning.api.init"),
        patch(
            "nvflare.app_opt.lightning.api.get_config",
            return_value={ConfigKey.TASK_EXCHANGE: {ConfigKey.TRAIN_WITH_EVAL: True}},
        ),
        patch("nvflare.app_opt.lightning.api.receive", return_value=input_model) as receive,
        patch("nvflare.app_opt.lightning.api.is_train", return_value=True),
        patch("nvflare.app_opt.lightning.api.is_evaluate", return_value=False),
        patch("nvflare.app_opt.lightning.api.is_submit_model", return_value=False),
        patch("nvflare.app_opt.lightning.api.send") as send,
        patch("nvflare.app_opt.lightning.api.clear"),
    ):
        callback = FLCallback(rank=0)
        trainer = pl.Trainer(
            max_epochs=1,
            callbacks=[callback],
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=1,
        )
        trainer.validate(module, dataloaders=loader)
        trainer.fit(module, train_dataloaders=loader, val_dataloaders=loader)

    output_model = send.call_args.args[0]
    assert receive.call_count == 1
    assert output_model.metrics["val_loss"] >= 0.0
    assert 0.0 <= output_model.metrics["accuracy"] <= 1.0
    assert AlgorithmConstants.SCAFFOLD_CTRL_DIFF in output_model.meta
    assert callback._pending_train_model is None


def test_real_lightning_fedavg_reports_per_round_steps_across_two_fits():
    module = TinyLightningNet()
    input_models = [
        FLModel(params=_clone_state_dict(module), current_round=round_idx, meta={}) for round_idx in range(2)
    ]
    loader = DataLoader(TensorDataset(torch.randn(4, 2), torch.tensor([0, 1, 0, 1])), batch_size=1, shuffle=False)

    with (
        patch("nvflare.app_opt.lightning.api.init"),
        patch("nvflare.app_opt.lightning.api.get_config", return_value={}),
        patch("nvflare.app_opt.lightning.api.receive", side_effect=input_models),
        patch("nvflare.app_opt.lightning.api.is_train", return_value=True),
        patch("nvflare.app_opt.lightning.api.is_evaluate", return_value=False),
        patch("nvflare.app_opt.lightning.api.is_submit_model", return_value=False),
        patch("nvflare.app_opt.lightning.api.send") as send,
        patch("nvflare.app_opt.lightning.api.clear"),
    ):
        callback = FLCallback(rank=0)
        trainer = pl.Trainer(
            max_epochs=1,
            callbacks=[callback],
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )
        trainer.fit(module, train_dataloaders=loader)
        trainer.fit(module, train_dataloaders=loader)

    assert [call.args[0].meta[MetaKey.NUM_STEPS_CURRENT_ROUND] for call in send.call_args_list] == [4, 4]


def test_real_lightning_max_steps_bounds_every_round_to_the_same_step_count():
    steps_per_round = 3
    num_rounds = 4
    module = TinyLightningNet()
    input_models = [
        FLModel(params=_clone_state_dict(module), current_round=round_idx, meta={}) for round_idx in range(num_rounds)
    ]
    loader = DataLoader(TensorDataset(torch.randn(8, 2), torch.tensor([0, 1] * 4)), batch_size=1, shuffle=False)

    with (
        patch("nvflare.app_opt.lightning.api.init"),
        patch("nvflare.app_opt.lightning.api.get_config", return_value={}),
        patch("nvflare.app_opt.lightning.api.receive", side_effect=input_models),
        patch("nvflare.app_opt.lightning.api.is_train", return_value=True),
        patch("nvflare.app_opt.lightning.api.is_evaluate", return_value=False),
        patch("nvflare.app_opt.lightning.api.is_submit_model", return_value=False),
        patch("nvflare.app_opt.lightning.api.send") as send,
        patch("nvflare.app_opt.lightning.api.clear"),
    ):
        callback = FLCallback(rank=0)
        trainer = pl.Trainer(
            max_steps=steps_per_round,
            callbacks=[callback],
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )
        for _ in range(num_rounds):
            trainer.fit(module, train_dataloaders=loader)

    assert [call.args[0].meta[MetaKey.NUM_STEPS_CURRENT_ROUND] for call in send.call_args_list] == [
        steps_per_round
    ] * num_rounds
    assert trainer.global_step == steps_per_round * num_rounds


class _TinyDataModule(pl.LightningDataModule):
    """Builds the validation set for every stage and the training set only for ``train_stages``."""

    def __init__(self, train_stages):
        super().__init__()
        self.train_stages = train_stages

    def setup(self, stage):
        if stage in self.train_stages:
            self.train_set = TensorDataset(torch.randn(8, 2), torch.tensor([0, 1] * 4))
        self.val_set = TensorDataset(torch.randn(8, 2), torch.tensor([0, 1] * 4))

    def train_dataloader(self):
        return DataLoader(self.train_set, batch_size=1, shuffle=False)

    def val_dataloader(self):
        return DataLoader(self.val_set, batch_size=1, shuffle=False)


def _run_real_lightning_tasks(tasks, trainer_kwargs, datamodule=None):
    """Drive one patched trainer through FL tasks: "train" calls fit, "evaluate" calls validate.

    Without a datamodule the loaders are passed to fit/validate directly and the module defines no
    train_dataloader hook, as in most Lightning code outside the NVFlare examples.
    """
    module = TinyLightningNet()
    input_models = [FLModel(params=_clone_state_dict(module), current_round=0, meta={}) for _ in tasks]
    loader = DataLoader(TensorDataset(torch.randn(8, 2), torch.tensor([0, 1] * 4)), batch_size=1, shuffle=False)
    fit_data = {"datamodule": datamodule} if datamodule else {"train_dataloaders": loader}
    validate_data = {"datamodule": datamodule} if datamodule else {"dataloaders": loader}

    with (
        patch("nvflare.app_opt.lightning.api.init"),
        patch("nvflare.app_opt.lightning.api.get_config", return_value={}),
        patch("nvflare.app_opt.lightning.api.receive", side_effect=input_models),
        patch("nvflare.app_opt.lightning.api.is_train", side_effect=[task == "train" for task in tasks]),
        patch("nvflare.app_opt.lightning.api.is_evaluate", side_effect=[task == "evaluate" for task in tasks]),
        patch("nvflare.app_opt.lightning.api.is_submit_model", return_value=False),
        patch("nvflare.app_opt.lightning.api.send") as send,
        patch("nvflare.app_opt.lightning.api.clear"),
    ):
        callback = FLCallback(rank=0)
        trainer = pl.Trainer(
            callbacks=[callback],
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            **trainer_kwargs,
        )
        for task in tasks:
            if task == "train":
                trainer.fit(module, **fit_data)
            else:
                trainer.validate(module, **validate_data)
    return [call.args[0] for call in send.call_args_list]


def _assert_task_results(tasks, sent, steps_per_round):
    assert len(sent) == len(tasks)
    for task, model in zip(tasks, sent):
        if task == "evaluate":
            assert model.params is None
            assert model.metrics["val_loss"] >= 0.0
        else:
            assert model.meta[MetaKey.NUM_STEPS_CURRENT_ROUND] == steps_per_round


BUDGETS = pytest.mark.parametrize(
    ("trainer_kwargs", "steps_per_round"),
    [({"max_epochs": 1}, 8), ({"max_steps": 3}, 3)],
    ids=["max_epochs", "max_steps"],
)


@BUDGETS
@pytest.mark.parametrize(
    "tasks",
    [["evaluate", "train", "train"], ["train", "evaluate", "train"], ["train", "evaluate"]],
    ids=["evaluate_first", "evaluate_between_rounds", "evaluate_after_training"],
)
def test_real_lightning_evaluate_task_keeps_the_training_budget(tasks, trainer_kwargs, steps_per_round):
    # An evaluate task trains nothing, so it must neither need a train dataloader
    # (estimated_stepping_batches loads one) nor raise the step budget of the next round.
    sent = _run_real_lightning_tasks(tasks, trainer_kwargs)

    _assert_task_results(tasks, sent, steps_per_round)


@BUDGETS
@pytest.mark.parametrize(
    "train_stages",
    [("fit", "validate"), ("fit",)],
    ids=["train_set_built_for_validate", "train_set_built_for_fit_only"],
)
def test_real_lightning_evaluate_first_with_a_datamodule(train_stages, trainer_kwargs, steps_per_round):
    # The NVFlare examples build the training set in setup("validate") too; many datamodules build it
    # for "fit" only. Neither may make an evaluate task touch training data or the step budget.
    tasks = ["evaluate", "train", "train"]
    sent = _run_real_lightning_tasks(tasks, trainer_kwargs, datamodule=_TinyDataModule(train_stages))

    _assert_task_results(tasks, sent, steps_per_round)


def test_real_lightning_fit_only_ignores_sanity_and_mid_fit_validation_metrics():
    module = TinyLightningNet()
    global_params = {key: torch.zeros_like(value) for key, value in module.state_dict().items()}
    input_models = [
        FLModel(
            params={key: value.clone() for key, value in global_params.items()},
            current_round=round_idx,
            meta={AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL: _zero_controls(module)},
        )
        for round_idx in range(2)
    ]
    loader = DataLoader(TensorDataset(torch.ones(4, 2), torch.zeros(4, dtype=torch.long)), batch_size=1, shuffle=False)

    with (
        patch("nvflare.app_opt.lightning.api.init"),
        patch("nvflare.app_opt.lightning.api.get_config", return_value={}),
        patch("nvflare.app_opt.lightning.api.receive", side_effect=input_models) as receive,
        patch("nvflare.app_opt.lightning.api.is_train", return_value=True),
        patch("nvflare.app_opt.lightning.api.is_evaluate", return_value=False),
        patch("nvflare.app_opt.lightning.api.is_submit_model", return_value=False),
        patch("nvflare.app_opt.lightning.api.send") as send,
        patch("nvflare.app_opt.lightning.api.clear"),
    ):
        callback = FLCallback(rank=0)
        trainer = pl.Trainer(
            max_epochs=1,
            callbacks=[callback],
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=1,
        )
        trainer.fit(module, train_dataloaders=loader, val_dataloaders=loader)
        trainer.fit(module, train_dataloaders=loader, val_dataloaders=loader)

    assert receive.call_count == 2
    assert send.call_count == 2
    assert [call.args[0].metrics for call in send.call_args_list] == [None, None]
    second_output = send.call_args_list[1].args[0]
    assert any(not torch.equal(second_output.params[key], global_params[key]) for key in global_params)
    assert set(second_output.meta[AlgorithmConstants.SCAFFOLD_CTRL_DIFF]) == set(dict(module.named_parameters()))
    assert callback._training_round_started is False


@pytest.mark.parametrize("restore_state", [False, True])
def test_patch_rejects_implicit_memory_restoration_in_task_workers(lightning_client, restore_state):
    trainer = SimpleNamespace(callbacks=[], global_rank=0)
    lightning_client.sys_info["task_checkpoint"] = {"input": None}
    if restore_state:
        with pytest.raises(ValueError, match="restore_state=True.*only in memory"):
            lightning_patch(trainer)
        assert trainer.callbacks == []
    else:
        lightning_patch(trainer, restore_state=False)
        assert any(isinstance(cb, FLCallback) for cb in trainer.callbacks)
        assert not any(isinstance(cb, RestoreState) for cb in trainer.callbacks)


def test_patch_allows_restore_state_in_task_workers_in_step_mode(lightning_client):
    trainer = SimpleNamespace(callbacks=[], global_rank=0)
    lightning_client.sys_info["task_checkpoint"] = {"input": None}

    lightning_patch(trainer, sync_every_n_steps=2)

    assert any(isinstance(cb, _StepSyncFLCallback) for cb in trainer.callbacks)
    assert not any(isinstance(cb, RestoreState) for cb in trainer.callbacks)


def test_patch_existing_callback_without_client_context(lightning_client):
    callback = FLCallback()
    client_api.default_context = None
    client_api.context_dict.clear()
    trainer = SimpleNamespace(callbacks=[callback], global_rank=0)
    lightning_patch(trainer)
    assert trainer.callbacks[0] is callback
    assert any(isinstance(cb, RestoreState) for cb in trainer.callbacks)


class _FakeFlare:
    def __init__(self, tasks, events=None):
        self._tasks = list(tasks)
        self.events = [] if events is None else events
        self.received = []
        self.sent = []
        self.sent_snapshots = []
        self._current = None
        self._receive_called = False

    def receive(self, *args, **kwargs):
        if self._current is None:
            if not self._tasks:
                self.events.append("receive:none")
                return None
            self._current = self._tasks.pop(0)
            self.received.append(self._current[1])
        self._receive_called = True
        self.events.append("receive")
        return self._current[1]

    def _task(self):
        return self._current[0] if self._current is not None else None

    def is_train(self):
        return self._task() == "train"

    def is_evaluate(self):
        return self._task() == "evaluate"

    def is_submit_model(self):
        return self._task() == "submit_model"

    def send(self, model, clear_cache=True):
        if not self._receive_called:
            raise RuntimeError('"receive" needs to be called before sending model!')
        self.sent.append(model)
        self.sent_snapshots.append({k: v.clone() if torch.is_tensor(v) else v for k, v in (model.params or {}).items()})
        self.events.append("send")
        if clear_cache:
            self.clear()

    def clear(self):
        self._current = None
        self._receive_called = False

    def steps(self):
        return [model.meta[MetaKey.NUM_STEPS_CURRENT_ROUND] for model in self.sent]


@contextmanager
def _flare(fake, config=None):
    api = "nvflare.app_opt.lightning.api"
    with (
        patch(f"{api}.init"),
        patch(f"{api}.get_config", return_value=config or {}),
        patch(f"{api}.receive", new=fake.receive),
        patch(f"{api}.is_train", new=fake.is_train),
        patch(f"{api}.is_evaluate", new=fake.is_evaluate),
        patch(f"{api}.is_submit_model", new=fake.is_submit_model),
        patch(f"{api}.send", new=fake.send),
        patch(f"{api}.clear", new=fake.clear),
    ):
        yield fake


class RecordingNet(TinyLightningNet):
    def __init__(self):
        super().__init__()
        self.seen = []

    def training_step(self, batch, batch_idx):
        optimizer = self.trainer.optimizers[0]
        momentum = optimizer.state.get(self.fc.weight, {}).get("momentum_buffer")
        self.seen.append(
            SimpleNamespace(
                sample=int(batch[0][0, 0]),
                weight=self.fc.weight.detach().clone(),
                optimizer=optimizer,
                momentum=None if momentum is None else momentum.clone(),
                last_epoch=self.trainer.lr_scheduler_configs[0].scheduler.last_epoch,
                epoch=self.trainer.current_epoch,
            )
        )
        return super().training_step(batch, batch_idx)

    def configure_optimizers(self):
        optimizer = torch.optim.SGD(self.parameters(), lr=0.1, momentum=0.9)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


class RecordingHooks(pl.Callback):
    def __init__(self, name, events):
        self.name = name
        self.events = events

    def on_fl_receive(self, trainer, pl_module, fl_model):
        self.events.append((self.name, "on_fl_receive", fl_model.current_round))

    def on_fl_model_loaded(self, trainer, pl_module, fl_model):
        self.events.append((self.name, "on_fl_model_loaded", fl_model.current_round))

    def on_fl_before_send(self, trainer, pl_module, fl_model):
        self.events.append((self.name, "on_fl_before_send", fl_model.params is None))


class ValidationEvents(pl.Callback):
    def __init__(self, events):
        self.events = events

    def on_validation_end(self, trainer, pl_module):
        self.events.append("val")


def _loader(num_samples):
    inputs = torch.arange(num_samples, dtype=torch.float32).unsqueeze(1).repeat(1, 2)
    return DataLoader(TensorDataset(inputs, torch.arange(num_samples) % 2), batch_size=1, shuffle=False)


class _DataModule(pl.LightningDataModule):
    def train_dataloader(self):
        return _loader(4)

    def val_dataloader(self):
        return _loader(2)


def _round_model(round_idx, weight=None, meta=None):
    weight = float(round_idx) if weight is None else weight
    params = {"fc.weight": torch.full((2, 2), weight), "fc.bias": torch.zeros(2)}
    return FLModel(params=params, current_round=round_idx, meta={} if meta is None else meta)


def _train_tasks(count, **kwargs):
    return [("train", _round_model(round_idx, **kwargs)) for round_idx in range(count)]


def _pl_trainer(**kwargs):
    options = dict(
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    options.update(kwargs)
    return pl.Trainer(**options)


def _fit_with_step_sync(fake, module, loader, sync_every_n_steps, val_loader=None, **trainer_kwargs):
    with _flare(fake):
        trainer = _pl_trainer(**trainer_kwargs)
        lightning_patch(trainer, sync_every_n_steps=sync_every_n_steps)
        trainer.fit(module, train_dataloaders=loader, val_dataloaders=val_loader)
    return trainer


@pytest.mark.parametrize(
    ("sync_interval", "samples", "limits"),
    [
        pytest.param(None, 0, {}, id="fit-empty"),
        pytest.param(None, 4, {"limit_train_batches": 0}, id="fit-disabled"),
        pytest.param(None, 4, {"max_steps": 0}, id="fit-zero-steps"),
        pytest.param(2, 0, {}, id="step-empty"),
        pytest.param(2, 4, {"limit_train_batches": 0}, id="step-disabled"),
        pytest.param(2, 0, {"max_steps": 0}, id="step-empty-zero-steps"),
    ],
)
def test_skipped_fit_fails_before_returning_to_client_loop(sync_interval, samples, limits):
    fake = _FakeFlare(_train_tasks(1))
    with _flare(fake):
        trainer = _pl_trainer(min_epochs=0, max_epochs=1, **limits)
        original = _trainer_limits(trainer)
        lightning_patch(trainer, sync_every_n_steps=sync_interval)
        with pytest.raises(RuntimeError, match="Lightning skipped training.*limit_train_batches"):
            trainer.fit(TinyLightningNet(), train_dataloaders=_loader(samples))

    assert fake.events == []
    assert _trainer_limits(trainer) == original


class _EmptyStream(torch.utils.data.IterableDataset):
    def __iter__(self):
        return iter(())


class _EpochGuard(pl.Callback):
    def __init__(self, max_epochs=1):
        self.max_epochs = max_epochs

    def on_fit_start(self, trainer, pl_module):
        self.epochs = 0

    def on_train_epoch_start(self, trainer, pl_module):
        self.epochs += 1
        if self.epochs > self.max_epochs:
            pytest.fail("Trainer exceeded the expected number of epochs")


class _ReloadingData(pl.LightningDataModule):
    def __init__(self, reload_result):
        super().__init__()
        self.reload_result = reload_result
        self.calls = 0

    def train_dataloader(self):
        self.calls += 1
        if self.calls == 2 and self.reload_result != "unsized-empty":
            return _loader(2 if self.reload_result == "data" else 0)
        return DataLoader(_EmptyStream())


@pytest.mark.parametrize("sync_interval", [None, 2])
@pytest.mark.parametrize("reload_interval", [1, 2])
@pytest.mark.parametrize("reload_result", ["data", "unsized-empty", "sized-empty"])
def test_empty_stream_allows_one_scheduled_reload(sync_interval, reload_interval, reload_result):
    data = _ReloadingData(reload_result)
    fake = _FakeFlare(_train_tasks(1))
    with _flare(fake):
        trainer = _pl_trainer(
            max_steps=2,
            reload_dataloaders_every_n_epochs=reload_interval,
            callbacks=[_EpochGuard(reload_interval + 1)],
        )
        lightning_patch(trainer, sync_every_n_steps=sync_interval)
        if reload_result == "data":
            trainer.fit(TinyLightningNet(), datamodule=data)
        else:
            with pytest.raises(RuntimeError, match="DataLoader yielded no batches"):
                trainer.fit(TinyLightningNet(), datamodule=data)
            assert trainer.current_epoch == 0

    assert data.calls == 2
    assert len(fake.received) == 1
    assert fake.steps() == ([2] if reload_result == "data" else [])


class _IteratorNet(TinyLightningNet):
    def training_step(self, dataloader_iter):
        batch, batch_idx, _ = next(dataloader_iter)
        return super().training_step(batch, batch_idx)


@pytest.mark.parametrize("limits", [{"max_epochs": 1}, {"max_epochs": 2}, {"max_steps": 4}])
def test_step_sync_can_retry_after_an_empty_first_epoch(limits):
    fake = _FakeFlare(_train_tasks(1))
    with _flare(fake):
        trainer = _pl_trainer(callbacks=[_EpochGuard()], **limits)
        lightning_patch(trainer, sync_every_n_steps=4)
        module = RecordingNet()
        with pytest.raises(RuntimeError, match="DataLoader yielded no batches"):
            trainer.fit(module, train_dataloaders=DataLoader(_EmptyStream()))
        assert trainer.current_epoch == 0
        assert trainer.global_step == 0
        assert fake.events == ["receive"]
        trainer.fit(module, train_dataloaders=_loader(4))

    assert fake.steps() == [4]
    assert trainer.global_step == 4
    for name, value in limits.items():
        assert getattr(trainer, name) == value


@pytest.mark.parametrize(
    "sync_interval,steps",
    [(None, 1), (None, 2), (None, 3), (4, 1), (4, 2), (4, 3), pytest.param(4, 4, id="between-rounds")],
)
def test_exhaustion_after_progress_in_a_fit_requires_restart(sync_interval, steps):
    class Once(torch.utils.data.IterableDataset):
        def __init__(self):
            self.samples = iter(_loader(steps).dataset)

        def __iter__(self):
            return self.samples

    class Guard(pl.Callback):
        def on_train_epoch_start(self, trainer, pl_module):
            if trainer.current_epoch > 1:
                pytest.fail("Trainer repeated the empty epoch")

    fake = _FakeFlare(_train_tasks(2))
    with _flare(fake):
        trainer = _pl_trainer(max_steps=4, callbacks=[Guard()])
        lightning_patch(trainer, sync_every_n_steps=sync_interval)
        module = RecordingNet()
        with pytest.raises(RuntimeError, match="Restart"):
            trainer.fit(module, train_dataloaders=DataLoader(Once()))
        assert trainer.global_step == steps
        assert fake.steps() == ([4] if steps == 4 else [])
        events = ["receive", "send", "receive"] if steps == 4 else ["receive"]
        assert fake.events == events
        with pytest.raises(RuntimeError, match="Restart"):
            trainer.fit(module, train_dataloaders=_loader(4))

    assert fake.events == events
    assert len(module.seen) == steps


@pytest.mark.parametrize("min_steps", [0, 1])
def test_empty_epoch_restores_limit_when_early_stopping_raises(min_steps):
    class MonitorNet(TinyLightningNet):
        def training_step(self, batch, batch_idx):
            loss = super().training_step(batch, batch_idx)
            self.log("train_loss", loss, on_epoch=True)
            return loss

    fake = _FakeFlare(_train_tasks(1))
    with _flare(fake):
        stop = EarlyStopping(monitor="train_loss", check_on_train_epoch_end=True)
        trainer = _pl_trainer(max_epochs=-1, min_steps=min_steps, max_steps=2, callbacks=[_EpochGuard(), stop])
        lightning_patch(trainer)
        module = MonitorNet()
        with pytest.raises(RuntimeError, match="train_loss.*not available"):
            trainer.fit(module, train_dataloaders=DataLoader(_EmptyStream()))
        assert trainer.max_epochs == -1
        assert fake.sent == []
        trainer.fit(module, train_dataloaders=_loader(2))

    assert fake.steps() == [2]


@pytest.mark.parametrize("cause", ["sized", "unsized", "zero-steps", "disabled"])
def test_direct_callback_reports_skipped_fit_without_poisoning_later_patch(cause):
    fake = _FakeFlare(_train_tasks(1))
    with _flare(fake):
        trainer = _pl_trainer(
            max_steps=0 if cause == "zero-steps" else 2,
            limit_train_batches=0 if cause == "disabled" else 1.0,
            callbacks=[FLCallback(), _EpochGuard()],
        )
        module = TinyLightningNet()
        loader = DataLoader(_EmptyStream()) if cause == "unsized" else _loader(0 if cause == "sized" else 2)
        with pytest.raises(RuntimeError, match="DataLoader"):
            trainer.fit(module, train_dataloaders=loader)
        assert fake.sent == []
        trainer.fit_loop.epoch_loop.max_steps = 2
        trainer.limit_train_batches = 1.0
        lightning_patch(trainer)
        trainer.fit(module, train_dataloaders=_loader(2))

    assert fake.steps() == [2]


@pytest.mark.parametrize("sync_interval", [None, 2])
def test_skipped_fit_finishes_cleanup_before_raising_and_can_retry(sync_interval, tmp_path):
    lock = tmp_path / "training.lock"

    class ResourceNet(TinyLightningNet):
        def setup(self, stage):
            lock.touch(exist_ok=False)

        def teardown(self, stage):
            lock.unlink()

    fake = _FakeFlare(_train_tasks(1))
    with _flare(fake):
        trainer = _pl_trainer(max_epochs=1, callbacks=[_EpochGuard()])
        lightning_patch(trainer, sync_every_n_steps=sync_interval)
        checked_fit = trainer.fit
        lightning_patch(trainer, sync_every_n_steps=sync_interval)
        assert trainer.fit is checked_fit
        module = ResourceNet()
        with patch.object(trainer.strategy, "teardown", wraps=trainer.strategy.teardown) as teardown:
            with pytest.raises(RuntimeError, match="Lightning skipped training"):
                trainer.fit(module, train_dataloaders=_loader(0))
            assert not lock.exists()
            teardown.assert_called_once()
        trainer.fit(module, train_dataloaders=_loader(2))

    assert not lock.exists()
    assert fake.steps() == [2]


@pytest.mark.parametrize("failure", ["sized", "unsized", "early-stopping", "monitor-before-reload"])
def test_skipped_fit_between_rounds_preserves_optimizer_and_scheduler_for_retry(failure):
    def run(skip):
        fake = _FakeFlare(_train_tasks(2))
        with _flare(fake):
            trainer = _pl_trainer(
                max_steps=2,
                callbacks=[_EpochGuard()],
                reload_dataloaders_every_n_epochs=1 if failure == "monitor-before-reload" else 0,
            )
            lightning_patch(trainer)
            module = RecordingNet()
            trainer.fit(module, train_dataloaders=_loader(2))
            if skip:
                progress = trainer.fit_loop.epoch_progress.state_dict()
                loader = _loader(0) if failure == "sized" else DataLoader(_EmptyStream())
                if failure in ("early-stopping", "monitor-before-reload"):
                    stop = EarlyStopping(monitor="train_loss", check_on_train_epoch_end=True)
                    trainer.callbacks.append(stop)
                    with pytest.raises(RuntimeError, match="train_loss.*not available"):
                        trainer.fit(module, train_dataloaders=loader)
                    trainer.callbacks.remove(stop)
                else:
                    with pytest.raises(RuntimeError, match="DataLoader"):
                        trainer.fit(module, train_dataloaders=loader)
                assert fake.steps() == [2]
                assert trainer.fit_loop.epoch_progress.state_dict() == progress
            trainer.fit(module, train_dataloaders=_loader(2))

        assert fake.steps() == [2, 2]
        assert module.seen[2].momentum is not None
        assert module.seen[2].last_epoch == 2
        return fake.sent_snapshots[1]

    expected = run(skip=False)
    actual = run(skip=True)
    for name, value in expected.items():
        assert torch.equal(actual[name], value)


class _StopAtEpochStart(_EpochGuard):
    def on_train_epoch_start(self, trainer, pl_module):
        super().on_train_epoch_start(trainer, pl_module)
        trainer.should_stop = True


def test_requested_stop_on_empty_stream_keeps_zero_step_reply():
    fake = _FakeFlare(_train_tasks(1))
    with _flare(fake):
        trainer = _pl_trainer(max_steps=2, callbacks=[_StopAtEpochStart()])
        lightning_patch(trainer)
        trainer.fit(TinyLightningNet(), train_dataloaders=DataLoader(_EmptyStream()))

    assert fake.steps() == [0]


def test_sized_empty_reload_preserves_plateau_scheduler_and_retry_weights():
    class PlateauNet(RecordingNet):
        def configure_optimizers(self):
            optimizer = torch.optim.SGD(self.parameters(), lr=0.1, momentum=0.9)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=0, factor=0.5)
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "monitor": "score"}}

        def on_train_epoch_end(self):
            # An extra scheduler step on this unchanged metric would halve the learning rate.
            self.log("score", 1.0)

        def on_train_start(self):
            self.start_lr = self.trainer.optimizers[0].param_groups[0]["lr"]

    def run(retry):
        fake = _FakeFlare(_train_tasks(2))
        with _flare(fake):
            trainer = _pl_trainer(max_steps=2, reload_dataloaders_every_n_epochs=1, callbacks=[_EpochGuard(2)])
            lightning_patch(trainer)
            module = PlateauNet()
            trainer.fit(module, train_dataloaders=_loader(2))
            if retry:
                data = _ReloadingData("sized-empty")
                with pytest.raises(RuntimeError, match="DataLoader yielded no batches"):
                    trainer.fit(module, datamodule=data)
                assert data.calls == 2
                assert fake.steps() == [2]
                assert trainer.lr_scheduler_configs[0].interval == "epoch"
            trainer.fit(module, train_dataloaders=_loader(2))

        assert fake.steps() == [2, 2]
        assert module.start_lr == 0.1
        assert module.seen[2].last_epoch == 1
        assert trainer.optimizers[0].param_groups[0]["lr"] == 0.05
        return fake.sent_snapshots[1]

    expected = run(retry=False)
    actual = run(retry=True)
    for name, value in expected.items():
        assert torch.equal(actual[name], value)


def test_empty_retry_preserves_epoch_scheduler_frequency():
    class EpochNet(RecordingNet):
        def configure_optimizers(self):
            config = super().configure_optimizers()
            config["lr_scheduler"].update(interval="epoch", frequency=2)
            return config

    def run(retry):
        fake = _FakeFlare(_train_tasks(2))
        with _flare(fake):
            trainer = _pl_trainer(max_steps=4, callbacks=[_EpochGuard(2)])
            lightning_patch(trainer)
            module = EpochNet()
            trainer.fit(module, train_dataloaders=_loader(2))
            if retry:
                with pytest.raises(RuntimeError, match="DataLoader yielded no batches"):
                    trainer.fit(module, train_dataloaders=DataLoader(_EmptyStream()))
            trainer.fit(module, train_dataloaders=_loader(2))
        assert fake.steps() == [4, 4]
        return fake.sent_snapshots[1], [batch.epoch for batch in module.seen]

    expected, epochs = run(retry=False)
    actual, retry_epochs = run(retry=True)
    for name, value in expected.items():
        assert torch.equal(actual[name], value)
    assert retry_epochs == epochs == [0, 0, 1, 1, 2, 2, 3, 3]


@pytest.mark.parametrize(
    "sync_interval,limits,module_type",
    [
        (None, {"max_steps": 2}, TinyLightningNet),
        (2, {"max_steps": 0}, TinyLightningNet),
        (2, {"max_steps": 0}, _IteratorNet),
        (2, {"max_epochs": 0}, _IteratorNet),
        (None, {"min_steps": 1, "max_steps": 2}, TinyLightningNet),
    ],
)
def test_empty_iterable_cannot_repeat_empty_epochs_without_an_epoch_limit(sync_interval, limits, module_type):
    fake = _FakeFlare(_train_tasks(1))
    with _flare(fake):
        guard = _StopAtEpochStart() if "min_steps" in limits else _EpochGuard()
        trainer = _pl_trainer(callbacks=[guard], **limits)
        lightning_patch(trainer, sync_every_n_steps=sync_interval)
        with pytest.raises(RuntimeError, match="DataLoader yielded no batches"):
            trainer.fit(module_type(), train_dataloaders=DataLoader(_EmptyStream()))

    assert fake.events == ["receive"]
    assert trainer.global_step == 0
    for limit, value in limits.items():
        assert getattr(trainer, limit) == value


def test_step_sync_accepts_batches_fetched_inside_training_step():
    fake = _FakeFlare(_train_tasks(2))
    _fit_with_step_sync(
        fake,
        _IteratorNet(),
        DataLoader(_UnsizedDataset()),
        sync_every_n_steps=2,
        max_steps=0,
        callbacks=[_EpochGuard()],
    )
    assert fake.steps() == [2, 2]


def test_step_sync_sends_every_n_steps_within_one_fit():
    fake = _FakeFlare(_train_tasks(4))

    trainer = _fit_with_step_sync(fake, RecordingNet(), _loader(8), sync_every_n_steps=2, max_epochs=1)

    assert fake.steps() == [2, 2, 2, 2]
    assert len(fake.received) == 4
    assert trainer.global_step == 8


def test_step_sync_counts_optimizer_steps_with_gradient_accumulation():
    fake = _FakeFlare(_train_tasks(2))

    _fit_with_step_sync(fake, RecordingNet(), _loader(8), sync_every_n_steps=2, max_epochs=1, accumulate_grad_batches=2)

    assert fake.steps() == [2, 2]


def test_step_sync_trains_each_received_model_from_the_next_batch():
    module = RecordingNet()
    fake = _FakeFlare(_train_tasks(10))

    _fit_with_step_sync(fake, module, _loader(8), sync_every_n_steps=2, max_epochs=1)

    for round_idx in range(4):
        assert torch.equal(module.seen[2 * round_idx].weight, torch.full((2, 2), float(round_idx)))


class TwoStepsPerBatchNet(TinyLightningNet):
    def __init__(self):
        super().__init__()
        self.automatic_optimization = False

    def training_step(self, batch, batch_idx):
        optimizer = self.optimizers()
        for _ in range(2):
            optimizer.zero_grad()
            self.manual_backward(super().training_step(batch, batch_idx))
            optimizer.step()


def test_step_sync_rejects_a_batch_that_passes_the_sync_point():
    fake = _FakeFlare(_train_tasks(2))

    with pytest.raises(RuntimeError, match="took the round to 4 optimizer steps, past sync_every_n_steps=3"):
        _fit_with_step_sync(fake, TwoStepsPerBatchNet(), _loader(8), sync_every_n_steps=3, max_epochs=1)

    assert fake.sent == []


def test_step_sync_supports_several_steps_per_batch_when_n_is_a_multiple():
    fake = _FakeFlare(_train_tasks(2))

    trainer = _fit_with_step_sync(fake, TwoStepsPerBatchNet(), _loader(8), sync_every_n_steps=4, max_epochs=1)

    assert fake.steps() == [4, 4]
    assert trainer.global_step == 8


def test_step_sync_keeps_optimizer_scheduler_and_data_order_across_syncs():
    module = RecordingNet()
    fake = _FakeFlare(_train_tasks(4))

    _fit_with_step_sync(fake, module, _loader(8), sync_every_n_steps=2, max_epochs=1)

    assert len({id(record.optimizer) for record in module.seen}) == 1
    assert all(record.momentum is not None for record in module.seen[1:])
    assert [record.last_epoch for record in module.seen] == list(range(8))
    assert [record.sample for record in module.seen] == list(range(8))
    assert {record.epoch for record in module.seen} == {0}


@pytest.mark.parametrize(
    ("num_batches", "sync_every_n_steps", "num_rounds", "trainer_kwargs", "expected_epochs"),
    [
        pytest.param(4, 2, 4, {"max_epochs": 1}, 2, id="beyond-max-epochs"),
        pytest.param(3, 2, 3, {"max_epochs": 1}, 2, id="round-crosses-an-epoch"),
        pytest.param(2, 4, 2, {"max_epochs": 1}, 4, id="epochs-shorter-than-n"),
        pytest.param(8, 2, 4, {"max_steps": 5}, 1, id="beyond-max-steps"),
        pytest.param(4, 2, 2, {"max_epochs": 1, "max_steps": 0}, 1, id="zero-max-steps"),
        pytest.param(4, 2, 2, {"max_epochs": 0}, 1, id="zero-max-epochs"),
    ],
)
def test_step_sync_server_decides_how_many_rounds_run(
    num_batches, sync_every_n_steps, num_rounds, trainer_kwargs, expected_epochs
):
    module = RecordingNet()
    fake = _FakeFlare(_train_tasks(num_rounds))

    trainer = _fit_with_step_sync(
        fake, module, _loader(num_batches), sync_every_n_steps=sync_every_n_steps, **trainer_kwargs
    )

    assert fake.steps() == [sync_every_n_steps] * num_rounds
    assert fake.events[-1] == "receive:none"
    assert trainer.global_step == sync_every_n_steps * num_rounds
    assert len({record.epoch for record in module.seen}) == expected_epochs
    for limit, value in trainer_kwargs.items():
        assert getattr(trainer, limit) == value


class StopAtStep(pl.Callback):
    def __init__(self, step):
        self.step = step

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step == self.step:
            trainer.should_stop = True


def test_step_sync_sends_the_open_round_when_the_trainer_stops_itself():
    fake = _FakeFlare(_train_tasks(10))

    trainer = _fit_with_step_sync(
        fake, RecordingNet(), _loader(8), sync_every_n_steps=4, max_epochs=1, callbacks=[StopAtStep(6)]
    )

    assert fake.steps() == [4, 2]
    assert trainer.global_step == 6


class StopAtBatch(pl.Callback):
    def __init__(self, batch_idx):
        self.batch_idx = batch_idx

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx == self.batch_idx:
            trainer.should_stop = True


@pytest.mark.parametrize("algorithm", ["fedavg", "scaffold", "fedprox"])
def test_step_sync_does_not_send_a_round_without_optimizer_steps(caplog, algorithm):
    module = RecordingNet()
    meta = {
        "fedavg": None,
        "scaffold": {AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL: _zero_controls(module)},
        "fedprox": {AlgorithmConstants.FEDPROX_MU: 0.1},
    }[algorithm]
    fake = _FakeFlare(_train_tasks(10, meta=meta))

    with caplog.at_level(logging.WARNING, logger="_StepSyncFLCallback"):
        trainer = _fit_with_step_sync(
            fake,
            module,
            _loader(8),
            sync_every_n_steps=2,
            max_epochs=1,
            accumulate_grad_batches=2,
            callbacks=[StopAtBatch(4)],
        )

    callback = next(cb for cb in trainer.callbacks if isinstance(cb, _StepSyncFLCallback))
    assert fake.steps() == [2]
    assert len(fake.received) == 2
    assert trainer.global_step == 2
    assert all(not handler.active for handler in callback._algorithm_handler_manager._handlers.values())
    assert [r for r in caplog.records if "stopped before the first optimizer step of round 1" in r.getMessage()]


@pytest.mark.parametrize("algorithm", ["fedavg", "scaffold", "fedprox"])
def test_fit_per_round_sends_zero_steps_when_stopped_before_the_first_optimizer_step(caplog, algorithm):
    module = RecordingNet()
    meta = {
        "fedavg": None,
        "scaffold": {AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL: _zero_controls(module)},
        "fedprox": {AlgorithmConstants.FEDPROX_MU: 0.1},
    }[algorithm]
    fake = _FakeFlare(_train_tasks(1, meta=meta))

    with caplog.at_level(logging.WARNING, logger="FLCallback"), _flare(fake):
        trainer = _pl_trainer(max_epochs=1, accumulate_grad_batches=2, callbacks=[StopAtBatch(0)])
        lightning_patch(trainer)
        trainer.fit(module, train_dataloaders=_loader(4))

    assert trainer.global_step == 0
    assert fake.steps() == [0]
    assert AlgorithmConstants.SCAFFOLD_CTRL_DIFF not in fake.sent[0].meta
    assert torch.equal(fake.sent_snapshots[0]["fc.weight"], fake.received[0].params["fc.weight"])
    assert [
        r
        for r in caplog.records
        if "stopped before the first optimizer step of round 0" in r.getMessage()
        and "0 optimizer steps and no generated algorithm update" in r.getMessage()
    ]


def test_fit_per_round_zero_step_overrides_user_num_steps_meta_with_scaffold():
    module = RecordingNet()
    module.__fl_meta__ = {MetaKey.NUM_STEPS_CURRENT_ROUND: 5}
    fake = _FakeFlare(_train_tasks(1, meta={AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL: _zero_controls(module)}))

    with _flare(fake):
        trainer = _pl_trainer(max_epochs=1, accumulate_grad_batches=2, callbacks=[StopAtBatch(0)])
        lightning_patch(trainer)
        trainer.fit(module, train_dataloaders=_loader(4))

    assert fake.steps() == [0]
    assert AlgorithmConstants.SCAFFOLD_CTRL_DIFF not in fake.sent[0].meta


class ManualRawOptimizerNet(TinyLightningNet):
    def __init__(self):
        super().__init__()
        self.automatic_optimization = False
        self.__fl_meta__ = {}

    def training_step(self, batch, batch_idx):
        optimizer = self.optimizers(use_pl_optimizer=False)
        optimizer.zero_grad()
        loss = super().training_step(batch, batch_idx)
        self.manual_backward(loss)
        optimizer.step()
        self.__fl_meta__[MetaKey.NUM_STEPS_CURRENT_ROUND] = self.__fl_meta__.get(MetaKey.NUM_STEPS_CURRENT_ROUND, 0) + 1
        return loss


def test_fit_per_round_preserves_explicit_num_steps_with_manual_raw_optimizer():
    module = ManualRawOptimizerNet()
    fake = _FakeFlare(_train_tasks(1))

    with _flare(fake):
        trainer = _pl_trainer(max_epochs=1)
        lightning_patch(trainer)
        trainer.fit(module, train_dataloaders=_loader(4))

    assert trainer.global_step == 0
    assert fake.steps() == [4]
    assert not torch.equal(fake.sent_snapshots[0]["fc.weight"], fake.received[0].params["fc.weight"])


class _StopWhenArmed(pl.Callback):
    def __init__(self):
        self.armed = False

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.armed:
            trainer.should_stop = True


def test_fit_per_round_recovers_across_zero_step_round_with_scaffold_and_fedprox():
    module = RecordingNet()
    meta = {
        AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL: _zero_controls(module),
        AlgorithmConstants.FEDPROX_MU: 0.1,
    }
    fake = _FakeFlare(_train_tasks(3, meta=meta))
    stop_cb = _StopWhenArmed()

    with _flare(fake):
        trainer = _pl_trainer(max_epochs=1, accumulate_grad_batches=2, callbacks=[stop_cb])
        lightning_patch(trainer)
        callback = next(cb for cb in trainer.callbacks if isinstance(cb, FLCallback))

        trainer.fit(module, train_dataloaders=_loader(4))
        scaffold_handler = callback._algorithm_handler_manager._handlers[AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL]
        c_local_before = {k: v.clone() for k, v in scaffold_handler._helper.c_local.state_dict().items()}
        assert torch.count_nonzero(c_local_before["fc.bias"]) > 0

        module.fc.bias.requires_grad_(False)
        stop_cb.armed = True
        trainer.fit(module, train_dataloaders=_loader(4))
        c_local_after = scaffold_handler._helper.c_local.state_dict()
        assert all(torch.equal(c_local_after[k], v) for k, v in c_local_before.items())

        module.fc.bias.requires_grad_(True)
        stop_cb.armed = False
        round3_c_local_at_start = {}

        class _RecordCLocalOnTrainStart(pl.Callback):
            def on_train_start(self, trainer, pl_module):
                round3_c_local_at_start.update(
                    {k: v.clone() for k, v in scaffold_handler._helper.c_local.state_dict().items()}
                )

        trainer.callbacks.append(_RecordCLocalOnTrainStart())
        trainer.fit(module, train_dataloaders=_loader(4))

    assert torch.equal(round3_c_local_at_start["fc.bias"], c_local_before["fc.bias"])

    assert fake.steps() == [2, 0, 2]
    assert AlgorithmConstants.SCAFFOLD_CTRL_DIFF in fake.sent[0].meta
    assert AlgorithmConstants.SCAFFOLD_CTRL_DIFF not in fake.sent[1].meta
    assert AlgorithmConstants.SCAFFOLD_CTRL_DIFF in fake.sent[2].meta


def test_step_sync_does_not_wait_for_the_next_task_when_the_trainer_stops_on_a_sync_batch():
    fake = _FakeFlare(_train_tasks(10))

    trainer = _fit_with_step_sync(
        fake, RecordingNet(), _loader(8), sync_every_n_steps=2, max_epochs=1, callbacks=[StopAtStep(4)]
    )

    assert fake.steps() == [2, 2]
    assert fake.events == ["receive", "send", "receive", "send"]
    assert trainer.global_step == 4


def test_step_sync_with_one_task_per_process_sends_one_round_and_returns():
    fake = _FakeFlare(_train_tasks(1))

    trainer = _fit_with_step_sync(fake, RecordingNet(), _loader(8), sync_every_n_steps=2, max_epochs=1)

    assert fake.steps() == [2]
    assert fake.events == ["receive", "send", "receive:none"]
    assert trainer.global_step == 2


class OneCycleNet(RecordingNet):
    def __init__(self, total_steps):
        super().__init__()
        self.total_steps = total_steps

    def configure_optimizers(self):
        optimizer = torch.optim.SGD(self.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.1, total_steps=self.total_steps)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


class ClearStopAtStep(pl.Callback):
    def __init__(self, step):
        self.step = step

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step == self.step:
            trainer.should_stop = False


@pytest.mark.parametrize("tasks, expected_steps", [(4, [2, 2, 2, 2]), (1, [2])])
def test_step_sync_receives_at_batch_start_when_a_later_callback_clears_the_stop(tasks, expected_steps):
    fake = _FakeFlare(_train_tasks(tasks))

    with _flare(fake):
        trainer = _pl_trainer(max_epochs=1, callbacks=[StopAtStep(2)])
        lightning_patch(trainer, sync_every_n_steps=2)
        trainer.callbacks.append(ClearStopAtStep(2))
        module = RecordingNet()
        trainer.fit(module, train_dataloaders=_loader(8))

    assert fake.steps() == expected_steps
    assert trainer.global_step == sum(expected_steps)
    assert trainer.lr_scheduler_configs[0].scheduler.last_epoch == sum(expected_steps)
    assert all(torch.equal(module.state_dict()[key], value) for key, value in fake.sent_snapshots[-1].items())
    assert "on_train_batch_start" not in vars(module)


def test_step_sync_stops_a_bounded_scheduler_when_the_batch_start_receive_finds_no_task():
    fake = _FakeFlare(_train_tasks(2))

    with _flare(fake):
        trainer = _pl_trainer(max_epochs=1, callbacks=[StopAtStep(4)])
        lightning_patch(trainer, sync_every_n_steps=2)
        trainer.callbacks.append(ClearStopAtStep(4))
        module = OneCycleNet(total_steps=4)
        trainer.fit(module, train_dataloaders=_loader(8))

    assert trainer.global_step == len(module.seen) == 4
    assert trainer.lr_scheduler_configs[0].scheduler.last_epoch == 4


@pytest.mark.timeout(60)
@pytest.mark.parametrize("trainer_kwargs", [{"min_steps": 100}, {"min_epochs": 5}], ids=["min-steps", "min-epochs"])
def test_step_sync_stops_when_the_server_finishes_before_the_trainer_minimum(trainer_kwargs):
    fake = _FakeFlare(_train_tasks(2))

    trainer = _fit_with_step_sync(fake, RecordingNet(), _loader(4), sync_every_n_steps=2, **trainer_kwargs)

    assert fake.steps() == [2, 2]
    assert trainer.global_step == 4


class FailAtStep(pl.Callback):
    def __init__(self, step):
        self.step = step

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step == self.step:
            raise RuntimeError("boom")


def _trainer_limits(trainer):
    fit_loop = trainer.fit_loop
    return fit_loop.max_epochs, fit_loop.epoch_loop.max_steps, fit_loop.min_epochs, fit_loop.epoch_loop.min_steps


@pytest.mark.parametrize("fails", [False, True], ids=["train-end", "exception"])
def test_step_sync_restores_the_trainer_limits_after_fit(fails):
    fake = _FakeFlare(_train_tasks(3))
    callbacks = [FailAtStep(3)] if fails else []

    with _flare(fake):
        trainer = _pl_trainer(max_epochs=2, max_steps=7, min_epochs=1, min_steps=3, callbacks=callbacks)
        limits = _trainer_limits(trainer)
        lightning_patch(trainer, sync_every_n_steps=2)
        if fails:
            with pytest.raises(RuntimeError, match="boom"):
                trainer.fit(RecordingNet(), train_dataloaders=_loader(4))
        else:
            trainer.fit(RecordingNet(), train_dataloaders=_loader(4))

    assert _trainer_limits(trainer) == limits


def test_step_sync_warns_once_when_training_passes_the_trainer_limit(caplog):
    fake = _FakeFlare(_train_tasks(4))

    with caplog.at_level(logging.WARNING, logger="_StepSyncFLCallback"):
        _fit_with_step_sync(fake, RecordingNet(), _loader(4), sync_every_n_steps=2, max_epochs=1)

    warnings = [r for r in caplog.records if "passed the trainer's own limit of 4" in r.getMessage()]
    assert len(warnings) == 1
    assert fake.steps() == [2, 2, 2, 2]


def test_step_sync_does_not_warn_within_the_trainer_limit(caplog):
    fake = _FakeFlare(_train_tasks(2))

    with caplog.at_level(logging.WARNING, logger="_StepSyncFLCallback"):
        _fit_with_step_sync(fake, RecordingNet(), _loader(4), sync_every_n_steps=2, max_epochs=1)

    assert not [r for r in caplog.records if "passed the trainer's own limit" in r.getMessage()]


class _UnsizedDataset(torch.utils.data.IterableDataset):
    def __iter__(self):
        return iter(_loader(4).dataset)


def test_step_sync_does_not_warn_without_a_trainer_step_limit(caplog):
    fake = _FakeFlare(_train_tasks(3))

    with caplog.at_level(logging.WARNING, logger="_StepSyncFLCallback"):
        _fit_with_step_sync(
            fake, RecordingNet(), DataLoader(_UnsizedDataset(), batch_size=1), sync_every_n_steps=2, max_epochs=1
        )

    assert fake.steps() == [2, 2, 2]
    assert not [r for r in caplog.records if "passed the trainer's own limit" in r.getMessage()]


class ValidationWeights(pl.Callback):
    def __init__(self):
        self.weights = []

    def on_validation_start(self, trainer, pl_module):
        self.weights.append(pl_module.fc.weight.detach().clone())


def test_step_sync_skips_the_final_validation_when_the_last_sync_falls_between_validations():
    events = []
    fake = _FakeFlare(_train_tasks(2), events=events)

    _fit_with_step_sync(
        fake,
        RecordingNet(),
        _loader(6),
        sync_every_n_steps=2,
        val_loader=_loader(2),
        max_epochs=1,
        val_check_interval=3,
        callbacks=[ValidationEvents(events)],
    )

    assert events == ["receive", "send", "receive", "val", "send", "receive:none"]
    assert events.count("val") == 1


class EpochSchedulerNet(RecordingNet):
    def __init__(self, plateau):
        super().__init__()
        self.plateau = plateau

    def configure_optimizers(self):
        optimizer = torch.optim.SGD(self.parameters(), lr=0.1)
        if self.plateau:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"}}
        return {"optimizer": optimizer, "lr_scheduler": torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)}


@pytest.mark.parametrize("plateau", [True, False], ids=["reduce-on-plateau", "step-lr"])
def test_step_sync_does_not_step_epoch_schedulers_on_the_skip_at_the_server_end(plateau):
    module = EpochSchedulerNet(plateau)

    trainer = _fit_with_step_sync(
        _FakeFlare(_train_tasks(1)),
        module,
        _loader(8),
        sync_every_n_steps=2,
        val_loader=_loader(2),
        max_epochs=1,
        val_check_interval=4,
    )

    assert trainer.global_step == 2
    assert trainer.lr_scheduler_configs[0].scheduler.last_epoch == 0
    assert trainer.optimizers[0].param_groups[0]["lr"] == 0.1


@pytest.mark.parametrize("plateau", [True, False], ids=["reduce-on-plateau", "step-lr"])
def test_step_sync_checkpoint_at_the_server_end_skip_keeps_the_scheduler_state(tmp_path, plateau):
    checkpoint = pl.callbacks.ModelCheckpoint(dirpath=tmp_path, save_last=True)

    _fit_with_step_sync(
        _FakeFlare(_train_tasks(1)),
        EpochSchedulerNet(plateau),
        _loader(8),
        sync_every_n_steps=2,
        max_epochs=1,
        limit_val_batches=0,
        enable_checkpointing=True,
        callbacks=[checkpoint],
    )

    assert len(torch.load(tmp_path / "last.ckpt", weights_only=False)["lr_schedulers"]) == 1


class EpochEndEvents(pl.Callback):
    def __init__(self, events):
        self.events = events

    def on_train_epoch_end(self, trainer, pl_module):
        self.events.append("epoch_end")


def _fit_validating_every_sync(fake, module, num_batches, callbacks=(), **trainer_kwargs):
    trainer_kwargs.setdefault("val_check_interval", 2)
    return _fit_with_step_sync(
        fake,
        module,
        _loader(num_batches),
        sync_every_n_steps=2,
        val_loader=_loader(2),
        max_epochs=1,
        callbacks=list(callbacks),
        **trainer_kwargs,
    )


def test_step_sync_validates_before_the_receive_and_trains_the_received_model_next():
    events = []
    weights = ValidationWeights()
    module = RecordingNet()
    fake = _FakeFlare(_train_tasks(2), events=events)

    _fit_validating_every_sync(fake, module, 6, callbacks=[ValidationEvents(events), weights])

    assert events == ["receive", "send", "val", "receive", "send", "val", "receive:none"]
    assert torch.equal(weights.weights[0], fake.sent_snapshots[0]["fc.weight"])
    assert torch.equal(module.seen[2].weight, torch.full((2, 2), 1.0))


@pytest.mark.parametrize("num_rounds", [1, 3])
def test_step_sync_stops_at_the_server_end_without_an_extra_step(num_rounds):
    events = []
    module = RecordingNet()
    fake = _FakeFlare(_train_tasks(num_rounds), events=events)

    trainer = _fit_validating_every_sync(fake, module, 8, callbacks=[ValidationEvents(events)])

    assert trainer.global_step == len(module.seen) == 2 * num_rounds
    assert fake.steps() == [2] * num_rounds
    assert events.count("val") == num_rounds
    assert events[-1] == "receive:none"
    assert trainer.lr_scheduler_configs[0].scheduler.last_epoch == 2 * num_rounds


def test_step_sync_receives_after_the_epoch_end_validation():
    events = []
    module = RecordingNet()
    fake = _FakeFlare(_train_tasks(2), events=events)

    trainer = _fit_validating_every_sync(
        fake, module, 2, callbacks=[ValidationEvents(events), EpochEndEvents(events)], val_check_interval=1.0
    )

    assert events == [
        "receive",
        "send",
        "val",
        "epoch_end",
        "receive",
        "send",
        "val",
        "epoch_end",
        "receive:none",
    ]
    assert torch.equal(module.seen[2].weight, torch.full((2, 2), 1.0))
    assert trainer.global_step == len(module.seen) == 4
    assert trainer.current_epoch == 2
    assert trainer.lr_scheduler_configs[0].scheduler.last_epoch == 4


@pytest.mark.parametrize("num_batches", [8, 4], ids=["mid-epoch", "epoch-end"])
def test_step_sync_leaves_evaluate_and_submit_model_tasks_for_after_fit(num_batches):
    module = RecordingNet()
    fake = _FakeFlare(_train_tasks(2) + [("evaluate", _round_model(9)), ("submit_model", FLModel(params={}))])

    with _flare(fake):
        trainer = _pl_trainer(max_epochs=1, val_check_interval=2)
        lightning_patch(trainer, sync_every_n_steps=2)
        trainer.fit(module, train_dataloaders=_loader(num_batches), val_dataloaders=_loader(2))
        assert trainer.global_step == len(module.seen) == 4
        assert all(not torch.equal(record.weight, torch.full((2, 2), 9.0)) for record in module.seen)
        while fake.receive() is not None and fake.is_evaluate():
            trainer.validate(module, dataloaders=_loader(2))

    assert [model.meta[MetaKey.NUM_STEPS_CURRENT_ROUND] for model in fake.sent[:2]] == [2, 2]
    assert fake.sent[2].params is None
    assert fake.sent[2].metrics["val_loss"] >= 0.0
    assert torch.equal(module.fc.weight.detach(), torch.full((2, 2), 9.0))
    assert fake.is_submit_model()


def _auto_validate_config():
    return {ConfigKey.TASK_EXCHANGE: {ConfigKey.AUTO_VALIDATE: True}}


@pytest.mark.parametrize("data", ["datamodule", "positional_dm", "loaders", "positional_loaders", "module"])
def test_post_fit_evaluation_reuses_fit_data_and_answers_each_task_once(data):
    class Net(RecordingNet):
        def val_dataloader(self):
            assert data == "module"
            return _loader(2)

        def validation_step(self, batch, batch_idx):
            self.log("score", self.fc.weight[0, 0], batch_size=1)

    module = Net()
    tasks = _train_tasks(2) + [("evaluate", _round_model(r)) for r in (7, 9)] + _train_tasks(1)
    fake = _FakeFlare(tasks)
    with _flare(fake, config=_auto_validate_config()):
        trainer = _pl_trainer(max_epochs=1, val_check_interval=2)
        lightning_patch(trainer, sync_every_n_steps=2)
        if data == "datamodule":
            trainer.fit(model=module, datamodule=_DataModule())
        elif data == "positional_dm":
            trainer.fit(module, _DataModule())
        elif data == "loaders":
            trainer.fit(module, train_dataloaders=_loader(8), val_dataloaders=_loader(2))
        elif data == "positional_loaders":
            trainer.fit(module, _loader(8), _loader(2))
        else:
            trainer.fit(module, _loader(8))

    assert trainer.global_step == len(module.seen) == 4
    assert [m.meta[MetaKey.NUM_STEPS_CURRENT_ROUND] for m in fake.sent[:2]] == [2, 2]
    assert [m.metrics for m in fake.sent[2:]] == [{"score": 7.0}, {"score": 9.0}]
    assert all(m.params is None for m in fake.sent[2:])
    assert torch.equal(module.fc.weight.detach(), tasks[3][1].params["fc.weight"])
    assert fake.is_train() and fake.receive() is tasks[-1][1]


@pytest.mark.parametrize("evaluate", [False, True])
def test_post_fit_evaluation_returns_on_shutdown_without_an_extra_receive(evaluate):
    fake = _FakeFlare(_train_tasks(1) + ([("evaluate", _round_model(1))] if evaluate else []))
    with _flare(fake, config=_auto_validate_config()):
        trainer = _pl_trainer()
        lightning_patch(trainer, sync_every_n_steps=2)
        trainer.fit(RecordingNet(), datamodule=_DataModule())

    assert fake.events.count("receive:none") == 1
    assert len(fake.sent) == 1 + int(evaluate)
    if evaluate:
        assert fake.sent[-1].params is None and "accuracy" in fake.sent[-1].metrics


class _TrainOnlyNet(RecordingNet):
    validation_step = pl.LightningModule.validation_step


@pytest.mark.parametrize(
    "cause,expected",
    [("train_only", "validation_step"), ("no_loader", "validation data"), ("disabled", "limit_val_batches")],
)
def test_auto_validate_rejects_unavailable_validation_before_training(cause, expected):
    net = _TrainOnlyNet() if cause == "train_only" else RecordingNet()
    fake = _FakeFlare(_train_tasks(1))
    with _flare(fake, config=_auto_validate_config()):
        trainer = _pl_trainer(limit_val_batches=0 if cause == "disabled" else 1.0)
        lightning_patch(trainer, sync_every_n_steps=2)
        with pytest.raises(ValueError, match=f"auto_validate=True.*{expected}"):
            trainer.fit(net, _loader(4), None if cause == "no_loader" else _loader(2))

    assert trainer.global_step == 0 and not net.seen
    assert not fake.received and not fake.sent


def test_train_only_step_sync_does_not_require_validation_by_default():
    fake = _FakeFlare(_train_tasks(1))
    _fit_with_step_sync(fake, _TrainOnlyNet(), _loader(4), sync_every_n_steps=2)
    assert fake.steps() == [2]


@pytest.mark.parametrize("cause", ["empty", "no_metrics", "exception"])
def test_post_fit_evaluation_never_sends_missing_or_stale_metrics(cause):
    class Net(RecordingNet):
        def validation_step(self, batch, batch_idx):
            # Local validation produces metrics before the standalone task.
            if self.trainer.state.fn == TrainerFn.FITTING or cause != "no_metrics":
                return super().validation_step(batch, batch_idx)

        def on_validation_end(self):
            if cause == "exception" and self.trainer.state.fn == TrainerFn.VALIDATING:
                raise RuntimeError("validation failed after callback")

    fake = _FakeFlare(_train_tasks(1) + [("evaluate", _round_model(9))])
    with _flare(fake, config=_auto_validate_config()):
        trainer = _pl_trainer(val_check_interval=2)
        lightning_patch(trainer, sync_every_n_steps=2)
        expected = {"exception": "validation failed after callback", "no_metrics": "no metrics"}.get(
            cause, "no validation batches"
        )
        with pytest.raises(RuntimeError, match=expected):
            trainer.fit(Net(), _loader(4), _loader(0 if cause == "empty" else 2))

    assert fake.steps() == [2]
    assert fake.is_evaluate()


def test_post_fit_evaluation_rejects_epoch_metrics_from_an_empty_iterable():
    class EmptyStream(torch.utils.data.IterableDataset):
        def __iter__(self):
            return iter(())

    class Net(RecordingNet):
        def on_validation_epoch_end(self):
            self.log("accuracy", 0.0)

    fake = _FakeFlare(_train_tasks(1) + [("evaluate", _round_model(9))])
    with _flare(fake, config=_auto_validate_config()):
        trainer = _pl_trainer()
        lightning_patch(trainer, sync_every_n_steps=2)
        with pytest.raises(RuntimeError, match="no validation batches"):
            trainer.fit(Net(), _loader(4), DataLoader(EmptyStream()))

    assert fake.steps() == [2]
    assert fake.is_evaluate()


def test_post_fit_native_score_cannot_be_replaced_by_a_send_hook():
    class Replace(pl.Callback):
        def on_fl_before_send(self, trainer, pl_module, fl_model):
            if fl_model.params is None:
                fl_model.metrics["accuracy"] = -1.0

    fake = _FakeFlare(_train_tasks(1) + [("evaluate", _round_model(9))])
    with _flare(fake, config=_auto_validate_config()):
        trainer = _pl_trainer(callbacks=[Replace()])
        lightning_patch(trainer, sync_every_n_steps=2)
        with pytest.raises(ValueError, match="on_fl_before_send"):
            trainer.fit(RecordingNet(), datamodule=_DataModule())
    assert fake.steps() == [2] and fake.is_evaluate()


def test_post_fit_evaluation_rejects_a_hook_that_adds_weights():
    class AddWeights(pl.Callback):
        def on_fl_before_send(self, trainer, pl_module, fl_model):
            if fl_model.params is None:
                fl_model.params = pl_module.state_dict()

    fake = _FakeFlare(_train_tasks(1) + [("evaluate", _round_model(9))])
    with _flare(fake, config=_auto_validate_config()):
        trainer = _pl_trainer(callbacks=[AddWeights()])
        lightning_patch(trainer, sync_every_n_steps=2)
        with pytest.raises(RuntimeError, match="metrics-only"):
            trainer.fit(RecordingNet(), datamodule=_DataModule())

    assert fake.steps() == [2]
    assert fake.is_evaluate()


def test_post_fit_evaluation_uses_recipe_setting_when_repatched():
    fake = _FakeFlare(_train_tasks(1) + [("evaluate", _round_model(9))])
    with _flare(fake, config=_auto_validate_config()):
        trainer = _pl_trainer()
        lightning_patch(trainer, sync_every_n_steps=2)
        lightning_patch(trainer, sync_every_n_steps=2)
        trainer.fit(RecordingNet(), datamodule=_DataModule())

    assert len(fake.sent) == 2
    assert fake.sent[1].metrics and fake.sent[1].params is None


def test_post_fit_evaluation_does_not_score_old_weights_for_an_empty_payload():
    fake = _FakeFlare(_train_tasks(1) + [("evaluate", _round_model(7)), ("evaluate", FLModel(params={}))])
    with _flare(fake, config=_auto_validate_config()):
        trainer = _pl_trainer()
        lightning_patch(trainer, sync_every_n_steps=2)
        with pytest.raises(RuntimeError, match="requires model parameters"):
            trainer.fit(RecordingNet(), datamodule=_DataModule())

    assert len(fake.sent) == 2
    assert fake.sent[1].params is None and fake.sent[1].metrics
    assert fake.is_evaluate()


@pytest.mark.parametrize("mode", ["scorer", "native", "manual"])
def test_evaluation_rejects_weights_removed_by_receive_hook(mode):
    loaded = []

    class Filter(pl.Callback):
        def on_fl_receive(self, trainer, pl_module, fl_model):
            if fl_model.current_round == 9:
                fl_model.params.clear()

        def on_fl_model_loaded(self, trainer, pl_module, fl_model):
            loaded.append(fl_model.current_round)

    class Net(RecordingNet):
        def validation_step(self, batch, batch_idx):
            self.log("score", self.fc.weight[0, 0], batch_size=1)

    module = Net()
    if mode == "scorer":
        module.compute_metrics = lambda batch: {"score": module.fc.weight[0, 0]}
    fake = _FakeFlare(_train_tasks(1) + [("evaluate", _round_model(r)) for r in (7, 9)])
    with _flare(fake, config={} if mode == "manual" else _auto_validate_config()):
        trainer = _pl_trainer(callbacks=[Filter()])
        lightning_patch(trainer, sync_every_n_steps=2)
        with pytest.raises(RuntimeError, match="on_fl_receive"):
            trainer.fit(module, _loader(4), _loader(2))
            if mode == "manual":
                trainer.validate(module, dataloaders=_loader(2), verbose=False)
                trainer.validate(module, dataloaders=_loader(2), verbose=False)

    assert loaded == [0, 7]
    assert len(fake.sent) == 2 and fake.sent[1].metrics == {"score": 7.0}
    assert fake.is_evaluate()


@pytest.mark.parametrize("sync", [None, 2])
def test_explicit_validation_rejects_filtered_training_model(sync):
    class Filter(pl.Callback):
        def on_fl_receive(self, trainer, pl_module, fl_model):
            fl_model.params.clear()

    fake = _FakeFlare(_train_tasks(1))
    with _flare(fake):
        trainer = _pl_trainer(callbacks=[Filter()])
        lightning_patch(trainer, sync_every_n_steps=sync)
        with pytest.raises(RuntimeError, match="on_fl_receive"):
            trainer.validate(RecordingNet(), dataloaders=_loader(2), verbose=False)
    assert not fake.sent and trainer.fit.callback.metrics is None


def test_post_fit_scoring_loads_final_weights_into_compiled_lightning_module():
    if not torch._dynamo.is_dynamo_supported():
        pytest.skip("torch.compile is unavailable for this Python version")

    class Net(TinyLightningNet):
        def compute_metrics(self, batch):
            return {"score": self.fc.weight[0, 0]}

    module = Net()
    compiled = torch.compile(module, backend="eager")
    fake = _FakeFlare(_train_tasks(1) + [("evaluate", _round_model(7))])
    with _flare(fake, config=_auto_validate_config()):
        trainer = _pl_trainer()
        lightning_patch(trainer, sync_every_n_steps=2, eval_dataloader=_loader(2))
        trainer.fit(compiled, _loader(4))

    assert trainer.lightning_module is module
    assert trainer.global_step == 2
    assert [m.metrics for m in fake.sent] == [{"score": 0.0}, {"score": 7.0}]
    assert fake.sent[-1].params is None


def test_post_fit_evaluation_does_not_run_when_training_teardown_fails():
    class Net(RecordingNet):
        def teardown(self, stage):
            if stage == "fit":
                raise RuntimeError("fit teardown failed")

    fake = _FakeFlare(_train_tasks(1) + [("evaluate", _round_model(9))])
    with _flare(fake, config=_auto_validate_config()):
        trainer = _pl_trainer()
        lightning_patch(trainer, sync_every_n_steps=2)
        with pytest.raises(RuntimeError, match="fit teardown failed"):
            trainer.fit(Net(), datamodule=_DataModule())

    assert fake.steps() == [2]
    assert fake.is_evaluate()


def test_post_fit_evaluation_requires_step_sync_and_persistent_ranks():
    with _flare(_FakeFlare([]), config=_auto_validate_config()):
        with pytest.raises(ValueError, match="sync_every_n_steps"):
            lightning_patch(_pl_trainer())
        with pytest.raises(ValueError, match="DDP"):
            lightning_patch(_pl_trainer(strategy="ddp_spawn", devices=2), sync_every_n_steps=2)


def test_step_sync_does_not_receive_after_validation_stops_training():
    events = []
    module = RecordingNet()
    fake = _FakeFlare(_train_tasks(3), events=events)
    early_stopping = EarlyStopping(monitor="val_loss", stopping_threshold=1e9, check_on_train_epoch_end=False)

    trainer = _fit_validating_every_sync(fake, module, 8, callbacks=[ValidationEvents(events), early_stopping])

    assert events == ["receive", "send", "val"]
    assert trainer.global_step == len(module.seen) == 2
    assert fake.steps() == [2]


class FailingValidationNet(RecordingNet):
    def validation_step(self, batch, batch_idx):
        raise RuntimeError("validation failed")


def test_step_sync_raises_a_validation_error_before_the_receive():
    fake = _FakeFlare(_train_tasks(3))

    with _flare(fake):
        module = FailingValidationNet()
        trainer = _pl_trainer(max_epochs=2, max_steps=7, min_epochs=1, min_steps=3, val_check_interval=2)
        limits = _trainer_limits(trainer)
        lightning_patch(trainer, sync_every_n_steps=2)
        with pytest.raises(RuntimeError, match="validation failed"):
            trainer.fit(module, train_dataloaders=_loader(8), val_dataloaders=_loader(2))

    assert fake.events == ["receive", "send"]
    assert trainer.global_step == len(module.seen) == 2
    assert _trainer_limits(trainer) == limits


@pytest.mark.parametrize("val_check_interval", [2, 3, None], ids=["val-after-sync", "val-elsewhere", "no-val"])
def test_step_sync_stops_a_bounded_scheduler_sized_for_the_server_rounds(val_check_interval):
    num_rounds = 3
    module = OneCycleNet(total_steps=num_rounds * 2)
    fake = _FakeFlare(_train_tasks(num_rounds) + [("evaluate", _round_model(9))])

    with _flare(fake):
        trainer = _pl_trainer(max_epochs=1, val_check_interval=val_check_interval)
        lightning_patch(trainer, sync_every_n_steps=2)
        trainer.fit(module, train_dataloaders=_loader(8), val_dataloaders=_loader(2) if val_check_interval else None)
        while fake.receive() is not None and fake.is_evaluate():
            trainer.validate(module, dataloaders=_loader(2))

    assert trainer.global_step == len(module.seen) == num_rounds * 2
    assert trainer.lr_scheduler_configs[0].scheduler.last_epoch == num_rounds * 2
    assert fake.sent[-1].metrics is not None


@pytest.mark.parametrize("with_scaffold", [False, True])
def test_step_sync_stops_training_when_the_server_finishes_first(with_scaffold):
    module = RecordingNet()
    meta = {AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL: _zero_controls(module)} if with_scaffold else None
    fake = _FakeFlare(_train_tasks(2, meta=meta))

    trainer = _fit_with_step_sync(fake, module, _loader(8), sync_every_n_steps=2, max_epochs=1)

    assert fake.steps() == [2, 2]
    assert fake.events[-1] == "receive:none"
    assert trainer.global_step == 4
    assert trainer.lr_scheduler_configs[0].scheduler.last_epoch == 4


def test_step_sync_trains_nothing_when_the_server_has_no_task():
    fake = _FakeFlare([])

    trainer = _fit_with_step_sync(fake, RecordingNet(), _loader(4), sync_every_n_steps=2, max_epochs=1)

    assert fake.events == ["receive:none"]
    assert trainer.global_step == 0
    assert fake.sent == []


def test_step_sync_leaves_a_mid_fit_evaluate_task_for_a_later_validate():
    module = RecordingNet()
    evaluate_model = _round_model(9)
    fake = _FakeFlare(_train_tasks(2) + [("evaluate", evaluate_model)])

    with _flare(fake):
        trainer = _pl_trainer(max_epochs=1)
        lightning_patch(trainer, sync_every_n_steps=2)
        trainer.fit(module, train_dataloaders=_loader(8))
        assert trainer.global_step == 4
        assert all(not torch.equal(record.weight, torch.full((2, 2), 9.0)) for record in module.seen)
        trainer.validate(module, dataloaders=_loader(2))

    assert len(fake.received) == 3
    assert [model.meta[MetaKey.NUM_STEPS_CURRENT_ROUND] for model in fake.sent[:2]] == [2, 2]
    assert fake.sent[2].params is None
    assert fake.sent[2].metrics["val_loss"] >= 0.0
    assert torch.equal(module.fc.weight.detach(), torch.full((2, 2), 9.0))


def test_step_sync_runs_scaffold_and_fedprox_per_sync():
    module = RecordingNet()
    meta = {AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL: _zero_controls(module), AlgorithmConstants.FEDPROX_MU: 0.2}
    fake = _FakeFlare([("train", _round_model(r, meta=dict(meta))) for r in range(2)])

    _fit_with_step_sync(fake, module, _loader(4), sync_every_n_steps=2, max_epochs=1)

    assert fake.steps() == [2, 2]
    assert all(AlgorithmConstants.SCAFFOLD_CTRL_DIFF in model.meta for model in fake.sent)


def test_step_sync_sends_a_copy_that_later_training_does_not_change():
    module = RecordingNet()
    fake = _FakeFlare(_train_tasks(10))

    _fit_with_step_sync(fake, module, _loader(4), sync_every_n_steps=2, max_epochs=1)

    first_sent = fake.sent[0].params["fc.weight"]
    assert torch.equal(first_sent, fake.sent_snapshots[0]["fc.weight"])
    assert not torch.equal(first_sent, module.fc.weight.detach().cpu())


def test_step_sync_does_not_install_restore_state():
    with _flare(_FakeFlare([])):
        trainer = _pl_trainer(max_epochs=1)
        lightning_patch(trainer, sync_every_n_steps=2)

    assert not any(isinstance(cb, RestoreState) for cb in trainer.callbacks)


@pytest.mark.parametrize("invalid", [0, -1, True, 1.5, "2"])
def test_patch_rejects_invalid_sync_every_n_steps(invalid):
    with _flare(_FakeFlare([])):
        trainer = _pl_trainer(max_epochs=1)
        with pytest.raises(ValueError, match="sync_every_n_steps"):
            lightning_patch(trainer, sync_every_n_steps=invalid)


def _round_scoring_config(auto=False):
    return {ConfigKey.TASK_EXCHANGE: {ConfigKey.TRAIN_WITH_EVAL: True, ConfigKey.AUTO_VALIDATE: auto}}


@pytest.mark.parametrize("auto", [False, True])
def test_step_sync_scores_incoming_weights_without_lightning_validation(auto):
    class Net(_TrainOnlyNet):
        def compute_metrics(self, batch):
            x, y = batch
            assert not self.training and not torch.is_grad_enabled()
            calls.append((self.global_step, x[:, 0].tolist()))
            return {"accuracy": (self.fc(x).argmax(1) == y).float().mean()}

    calls = []
    module = Net()
    tasks = _train_tasks(2) + [("evaluate", _round_model(2)), ("evaluate", _round_model(3))]
    for idx in (1, 3):
        tasks[idx][1].params["fc.weight"] = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    fake = _FakeFlare(tasks)
    with _flare(fake, config=_auto_validate_config() if auto else _round_scoring_config()):
        trainer = _pl_trainer(limit_val_batches=0)
        lightning_patch(trainer, sync_every_n_steps=2)
        validation = TensorDataset(
            torch.arange(3, dtype=torch.float32).unsqueeze(1).repeat(1, 2), torch.tensor([0, 1, 1])
        )
        trainer.fit(module, _loader(6), DataLoader(validation, batch_size=2))

    assert [s.sample for s in module.seen] == list(range(4))
    assert [m.params is not None for m in fake.sent] == [True, True] + ([False, False] if auto else [])
    assert [m.metrics["accuracy"] for m in fake.sent] == pytest.approx([1 / 3, 1.0] * (2 if auto else 1))
    assert [m.meta[MetaKey.NUM_STEPS_CURRENT_ROUND] for m in fake.sent[:2]] == [2, 2]
    assert calls == [(step, batch) for step in ([0, 2, 4, 4] if auto else [0, 2]) for batch in ([0.0, 1.0], [2.0])]
    assert fake.is_evaluate() == (not auto)
    assert trainer.global_step == 4


@pytest.mark.parametrize("task", ["train", "evaluate"])
@pytest.mark.parametrize("sequence_targets", [False, True])
def test_global_scoring_rejects_ambiguous_sequence_first_batches(task, sequence_targets):
    class Net(_TrainOnlyNet):
        def compute_metrics(self, batch):
            predictions, labels = batch
            return {"accuracy": (predictions == labels).float().mean()}

    def collate(samples):
        labels = torch.tensor(samples)
        predictions = torch.zeros(2, len(labels))
        return predictions, labels.expand_as(predictions) if sequence_targets else labels

    fake = _FakeFlare([(task, _round_model(0))])
    validation = DataLoader([0, 0, 1], batch_size=2, collate_fn=collate)
    with _flare(fake, config=_auto_validate_config()):
        trainer = _pl_trainer()
        lightning_patch(trainer, sync_every_n_steps=2, eval_dataloader=validation)
        with pytest.raises(ValueError, match="batch size.*evaluator"):
            trainer.fit(Net(), _loader(4))
    assert not fake.sent and trainer.global_step == 0


def test_global_scoring_rejects_unverifiable_sample_count_for_custom_collation():
    class Net(_TrainOnlyNet):
        def compute_metrics(self, batch):
            return {"score": batch.mean()}

    class Stream(torch.utils.data.IterableDataset):
        def __iter__(self):
            yield from [0, 0, 1]

    loader = DataLoader(Stream(), batch_size=2, collate_fn=lambda items: torch.ones(4, len(items)))
    fake = _FakeFlare(_train_tasks(1))
    with _flare(fake, config=_auto_validate_config()):
        trainer = _pl_trainer()
        lightning_patch(trainer, sync_every_n_steps=2, eval_dataloader=loader)
        with pytest.raises(ValueError, match="batch size.*evaluator"):
            trainer.fit(Net(), _loader(4))
    assert not fake.sent and trainer.global_step == 0


def test_sequence_first_full_dataset_evaluator_counts_samples_for_both_replies():
    def evaluate(model, loader):
        correct = total = 0
        for predictions, labels in loader:
            correct += (predictions[0] == labels).sum().item()
            total += len(labels)
        return {"accuracy": correct / total}

    validation = DataLoader([0, 0, 1], batch_size=2, collate_fn=lambda y: (torch.zeros(2, len(y)), torch.tensor(y)))
    fake = _FakeFlare(_train_tasks(1) + [("evaluate", _round_model(7))])
    with _flare(fake, config=_auto_validate_config()):
        trainer = _pl_trainer()
        lightning_patch(trainer, sync_every_n_steps=2, eval_dataloader=validation, evaluator=evaluate)
        trainer.fit(_TrainOnlyNet(), _loader(4))

    assert [m.metrics["accuracy"] for m in fake.sent] == pytest.approx([2 / 3, 2 / 3])


def test_step_sync_requires_scorer_and_validation_data_before_receiving():
    class Model(_TrainOnlyNet):
        def compute_metrics(self, batch):
            return {"accuracy": 1.0}

    for model, loader, error in [(RecordingNet(), _loader(2), "compute_metrics"), (Model(), None, "validation data")]:
        fake = _FakeFlare(_train_tasks(1))
        with _flare(fake, config=_round_scoring_config()):
            trainer = _pl_trainer()
            lightning_patch(trainer, sync_every_n_steps=2)
            with pytest.raises(ValueError, match=error):
                trainer.fit(model, _loader(4), loader)
        assert not fake.received and not fake.sent and trainer.global_step == 0


@pytest.mark.parametrize("owner", ["datamodule", "module"])
@pytest.mark.parametrize("fail", [False, True])
def test_pending_scores_reopen_data_closed_by_fit_teardown(tmp_path, owner, fail):
    path = tmp_path / "values.txt"
    path.write_text("12")
    stages = []

    class FileValidation:
        def setup(self, stage):
            stages.append(("setup", stage))
            self.source = path.open()

        def val_dataloader(self):
            source = self.source

            class Values:
                def __len__(self):
                    return 2

                def __getitem__(self, index):
                    source.seek(index)
                    return torch.tensor(float(source.read(1)))

            return DataLoader(Values(), batch_size=2)

        def teardown(self, stage):
            self.source.close()
            stages.append(("teardown", stage))

    class Net(_TrainOnlyNet):
        def compute_metrics(self, batch):
            if fail and self.fc.weight[0, 0] == 7:
                raise RuntimeError("scoring failed")
            return {"score": self.fc.weight[0, 0] + batch.mean()}

    class FileData(FileValidation, _DataModule):
        pass

    class FileNet(FileValidation, Net):
        pass

    model = FileNet() if owner == "module" else Net()
    data = _loader(4) if owner == "module" else FileData()
    fake = _FakeFlare(_train_tasks(1) + [("evaluate", _round_model(i)) for i in (7, 8)])
    with _flare(fake, config=_auto_validate_config()):
        trainer = _pl_trainer()
        lightning_patch(trainer, sync_every_n_steps=2)
        if fail:
            with pytest.raises(RuntimeError, match="scoring failed"):
                trainer.fit(model, data)
        else:
            trainer.fit(model, data)
    expected = [1.5] if fail else [1.5, 8.5, 9.5]
    assert [m.metrics["score"] for m in fake.sent] == expected
    provider = model if owner == "module" else data
    assert provider.source.closed
    assert stages == [("setup", "fit"), ("teardown", "fit")] + [
        ("setup", "validate"),
        ("teardown", "validate"),
    ] * (1 if fail else 2)


@pytest.mark.parametrize("loader_arg", ["fit", "patch"])
@pytest.mark.parametrize("scoring", ["compute_metrics", "evaluator"])
def test_explicit_validation_loader_stays_independent_of_module_lifecycle(loader_arg, scoring):
    class Net(_TrainOnlyNet):
        def setup(self, stage):
            assert stage == "fit"

        def val_dataloader(self):
            raise AssertionError("The caller supplied an independent loader")

        def teardown(self, stage):
            assert stage == "fit"

    class BatchNet(Net):
        def compute_metrics(self, batch):
            return {"score": self.fc.weight[0, 0] + batch[0][:, 0].mean()}

    def evaluate(model, batches):
        return {"score": model.fc.weight[0, 0] + sum(len(y) for _, y in batches)}

    fake = _FakeFlare(_train_tasks(1) + [("evaluate", _round_model(7))])
    with _flare(fake, config=_auto_validate_config()):
        trainer = _pl_trainer()
        validation = _loader(3)
        lightning_patch(
            trainer,
            sync_every_n_steps=2,
            evaluator=evaluate if scoring == "evaluator" else None,
            eval_dataloader=validation if loader_arg == "patch" else None,
        )
        model = BatchNet() if scoring == "compute_metrics" else Net()
        trainer.fit(model, _loader(4), val_dataloaders=validation if loader_arg == "fit" else None)
    expected = [1.0, 8.0] if scoring == "compute_metrics" else [3.0, 10.0]
    assert [m.metrics["score"] for m in fake.sent] == expected


def test_decorated_scorer_for_datamodule_leaves_local_metrics_and_rng_alone():
    import nvflare.client.lightning as flare

    class Net(RecordingNet):
        @flare.compute_metrics
        def score_batch(self, batch):
            torch.rand(5)
            return {"score": self.fc.weight[0, 0]}

        def validation_step(self, batch, batch_idx):
            self.log("score", -5.0, batch_size=1)

    results = []
    for enabled in [False, True]:
        torch.manual_seed(7)
        model = Net()
        fake = _FakeFlare(_train_tasks(2) + [("evaluate", _round_model(9))])
        with _flare(fake, config=_auto_validate_config() if enabled else {}):
            trainer = _pl_trainer(val_check_interval=2)
            lightning_patch(trainer, sync_every_n_steps=2)
            trainer.fit(model, _DataModule())
        assert trainer.callback_metrics["score"].item() == -5
        results.append((torch.rand(3), fake.sent_snapshots[:2]))
    assert torch.equal(results[0][0], results[1][0])
    for a, b in zip(results[0][1], results[1][1]):
        assert all(torch.equal(a[k], b[k]) for k in a)
    assert [m.metrics for m in fake.sent] == [{"score": 0.0}, {"score": 1.0}, {"score": 9.0}]


@pytest.mark.parametrize("sync", [None, 2])
@pytest.mark.parametrize("prefetch", [True, False])
def test_explicit_evaluator_owns_federated_scores_in_both_modes(sync, prefetch):
    class Model(RecordingNet):
        def compute_metrics(self, batch):
            raise AssertionError("explicit evaluator takes precedence")

        def validation_step(self, batch, batch_idx):
            self.log("score", -99.0, batch_size=1)

    calls = []

    def evaluate(model, loader):
        assert not model.training and not torch.is_grad_enabled()
        count = 0
        for x, y in loader:
            assert x.dtype == model.fc.weight.dtype == torch.float64
            count += len(model.fc(x))
        calls.append(count)
        return {"score": model.fc.weight[0, 0]}

    module = Model()
    fake = _FakeFlare(_train_tasks(2) + [("evaluate", _round_model(9))])
    with _flare(fake, config=_auto_validate_config() if sync else {}):
        trainer = _pl_trainer(precision="64-true", max_epochs=1)
        lightning_patch(trainer, sync_every_n_steps=sync, evaluator=evaluate, eval_dataloader=_loader(3))
        for _ in range(1 if sync else 2):
            if prefetch:
                trainer.validate(module, dataloaders=_loader(2), verbose=False)
            trainer.fit(module, _loader(6 if sync else 2), _loader(2))
        if sync is None:
            trainer.validate(module, dataloaders=_loader(2), verbose=False)
    assert [m.metrics for m in fake.sent] == [{"score": 0.0}, {"score": 1.0}, {"score": 9.0}]
    assert calls == [3, 3, 3]


@pytest.mark.parametrize("bad_model", [False, True])
def test_explicit_validation_rejects_missing_weights_and_conflicting_hooks(bad_model):
    class Replace(pl.Callback):
        def on_fl_before_send(self, trainer, pl_module, fl_model):
            fl_model.metrics["score"] = -1.0

    def evaluate(model, loader):
        return {"score": sum(len(y) for _, y in loader)}

    fake = _FakeFlare([("evaluate", FLModel(params={}) if bad_model else _round_model(9))])
    with _flare(fake):
        trainer = _pl_trainer(callbacks=[Replace()])
        lightning_patch(trainer, evaluator=evaluate)
        with pytest.raises((ValueError, RuntimeError), match="model parameters" if bad_model else "on_fl_before_send"):
            trainer.validate(RecordingNet(), dataloaders=_loader(2), verbose=False)
    assert not fake.sent


@pytest.mark.parametrize("case", ["empty_input", "empty_data", "bad_metrics", "hook_conflict"])
def test_global_scores_cannot_be_stale_or_overwritten(case):
    class Net(_TrainOnlyNet):
        def compute_metrics(self, batch):
            if case == "bad_metrics":
                return {"score": float("nan")}
            return {"score": self.fc.weight[0, 0]}

    class Replace(pl.Callback):
        def on_fl_before_send(self, trainer, pl_module, fl_model):
            if case == "hook_conflict":
                fl_model.metrics["score"] = -1.0

    errors = {
        "empty_input": "incoming model parameters",
        "empty_data": "no validation samples",
        "bad_metrics": "finite scalar",
        "hook_conflict": "on_fl_before_send",
    }
    fake = _FakeFlare(_train_tasks(1) + [("train", FLModel(params={}))])
    with _flare(fake, config=_auto_validate_config()):
        trainer = _pl_trainer(callbacks=[Replace()])
        lightning_patch(trainer, sync_every_n_steps=2, eval_dataloader=_loader(0 if case == "empty_data" else 2))
        with pytest.raises(ValueError, match=errors[case]):
            trainer.fit(Net(), _loader(6))
    assert len(fake.sent) == int(case == "empty_input")
    assert trainer.global_step == (2 if case in ("empty_input", "hook_conflict") else 0)


def test_no_score_from_a_cancelled_round_survives_the_next_fit():
    class Net(_TrainOnlyNet):
        def compute_metrics(self, batch):
            return {"score": self.fc.weight[0, 0]}

    fake = _FakeFlare([("train", _round_model(7)), ("train", _round_model(9))])
    stop = StopAtBatch(0)
    with _flare(fake, config=_auto_validate_config()):
        trainer = _pl_trainer(callbacks=[stop], accumulate_grad_batches=2)
        lightning_patch(trainer, sync_every_n_steps=2, eval_dataloader=_loader(2))
        module = Net()
        trainer.fit(module, _loader(4))
        assert not fake.sent and trainer.global_step == 0
        assert trainer.fit.callback.metrics is None
        fake.clear()
        trainer.callbacks.remove(stop)
        trainer.fit(module, _loader(4))
    assert [m.metrics for m in fake.sent] == [{"score": 9.0}]


def test_step_sync_uses_dedicated_data_without_consuming_local_validation():
    class Dataset(torch.utils.data.Dataset):
        def __init__(self):
            self.calls = 0

        def __len__(self):
            return 2

        def __getitem__(self, i):
            self.calls += 1
            return torch.tensor([float(self.calls), 0.0]), i

    class Net(RecordingNet):
        def compute_metrics(self, batch):
            return {"global": batch[0][:, 0].mean()}

        def validation_step(self, batch, batch_idx):
            self.log("local", batch[0][:, 0].mean(), batch_size=1)

    local = Dataset()
    global_data = Dataset()
    fake = _FakeFlare(_train_tasks(2))
    with _flare(fake, config=_auto_validate_config()):
        trainer = _pl_trainer()
        lightning_patch(trainer, sync_every_n_steps=2, eval_dataloader=DataLoader(global_data))
        trainer.fit(Net(), _loader(4), DataLoader(local))
    assert trainer.callback_metrics["local"].item() == 1.5 and local.calls == 2
    assert [m.metrics for m in fake.sent] == [{"global": 1.5}, {"global": 3.5}]
    assert global_data.calls == 4


def test_identical_global_scores_with_explicit_lightning_validation_and_step_sync():
    from torchmetrics import MetricCollection
    from torchmetrics.classification import BinaryAccuracy

    class Net(RecordingNet):
        def __init__(self):
            super().__init__()
            self.local = MetricCollection({"accuracy": BinaryAccuracy()})

        def compute_metrics(self, batch):
            x, y = batch
            logits = self.fc(x)
            return {"accuracy": (logits.argmax(1) == y).float().mean(), "val_loss": F.cross_entropy(logits, y)}

        def validation_step(self, batch, batch_idx):
            x, y = batch
            logits = self.fc(x)
            self.local.update(logits.argmax(1), y)
            self.log_dict(self.local, on_step=False, on_epoch=True)
            self.log("val_loss", F.cross_entropy(logits, y), batch_size=len(y))

    results = []
    for sync in [None, 2]:
        model = Net()
        tasks = _train_tasks(2) + [("evaluate", _round_model(2))]
        tasks[1][1].params["fc.weight"] = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
        fake = _FakeFlare(tasks)
        validation = DataLoader(
            TensorDataset(torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]), torch.tensor([0, 1, 1])), batch_size=2
        )
        with _flare(fake, config=_auto_validate_config() if sync else {}):
            trainer = _pl_trainer(max_epochs=1)
            lightning_patch(trainer, sync_every_n_steps=sync)
            if sync:
                trainer.fit(model, _loader(4), validation)
            else:
                for _ in range(2):
                    trainer.validate(model, dataloaders=validation, verbose=False)
                    trainer.fit(model, _loader(2), validation)
                trainer.validate(model, dataloaders=validation, verbose=False)
        assert [m.metrics["accuracy"] for m in fake.sent] == pytest.approx([1 / 3, 1.0, 1 / 3])
        results.append([m.metrics["val_loss"] for m in fake.sent])
    assert results[0] == pytest.approx(results[1])


_ROUND_HOOKS = ["on_fl_receive", "on_fl_model_loaded", "on_fl_before_send"]


def test_hooks_run_in_callback_order_once_per_round_in_step_mode():
    events = []
    fake = _FakeFlare(_train_tasks(2))

    _fit_with_step_sync(
        fake,
        RecordingNet(),
        _loader(4),
        sync_every_n_steps=2,
        max_epochs=1,
        callbacks=[RecordingHooks("a", events), RecordingHooks("b", events)],
    )

    expected = []
    for round_idx in range(2):
        expected += [("a", "on_fl_receive", round_idx), ("b", "on_fl_receive", round_idx)]
        expected += [("a", "on_fl_model_loaded", round_idx), ("b", "on_fl_model_loaded", round_idx)]
        expected += [("a", "on_fl_before_send", False), ("b", "on_fl_before_send", False)]
    assert events == expected


def test_hooks_run_once_per_round_in_fit_per_round_mode():
    events = []
    module = RecordingNet()
    fake = _FakeFlare(_train_tasks(2))

    with _flare(fake):
        trainer = _pl_trainer(max_epochs=1, callbacks=[RecordingHooks("a", events)])
        lightning_patch(trainer)
        trainer.fit(module, train_dataloaders=_loader(4))
        trainer.fit(module, train_dataloaders=_loader(4))

    assert [event[1] for event in events] == _ROUND_HOOKS * 2
    assert [event[2] for event in events if event[1] == "on_fl_receive"] == [0, 1]


def test_before_send_hook_sees_metrics_only_model_for_evaluate_task():
    events = []
    fake = _FakeFlare([("evaluate", _round_model(0))])

    with _flare(fake):
        trainer = _pl_trainer(max_epochs=1, callbacks=[RecordingHooks("a", events)])
        lightning_patch(trainer)
        trainer.validate(RecordingNet(), datamodule=_DataModule())

    assert events == [("a", "on_fl_receive", 0), ("a", "on_fl_model_loaded", 0), ("a", "on_fl_before_send", True)]


def test_hooks_are_not_called_for_an_empty_receive():
    events = []
    fake = _FakeFlare(_train_tasks(1))

    _fit_with_step_sync(
        fake, RecordingNet(), _loader(8), sync_every_n_steps=2, max_epochs=1, callbacks=[RecordingHooks("a", events)]
    )

    assert [event[1] for event in events] == _ROUND_HOOKS


class EditingHooks(pl.Callback):
    def __init__(self):
        self.received_ema = []

    def on_fl_receive(self, trainer, pl_module, fl_model):
        self.received_ema.append(fl_model.meta.pop("ema"))
        fl_model.params["fc.weight"] = torch.full((2, 2), 7.0)

    def on_fl_before_send(self, trainer, pl_module, fl_model):
        if fl_model is not None:
            fl_model.meta["ema"] = torch.ones(1)


def test_hook_edits_change_what_is_loaded_and_sent():
    module = RecordingNet()
    hooks = EditingHooks()
    fake = _FakeFlare([("train", _round_model(r, meta={"ema": torch.full((1,), float(r))})) for r in range(2)])

    _fit_with_step_sync(fake, module, _loader(4), sync_every_n_steps=2, max_epochs=1, callbacks=[hooks])

    assert torch.equal(module.seen[0].weight, torch.full((2, 2), 7.0))
    assert torch.equal(module.seen[2].weight, torch.full((2, 2), 7.0))
    assert [ema.item() for ema in hooks.received_ema] == [0.0, 1.0]
    assert all(torch.equal(model.meta["ema"], torch.ones(1)) for model in fake.sent)


def test_hook_edits_do_not_change_the_received_model():
    fake = _FakeFlare([("train", _round_model(r, meta={"ema": torch.full((1,), float(r))})) for r in range(10)])

    _fit_with_step_sync(
        fake, RecordingNet(), _loader(4), sync_every_n_steps=2, max_epochs=1, callbacks=[EditingHooks()]
    )

    for round_idx, received in enumerate(fake.received):
        assert torch.equal(received.params["fc.weight"], torch.full((2, 2), float(round_idx)))
        assert "ema" in received.meta


def test_validate_before_step_sync_fit_runs_receive_hooks_once():
    events = []
    module = RecordingNet()
    hooks = EditingHooks()
    fake = _FakeFlare([("train", _round_model(r, meta={"ema": torch.full((1,), float(r))})) for r in range(2)])

    with _flare(fake):
        trainer = _pl_trainer(max_epochs=1, callbacks=[hooks, RecordingHooks("a", events)])
        lightning_patch(trainer, sync_every_n_steps=2)
        trainer.validate(module, dataloaders=_loader(2))
        trainer.fit(module, train_dataloaders=_loader(4))

    assert [event[2] for event in events if event[1] == "on_fl_receive"] == [0, 1]
    assert [ema.item() for ema in hooks.received_ema] == [0.0, 1.0]
    assert torch.equal(module.seen[0].weight, torch.full((2, 2), 7.0))


class InPlaceHooks(pl.Callback):
    def on_fl_receive(self, trainer, pl_module, fl_model):
        fl_model.params["fc.weight"].add_(5.0)


@pytest.mark.parametrize("transfer_type", ["DIFF", "FULL"])
def test_in_place_hook_edits_change_the_received_model_only_without_diff(transfer_type):
    module = RecordingNet()
    fake = _FakeFlare(_train_tasks(10))
    config = {ConfigKey.TASK_EXCHANGE: {ConfigKey.TRANSFER_TYPE: transfer_type}}

    with _flare(fake, config=config):
        trainer = _pl_trainer(max_epochs=1, callbacks=[InPlaceHooks()])
        lightning_patch(trainer, sync_every_n_steps=2)
        trainer.fit(module, train_dataloaders=_loader(4))

    shift = 0.0 if transfer_type == "DIFF" else 5.0
    for round_idx, received in enumerate(fake.received):
        assert torch.equal(received.params["fc.weight"], torch.full((2, 2), round_idx + shift))
    assert torch.equal(module.seen[0].weight, torch.full((2, 2), 5.0))


class NestedMetaHooks(pl.Callback):
    def on_fl_receive(self, trainer, pl_module, fl_model):
        fl_model.meta["ctrl"]["fc.weight"].mul_(0.0)


def test_in_place_hook_edits_of_nested_meta_do_not_change_the_received_model():
    tasks = [("train", _round_model(r, meta={"ctrl": {"fc.weight": torch.ones(2, 2)}})) for r in range(2)]
    fake = _FakeFlare(tasks)

    _fit_with_step_sync(
        fake, RecordingNet(), _loader(4), sync_every_n_steps=2, max_epochs=1, callbacks=[NestedMetaHooks()]
    )

    assert all(torch.equal(received.meta["ctrl"]["fc.weight"], torch.ones(2, 2)) for received in fake.received)


class ExtraStateNet(RecordingNet):
    def get_extra_state(self):
        return {"version": 1}

    def set_extra_state(self, state):
        self.extra_state = state


def test_step_sync_sends_non_tensor_extra_state():
    tasks = _train_tasks(2)
    for _, model in tasks:
        model.params["_extra_state"] = {"version": 1}
    fake = _FakeFlare(tasks)

    _fit_with_step_sync(fake, ExtraStateNet(), _loader(4), sync_every_n_steps=2, max_epochs=1)

    assert fake.steps() == [2, 2]
    assert all(model.params["_extra_state"] == {"version": 1} for model in fake.sent)


def test_patch_rejects_sync_every_n_steps_with_an_existing_fit_mode_callback():
    with _flare(_FakeFlare([])):
        trainer = _pl_trainer(max_epochs=1, callbacks=[FLCallback()])
        with pytest.raises(ValueError, match="sync_every_n_steps=2 conflicts with the FLCallback"):
            lightning_patch(trainer, sync_every_n_steps=2)


def test_patch_keeps_an_existing_step_sync_callback_with_the_same_n():
    with _flare(_FakeFlare([])):
        callback = _StepSyncFLCallback(2)
        trainer = _pl_trainer(max_epochs=1, callbacks=[callback])
        lightning_patch(trainer, sync_every_n_steps=2)
        lightning_patch(trainer)

    assert [cb for cb in trainer.callbacks if isinstance(cb, _FLCallbackBase)] == [callback]
    assert not any(isinstance(cb, RestoreState) for cb in trainer.callbacks)


def test_fl_callback_keeps_its_public_surface():
    assert list(inspect.signature(FLCallback.__init__).parameters) == [
        "self",
        "rank",
        "load_state_dict_strict",
        "update_fit_loop",
    ]
    for name in ("reset_state", "on_train_start", "on_train_end", "on_train_batch_end", "on_validation_start"):
        assert callable(getattr(FLCallback, name))
    assert issubclass(FLCallback, _FLCallbackBase)
    assert not issubclass(_StepSyncFLCallback, FLCallback)


def test_fl_callback_next_round_budget_uses_global_step_after_early_stop_and_zero_steps():
    callback = _make_callback()
    callback.current_round = 0

    trainer = SimpleNamespace(
        max_epochs=1,
        max_steps=5,
        current_epoch=0,
        global_step=2,
        estimated_stepping_batches=5,
        num_sanity_val_steps=2,
        fit_loop=SimpleNamespace(
            max_epochs=1,
            epoch_loop=SimpleNamespace(max_steps=5),
        ),
    )

    with patch("nvflare.app_opt.lightning.api.clear"):
        callback.reset_state(trainer)
        assert callback.max_steps_per_round == 5
        assert callback.total_local_steps == 2
        assert trainer.fit_loop.epoch_loop.max_steps == 7

        # Simulate a subsequent 0-step round (global_step stays at 2): budget must stay at 7.
        callback.current_round = 1
        callback.reset_state(trainer)
        assert callback.total_local_steps == 2
        assert trainer.fit_loop.epoch_loop.max_steps == 7


def test_fl_callback_next_round_budget_zero_steps_first_round():
    callback = _make_callback()
    callback.current_round = 0

    trainer = SimpleNamespace(
        max_epochs=1,
        max_steps=5,
        current_epoch=0,
        global_step=0,
        estimated_stepping_batches=5,
        num_sanity_val_steps=2,
        fit_loop=SimpleNamespace(
            max_epochs=1,
            epoch_loop=SimpleNamespace(max_steps=5),
        ),
    )

    with patch("nvflare.app_opt.lightning.api.clear"):
        callback.reset_state(trainer)
        assert callback.max_steps_per_round == 5
        assert callback.total_local_steps == 0
        assert trainer.fit_loop.epoch_loop.max_steps == 5


def test_fl_callback_fit_per_round_early_stop_caps_next_round_steps():
    class _StopAfterTwoSteps(pl.Callback):
        def __init__(self):
            self.stopped = False

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if not self.stopped and trainer.global_step >= 2:
                trainer.should_stop = True
                self.stopped = True

    tasks = _train_tasks(2)
    fake = _FakeFlare(tasks)
    net = RecordingNet()
    loader = _loader(6)

    with _flare(fake):
        trainer = _pl_trainer(max_steps=4, callbacks=[_StopAfterTwoSteps()])
        lightning_patch(trainer)
        for _ in range(2):
            trainer.fit(net, train_dataloaders=loader)

    # Round 0 stops after 2 steps; round 1 has budget 2 + 4 = 6 so executes at most 4 steps.
    assert fake.steps() == [2, 4]
    assert trainer.global_step == 6


def test_step_sync_global_model_eval_hook_pattern():
    import nvflare.client as flare

    val_loader = _loader(4)

    def _expected_loss(fl_model):
        net = RecordingNet()
        net.load_state_dict(fl_model.params)
        net.eval()
        total_loss, total = 0.0, 0
        with torch.no_grad():
            for x, y in val_loader:
                loss = torch.nn.functional.cross_entropy(net.fc(x), y, reduction="sum")
                total_loss += loss.item()
                total += y.size(0)
        return total_loss / total

    class GlobalModelEval(pl.Callback):
        def __init__(self, loader):
            self.val_loader = loader
            self._metrics = None
            self.seen_at_eval = []
            self.mode_history = []

        def on_fl_model_loaded(self, trainer, pl_module, fl_model):
            self._metrics = None
            if trainer.global_rank != 0 or not flare.is_train():
                return
            self.seen_at_eval.append(len(pl_module.seen))
            training_modes = {m: m.training for m in pl_module.modules()}
            pl_module.eval()
            try:
                with torch.no_grad(), torch.random.fork_rng(devices=[]):
                    _ = torch.rand(4)
                    self.mode_history.append((training_modes[pl_module], pl_module.training))
                    total_loss, total = 0.0, 0
                    for x, y in self.val_loader:
                        x, y = x.to(pl_module.device), y.to(pl_module.device)
                        loss = torch.nn.functional.cross_entropy(pl_module.fc(x), y, reduction="sum")
                        total_loss += loss.item()
                        total += y.size(0)
                self._metrics = {"val_loss": total_loss / total} if total else None
            finally:
                for m, mode in training_modes.items():
                    m.training = mode
                self.mode_history.append((pl_module.training, pl_module.frozen.training))

        def on_fl_before_send(self, trainer, pl_module, fl_model):
            if fl_model is not None and self._metrics is not None:
                fl_model.metrics = self._metrics
                self._metrics = None

    tasks = _train_tasks(2)
    tasks[1][1].params["fc.bias"] = torch.tensor([0.0, 2.0])
    fake = _FakeFlare(tasks)
    net = RecordingNet()
    net.frozen = torch.nn.Dropout(0.5)
    net.frozen.eval()
    eval_cb = GlobalModelEval(_loader(4))
    with patch("nvflare.client.is_train", new=fake.is_train):
        _fit_with_step_sync(fake, net, _loader(4), sync_every_n_steps=2, max_epochs=1, callbacks=[eval_cb])

    expected_losses = [_expected_loss(model) for _, model in tasks]
    assert expected_losses[0] != pytest.approx(expected_losses[1])
    assert eval_cb.seen_at_eval == [0, 2]
    assert eval_cb.mode_history == [(True, False), (True, False), (True, False), (True, False)]
    assert len(fake.sent) == 2
    assert [m.metrics["val_loss"] for m in fake.sent] == pytest.approx(expected_losses)
    assert all(m.params is not None for m in fake.sent)


def test_step_sync_global_model_eval_restores_shared_frozen_submodule_mode():
    import nvflare.client as flare

    class SharedFrozenNet(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.shared_bn = torch.nn.BatchNorm1d(2)
            self.branch_a = torch.nn.Sequential(torch.nn.Linear(2, 2), self.shared_bn)
            self.branch_b = torch.nn.Sequential(torch.nn.Linear(2, 2), self.shared_bn)

        def forward(self, x):
            return self.branch_a(x) + self.branch_b(x)

    class GlobalModelEval(pl.Callback):
        def __init__(self, loader):
            self.val_loader = loader
            self._metrics = None

        def on_fl_model_loaded(self, trainer, pl_module, fl_model):
            self._metrics = None
            if trainer.global_rank != 0 or not flare.is_train():
                return
            training_modes = {m: m.training for m in pl_module.modules()}
            pl_module.eval()
            try:
                with torch.no_grad():
                    total_loss, total = 0.0, 0
                    for x, y in self.val_loader:
                        loss = torch.nn.functional.cross_entropy(pl_module(x), y, reduction="sum")
                        total_loss += loss.item()
                        total += y.size(0)
                self._metrics = {"val_loss": total_loss / total} if total else None
            finally:
                for m, mode in training_modes.items():
                    m.training = mode

    net = SharedFrozenNet()
    net.shared_bn.eval()
    assert net.branch_a.training is True
    assert net.branch_b.training is True
    assert net.shared_bn.training is False

    expected_modes = {m: m.training for m in net.modules()}
    initial_running_mean = net.shared_bn.running_mean.clone()

    eval_cb = GlobalModelEval(_loader(2))
    trainer = _pl_trainer(max_epochs=1)
    with patch("nvflare.client.is_train", return_value=True):
        eval_cb.on_fl_model_loaded(trainer, net, None)

    assert {m: m.training for m in net.modules()} == expected_modes
    assert net.shared_bn.training is False

    _ = net(torch.randn(4, 2) + 5.0)
    assert torch.equal(net.shared_bn.running_mean, initial_running_mean)
