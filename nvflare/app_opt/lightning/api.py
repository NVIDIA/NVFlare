# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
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

import copy
import dataclasses
import logging
from contextlib import nullcontext
from typing import Callable, Dict, Optional

import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.strategies import DDPStrategy, SingleDeviceStrategy
from pytorch_lightning.trainer.states import TrainerFn
from torch import Tensor

from nvflare.app_common.abstract.fl_model import FLModel, MetaKey
from nvflare.app_opt.lightning.evaluation import GlobalEvaluator
from nvflare.app_opt.lightning.evaluation import evaluation_stage as _evaluation_stage
from nvflare.app_opt.pt.decomposers import TensorDecomposer
from nvflare.app_opt.pt.utils import inspect_model_params
from nvflare.client.api import (
    clear,
    get_config,
    get_context,
    init,
    is_evaluate,
    is_submit_model,
    is_train,
    receive,
    send,
    system_info,
)
from nvflare.client.config import ConfigKey, TransferType
from nvflare.fuel.utils import fobs

from .algorithm import _AlgorithmHandlerManager
from .callbacks import RestoreState
from .ddp import broadcast_ddp_weights, confirm_ddp_model, is_replicated_ddp, share_ddp_model

FL_META_KEY = "__fl_meta__"


def patch(
    trainer: pl.Trainer,
    restore_state: bool = True,
    load_state_dict_strict: bool = True,
    update_fit_loop: bool = True,
    sync_every_n_steps: Optional[int] = None,
    *,
    evaluator: Optional[Callable] = None,
    eval_dataloader=None,
):
    """Patches the PyTorch Lightning Trainer for usage with NVFlare.

    If Lightning skips training or an unbounded fit keeps yielding no batches,
    the patched ``fit()`` raises ``RuntimeError`` after Lightning finishes cleanup.
    An empty iterable gets one scheduled loader reload if configured.
    Check the training loader, ``limit_train_batches`` and the per-round
    training budget before retrying. If data ran out after any progress in this
    ``fit()``, restart from the last completed round with a fresh trainer and
    callback. In step sync this includes progress in earlier rounds of the same fit.

    Args:
        trainer: the PyTorch Lightning trainer.
        restore_state: whether to restore optimizer and learning rate scheduler states.
            Defaults to `True`. Task lifetime requires `False` and explicit native checkpoint
            restoration because the in-memory callback state cannot survive fresh workers.
        load_state_dict_strict: exposes `strict` argument of `torch.nn.Module.load_state_dict()`
            used to load the received model. Defaults to `True`.
            See https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.load_state_dict for details.
            NVFlare still validates incoming keys and shapes before calling ``load_state_dict()``.
            With ``True``, any incoming key that does not exist in the local Lightning
            module is rejected before loading. With ``False``, NVFlare warns and
            filters the payload down to matching keys, which is useful for partial
            model updates where the client only keeps part of the server keyspace.
        update_fit_loop: whether to increase `trainer.fit_loop.max_epochs` and `trainer.fit_loop.epoch_loop.max_steps` each FL round.
            Defaults to `True` which is suitable for most PyTorch Lightning applications.
        sync_every_n_steps: when set, one ``trainer.fit()`` spans all FL rounds instead of one ``fit()`` per round,
            and exchanges the model with the server every ``sync_every_n_steps`` optimizer steps. The
            receive, ``trainer.validate()``, ``trainer.fit()`` loop of fit-per-round mode becomes a single ``fit()``.
            Scheduled Lightning validation scores the site's local weights. With ``auto_validate=True``
            in the recipe, a module with ``compute_metrics(batch)`` also scores incoming global weights
            before each round. The model is sent at the end of the sync batch and the next
            one is received at the start of the next batch (or at epoch end), so validation and other callbacks
            in between run while the server aggregates. A shutdown or a pending evaluate task is therefore found
            only after that validation, and a validation that stops training or raises does so before the next
            receive. A site that stops on its own leaves without answering later rounds; a FedAvg job aborts once
            the server sends it a task again. The received model is loaded in place, so the optimizer, LR
            scheduler and data position carry over. The server's ``num_rounds`` decides how long training runs:
            the trainer's ``max_epochs``, ``max_steps``, ``min_epochs`` and ``min_steps`` are lifted, and ``fit()``
            ends when the server stops sending training tasks. An LR scheduler sized from the trainer's limits
            (``OneCycleLR``, cosine with ``T_max`` from ``estimated_stepping_batches``) must be sized for
            ``num_rounds * sync_every_n_steps`` instead; step-counting schedulers work unchanged. ``restore_state``
            and ``update_fit_loop`` have no effect in this mode.
            Defaults to `None` (one FL round per ``fit()``).

        evaluator: Optional full-dataset callable ``evaluator(model, dataloader)`` returning scalar metrics.
            Takes precedence over batch scoring. Runs on rank zero with a full loader.
        eval_dataloader: An independent validation DataLoader for global scoring. Otherwise uses the
            validation loader supplied to fit or a loader from the data module or model.

    Automatic validation:
        Set ``auto_validate=True`` in the PyTorch recipe to enable automatic step-sync evaluation.
        FLARE uses ``compute_metrics(batch)`` or a method marked with ``@flare.compute_metrics``
        before training on each global model and for standalone validation requests. Return a
        dictionary of batch means for batch-first tensors. FLARE weights them by sample count.
        Keep ``self.log()`` in ``validation_step()``. Logging inside ``compute_metrics()`` can
        overwrite ``trainer.callback_metrics`` with the last batch's value.
        For sequence-first inputs, use the full-dataset ``evaluator`` instead. No ``validation_step()``
        is required for this path. Without a scorer, only standalone requests are handled, using
        Lightning's ``trainer.validate()``. The server must request any final evaluation separately.
        Use a single device or standard DDP. The last evaluated weights stay loaded.

    Hooks:
        Any callback in ``trainer.callbacks`` may define ``on_fl_receive(trainer, pl_module, fl_model)``
        (before the received model is loaded), ``on_fl_model_loaded(trainer, pl_module, fl_model)`` and
        ``on_fl_before_send(trainer, pl_module, fl_model)``. They are called on every rank;
        ``on_fl_before_send`` gets ``None`` on ranks other than 0. Standard DDP broadcasts replicated
        weights in place unless a callback needs the full incoming model via ``on_fl_receive`` or
        ``on_fl_model_loaded``, or the module needs local state loading.

    SCAFFOLD:
        When the received model contains SCAFFOLD global controls, ``patch`` automatically
        applies ``PTScaffoldHelper`` around Lightning's optimizer steps and returns the
        required control difference. This supports automatic optimization with one optimizer
        and ``precision="32-true"`` or ``precision="bf16-mixed"``. Manual optimization and
        other precision modes are not supported by the patched path. Those clients must use
        an explicit receive/train/send loop and integrate ``PTScaffoldHelper`` directly.

    FedProx:
        When the received model contains a positive FedProx coefficient, ``patch`` automatically
        adds the exact proximal gradient to optimizer-owned trainable parameters. FedProx composes
        with automatic SCAFFOLD support. The proximal gradient is applied after gradient accumulation
        and AMP unscaling and before gradient clipping. Consequently, a loss logged from
        ``training_step`` excludes the injected proximal term even though optimization includes its
        exact gradient. Automatic FedProx has the same one-optimizer, automatic-optimization, and
        precision restrictions as automatic SCAFFOLD; closure-based LBFGS and sparse gradients are
        also unsupported.

    Example:

        Normal usage:

        .. code-block:: python

            trainer = Trainer(max_epochs=1)
            flare.patch(trainer)


        Advanced usage:

        If users want to pass additional information to FLARE server side via the lightning API,
        they will need to set the information inside the attributes called ``__fl_meta__`` in their LightningModule.

        .. code-block:: python

            class LitNet(LightningModule):
                def __init__(self):
                    super().__init__()
                    self.save_hyperparameters()
                    self.model = Net()
                    self.train_acc = Accuracy(task="multiclass", num_classes=NUM_CLASSES)
                    self.valid_acc = Accuracy(task="multiclass", num_classes=NUM_CLASSES)
                    self.__fl_meta__ = {"CUSTOM_VAR": "VALUE_OF_THE_VAR"}

    """
    if sync_every_n_steps is not None and (
        isinstance(sync_every_n_steps, bool) or not isinstance(sync_every_n_steps, int) or sync_every_n_steps < 1
    ):
        raise ValueError(f"sync_every_n_steps must be a positive int or None, got {sync_every_n_steps!r}")
    fobs.register(TensorDecomposer)
    callbacks = trainer.callbacks
    if isinstance(callbacks, Callback):
        callbacks = [callbacks]
    elif isinstance(callbacks, list):
        callbacks = list(callbacks)
    else:
        callbacks = []

    fl_callback = next((cb for cb in callbacks if isinstance(cb, _FLCallbackBase)), None)
    if fl_callback is None:
        if sync_every_n_steps is None:
            fl_callback = FLCallback(
                rank=trainer.global_rank, load_state_dict_strict=load_state_dict_strict, update_fit_loop=update_fit_loop
            )
        else:
            fl_callback = _StepSyncFLCallback(
                sync_every_n_steps, rank=trainer.global_rank, load_state_dict_strict=load_state_dict_strict
            )
        callbacks.append(fl_callback)
    elif sync_every_n_steps is not None and getattr(fl_callback, "sync_every_n_steps", None) != sync_every_n_steps:
        raise ValueError(
            f"sync_every_n_steps={sync_every_n_steps} conflicts with the {type(fl_callback).__name__} already on the "
            "trainer; remove it or let patch() create the callback."
        )
    step_mode = isinstance(fl_callback, _StepSyncFLCallback)
    fl_callback.evaluator = evaluator
    fl_callback.eval_dataloader = eval_dataloader
    if fl_callback.auto_validate:
        if not step_mode:
            raise ValueError("The recipe option auto_validate=True requires sync_every_n_steps in flare.patch()")
        # Spawn/fork workers exit when fit returns, taking the pending Client API task with them.
        strategy = trainer.strategy
        if not isinstance(strategy, SingleDeviceStrategy) and not (
            type(strategy) is DDPStrategy and getattr(strategy, "_start_method", None) == "popen"
        ):
            raise ValueError("auto_validate requires a single device or standard DDP (strategy='ddp')")

    # A caller can supply an existing callback without an active API context.
    # Patching remains valid before initialization; inspect only a live context.
    try:
        context = get_context()
    except RuntimeError:
        context = None
    if restore_state and not step_mode and context is not None and "task_checkpoint" in system_info(ctx=context):
        raise ValueError(
            "Lightning restore_state=True keeps optimizer and scheduler state only in memory and cannot "
            "restore it across task workers. Use job lifetime, or set restore_state=False and handle "
            "native checkpoint restoration explicitly."
        )

    if restore_state and not step_mode and not any(isinstance(cb, RestoreState) for cb in callbacks):
        callbacks.append(RestoreState())

    trainer.callbacks = callbacks
    if hasattr(trainer, "fit"):
        if not isinstance(trainer.fit, _CheckedFit):
            trainer.fit = _CheckedFit(trainer)
        trainer.fit.callback = fl_callback
    if evaluator is not None and hasattr(trainer, "validate"):
        if not isinstance(trainer.validate, _ValidateWithEvaluator):
            trainer.validate = _ValidateWithEvaluator(trainer.validate)
        trainer.validate.callback = fl_callback


class _ValidateWithEvaluator:
    """Keep the caller's full loader while Lightning shards its own validation pass."""

    def __init__(self, validate):
        self.__wrapped__ = validate
        self.callback = None

    def __call__(self, *args, **kwargs):
        loader = kwargs.get("dataloaders", args[1] if len(args) > 1 else None)
        self.callback.validate_loader = None if isinstance(loader, pl.LightningDataModule) else loader
        try:
            return self.__wrapped__(*args, **kwargs)
        finally:
            self.callback.validate_loader = None


class _CheckedFit:
    """Report skipped training and handle pending tasks after Lightning finishes teardown."""

    def __init__(self, trainer):
        self.trainer = trainer
        self.__wrapped__ = trainer.fit
        self.callback = None

    def __call__(self, *args, **kwargs):
        # Capture explicit loaders before Lightning can replace their sampler in DDP.
        self.callback.fit_val_loader = kwargs.get("val_dataloaders", args[2] if len(args) > 2 else None)
        try:
            self.trainer.state._nvflare_fit_error = None
            try:
                result = self.__wrapped__(*args, **kwargs)
            finally:
                error = vars(self.trainer.state).pop("_nvflare_fit_error", None)
            if error:
                raise RuntimeError(error)
            if isinstance(self.callback, _StepSyncFLCallback) and self.trainer.state.finished:
                self.callback._validate_after_fit(self.trainer, *args, **kwargs)
            return result
        finally:
            self.callback.fit_val_loader = None
            if self.callback.scorer is not None:
                self.callback.metrics = None
                self.callback.scorer = None


class _FLCallbackBase(Callback):
    """Receive, load and send logic shared by the fit-per-round and step-sync callbacks."""

    def __init__(self, rank: int = 0, load_state_dict_strict: bool = True):
        super().__init__()
        init(rank=str(rank))
        task_exchange = get_config().get(ConfigKey.TASK_EXCHANGE, {})
        self.auto_validate = task_exchange.get(ConfigKey.AUTO_VALIDATE, False)
        self.train_with_evaluation = task_exchange.get(ConfigKey.TRAIN_WITH_EVAL, False)
        self._warned_ddp_fallback = False
        self._ddp_plan = None
        self._clear_peer_cache = False
        self._diff_transfer = task_exchange.get(ConfigKey.TRANSFER_TYPE) == TransferType.DIFF
        self.current_round = None
        self.metrics = None
        self.rank = rank
        self._is_training = False
        self._is_evaluation = False
        self._defer_evaluation_reply = False
        self._is_submit_model = False
        self._load_state_dict_strict = load_state_dict_strict
        self._algorithm_handler_manager = _AlgorithmHandlerManager()
        self.evaluator = None
        self.eval_dataloader = None
        self.fit_val_loader = None
        self.validate_loader = None
        self.scorer = None
        self._pending_train_model = None
        self._fit_error = None
        self._restart_error = None
        self._trainer_limits = None
        self._held_lr_scheduler_configs = None
        self._empty_epoch = False
        self._consecutive_empty_epochs = 0
        self._start_epoch_progress = None
        self._fit_has_batches = False
        self._training_round_started = False
        self._round_start_global_step = None

        self.logger = logging.getLogger(self.__class__.__name__)

    def setup(self, trainer, pl_module, stage):
        if stage == TrainerFn.FITTING and self._restart_error:
            raise RuntimeError(self._restart_error)

    def on_fit_start(self, trainer, pl_module):
        # A fit spans one round by default, but can span many rounds in step sync.
        self._fit_has_batches = False
        self._consecutive_empty_epochs = 0
        # Only on_train_start confirms that Lightning entered the training loop.
        self._fit_error = (
            "Lightning skipped training before NVFlare could complete a round. "
            "Check that the training DataLoader yields batches and limit_train_batches is positive. "
            "In fit-per-round mode, check that max_steps and max_epochs allow another round."
        )

    def on_train_start(self, trainer, pl_module):
        self._fit_error = None
        # Lightning has now restored any checkpoint, but has not started the first epoch.
        self._start_epoch_progress = trainer.fit_loop.epoch_progress.state_dict()

    def on_fit_end(self, trainer, pl_module):
        if self._fit_error:
            if not hasattr(trainer.state, "_nvflare_fit_error"):
                # A directly installed FLCallback has no fit wrapper to report this later.
                raise RuntimeError(self._fit_error)
            trainer.state._nvflare_fit_error = self._fit_error

    def _save_trainer_limits(self, trainer):
        if self._trainer_limits is None:
            fit_loop = trainer.fit_loop
            self._trainer_limits = (
                fit_loop.max_epochs,
                fit_loop.epoch_loop.max_steps,
                fit_loop.min_epochs,
                fit_loop.epoch_loop.min_steps,
            )

    def _pause_lr_schedulers(self, trainer):
        if self._held_lr_scheduler_configs is None:
            # Keep schedulers visible to checkpoints while disabling Lightning's automatic steps.
            self._held_lr_scheduler_configs = trainer.strategy.lr_scheduler_configs
            trainer.strategy.lr_scheduler_configs = [
                dataclasses.replace(config, interval="never") for config in self._held_lr_scheduler_configs
            ]

    def _restore_lr_scheduler_configs(self, trainer):
        if self._held_lr_scheduler_configs is not None:
            trainer.strategy.lr_scheduler_configs = self._held_lr_scheduler_configs
            self._held_lr_scheduler_configs = None

    def _restore_fit_state(self, trainer):
        self._restore_lr_scheduler_configs(trainer)
        if self._consecutive_empty_epochs and self._fit_error and not self._restart_error:
            # A retry must use the same epoch for scheduler frequency and sampler seeding.
            trainer.fit_loop.epoch_progress.load_state_dict(self._start_epoch_progress)
        self._consecutive_empty_epochs = 0
        if self._trainer_limits is None:
            return
        fit_loop = trainer.fit_loop
        fit_loop.max_epochs, fit_loop.epoch_loop.max_steps, fit_loop.min_epochs, fit_loop.epoch_loop.min_steps = (
            self._trainer_limits
        )
        self._trainer_limits = None

    def reset_state(self, trainer):
        """Resets the state after a round has been sent."""
        self._clear_round_state()

    def _clear_round_state(self):
        self._ddp_plan = None
        self._clear_peer_cache = False
        self.metrics = None
        self._pending_train_model = None
        self._training_round_started = False
        self._round_start_global_step = None
        clear()

    def _configure_scorer(self, trainer, pl_module):
        loader = self.eval_dataloader if self.eval_dataloader is not None else self.fit_val_loader
        self.scorer = GlobalEvaluator.create(trainer, pl_module, self.evaluator, loader)

    def _start_round(self, trainer, pl_module, input_model):
        if self.scorer is not None:
            # A previous explicit Lightning validation may have populated metrics.
            # Always associate this reply with the weights actually loaded for this round.
            if not trainer.strategy.reduce_boolean_decision(trainer.global_rank != 0 or bool(input_model.params)):
                raise ValueError("Global scoring requires incoming model parameters")
            self.metrics = self.scorer(trainer, pl_module)
        self._round_start_global_step = trainer.global_step
        self._algorithm_handler_manager.start_round(trainer=trainer, pl_module=pl_module, input_model=input_model)
        self._training_round_started = True

    def on_before_optimizer_step(self, trainer, pl_module, optimizer, *args):
        self._algorithm_handler_manager.before_optimizer_step(optimizer)

    def on_train_epoch_start(self, trainer, pl_module):
        self._empty_epoch = True

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        # With training_step(dataloader_iter), batch start precedes the first next() call.
        if batch is not None:
            self._empty_epoch = False
            self._consecutive_empty_epochs = 0
            self._fit_has_batches = True
        self._algorithm_handler_manager.after_train_batch(pl_module)

    def on_train_epoch_end(self, trainer, pl_module):
        if not self._empty_epoch or trainer.max_epochs != -1:
            return
        # A reload can return a sized loader with zero batches. Lightning then ends the fit
        # immediately, so the pending task cannot wait for another epoch.
        if trainer.num_training_batches and trainer.fit_loop.done:
            return
        self._consecutive_empty_epochs += 1
        if trainer.num_training_batches and self._consecutive_empty_epochs <= trainer.reload_dataloaders_every_n_epochs:
            return

        # A stop request alone is ignored while min_steps is unmet. End this fit normally so
        # RestoreState.on_fit_end saves the optimizer and scheduler for a corrected retry.
        trainer.should_stop = True
        self._save_trainer_limits(trainer)
        trainer.fit_loop.max_epochs = trainer.current_epoch + 1
        # Lightning can still step ReduceLROnPlateau after this hook on a zero-length reload.
        self._pause_lr_schedulers(trainer)
        self._abort_empty_fit(trainer)

    def _abort_empty_fit(self, trainer):
        self._fit_error = "The training DataLoader yielded no batches. Check the site's training data and sampler."
        # A new fit would also lose optimizer and scheduler state between step-sync rounds.
        if self._fit_has_batches or (self._training_round_started and self._get_round_num_steps(trainer) > 0):
            self._restart_error = (
                "The training DataLoader ran out after training made progress. Restart the client "
                "with a fresh trainer and callback from the last completed round or the initial state."
            )
            self._fit_error = self._restart_error
        if self._training_round_started:
            self._algorithm_handler_manager.abort_round()
            self._training_round_started = False
            self._round_start_global_step = None

    def on_exception(self, trainer, pl_module, exception):
        # A monitor can raise before the scheduled reload gets a chance to run.
        if self._consecutive_empty_epochs and not self._fit_error:
            self._abort_empty_fit(trainer)
        self._restore_fit_state(trainer)

    def _finish_round_and_send(self, trainer, pl_module):
        if hasattr(pl_module, FL_META_KEY):
            fl_meta = getattr(pl_module, FL_META_KEY)
            if not isinstance(fl_meta, dict):
                raise RuntimeError(f"The {FL_META_KEY} needs to be a dictionary")
            fl_meta = dict(fl_meta)
        else:
            fl_meta = {}
        if self._is_training:
            manual_step_override = (
                not getattr(pl_module, "automatic_optimization", True) and MetaKey.NUM_STEPS_CURRENT_ROUND in fl_meta
            )
            if self._training_round_started and self._get_round_num_steps(trainer) == 0 and not manual_step_override:
                self.logger.warning(
                    f"Training stopped before the first optimizer step of round {self.current_round}. Replying with "
                    "0 optimizer steps and no generated algorithm update."
                )
                self._algorithm_handler_manager.abort_round()
                fl_meta[MetaKey.NUM_STEPS_CURRENT_ROUND] = 0
            else:
                algorithm_result = self._algorithm_handler_manager.finish_round(pl_module)
                metadata_conflicts = sorted(set(fl_meta).intersection(algorithm_result.metadata))
                if metadata_conflicts:
                    raise RuntimeError(
                        "Lightning automatic algorithm metadata conflicts with user-provided "
                        f"{FL_META_KEY} keys: {metadata_conflicts}. Remove these reserved keys from {FL_META_KEY}; "
                        "manual algorithm integration must use an explicit receive/train/send loop without "
                        "flare.patch()."
                    )
                fl_meta.update(algorithm_result.metadata)
                if MetaKey.NUM_STEPS_CURRENT_ROUND not in fl_meta:
                    fl_meta[MetaKey.NUM_STEPS_CURRENT_ROUND] = (
                        algorithm_result.num_steps
                        if algorithm_result.num_steps is not None
                        else self._get_round_num_steps(trainer)
                    )
            model = FLModel(params=self._params_to_send(trainer, pl_module), meta=fl_meta)
            if self.train_with_evaluation and self.metrics is None:
                raise RuntimeError("train with evaluation requires validation metrics; call validate before fit.")
            if self.metrics is not None:
                model.metrics = self.metrics
            self._send(trainer, pl_module, model)
            self.reset_state(trainer)

    def _params_to_send(self, trainer, pl_module):
        raise NotImplementedError

    def on_validation_start(self, trainer, pl_module):
        # Standalone validation scores a received model before training or for an evaluation task.
        # Lightning keeps trainer.state.fn at FITTING for both fit sanity checks and in-fit validation,
        # so neither is eligible to become INITIAL_METRICS on the server.
        if (
            pl_module
            and self.metrics is None
            and not self._training_round_started
            and trainer.state.fn == TrainerFn.VALIDATING
        ):
            input_model = self._receive_and_update_model(trainer, pl_module)
            if input_model and self._is_training:
                self._pending_train_model = input_model

    def _get_round_num_steps(self, trainer) -> int:
        if self._round_start_global_step is None:
            raise RuntimeError(
                "Cannot determine round steps because on_train_start did not record trainer.global_step."
            )
        completed_steps = trainer.global_step - self._round_start_global_step
        if completed_steps < 0:
            raise RuntimeError(
                "Cannot determine round steps because trainer.global_step moved backwards from "
                f"{self._round_start_global_step} to {trainer.global_step}."
            )
        return completed_steps

    def on_validation_end(self, trainer, pl_module):
        if (
            pl_module
            and self.metrics is None
            and not self._training_round_started
            and trainer.state.fn == TrainerFn.VALIDATING
        ):
            if self._is_evaluation and self.evaluator is not None:
                # An explicit validate() still logs the application's Lightning metrics.
                # The optional full-dataset evaluator owns the score sent to the server.
                loader = self.eval_dataloader if self.eval_dataloader is not None else self.validate_loader
                scorer = GlobalEvaluator.create(trainer, pl_module, self.evaluator, loader)
                self.metrics = scorer(trainer, pl_module)
            else:
                self.metrics = _extract_metrics(trainer.callback_metrics)
            if self._is_evaluation and not self._defer_evaluation_reply:
                self._send_evaluation(trainer, pl_module)

    def _send_evaluation(self, trainer, pl_module):
        self._send(trainer, pl_module, FLModel(metrics=self.metrics))
        # An evaluation task has no training budget. Recomputing it here would load a train
        # dataloader that validate() may not have and extend max_steps by another round.
        if self.current_round is not None:
            trainer.num_sanity_val_steps = 0
        self._clear_round_state()

    def _receive_and_update_model(self, trainer, pl_module):
        """Receive a global model and apply the compatible portion locally.

        The incoming payload is validated before ``load_state_dict()`` so that
        wrapper-induced key drift and shape mismatches fail with actionable
        diagnostics instead of being silently skipped. In non-strict mode,
        incoming keys that are not present locally are filtered out after a
        warning, which allows partial model updates as long as some keys match.
        """

        model = self._receive_model(trainer)
        if self._defer_evaluation_reply or (self._is_evaluation and self.evaluator is not None):
            # A missing payload would silently score the previously loaded weights.
            has_weights = model is not None and (trainer.global_rank != 0 or bool(model.params))
            if not trainer.strategy.reduce_boolean_decision(self._is_evaluation and has_weights):
                raise RuntimeError("NVFlare evaluation task requires model parameters")
        if model:
            return self._load_received_model(trainer, pl_module, model)
        return model

    def _load_received_model(self, trainer, pl_module, model: FLModel):
        has_hooks = _has_fl_hooks(trainer, "on_fl_receive", "on_fl_model_loaded")
        model, self._ddp_plan = confirm_ddp_model(
            trainer, pl_module, model, self._ddp_plan, has_hooks, self._warn_ddp_fallback
        )
        # An explicit validate() can also score a training task before fit().
        scoring = (
            self._is_evaluation
            or getattr(trainer, "validating", False)
            or self.scorer is not None
            or self.evaluator is not None
        )
        # Hooks may filter different layers on each rank. Agree before loading,
        # then propagate any local load failure before peers start scoring.
        with _evaluation_stage(trainer, "applying on_fl_receive") if scoring else nullcontext():
            editable = copy.copy(model)
            editable.params = dict(model.params) if model.params is not None else None
            if editable.params and self._diff_transfer and trainer.global_rank == 0 and has_hooks:
                editable.params = {k: v.clone() if isinstance(v, Tensor) else v for k, v in editable.params.items()}
            if model.meta is not None:
                editable.meta = copy.deepcopy(model.meta) if has_hooks else dict(model.meta)
            _call_fl_hooks(trainer, pl_module, "on_fl_receive", editable)
            if scoring and model.params and not editable.params:
                raise RuntimeError("Global scoring requires model parameters after on_fl_receive")
        with _evaluation_stage(trainer, "loading global weights") if scoring else nullcontext():
            self._update_model(trainer, pl_module, editable)
            _call_fl_hooks(trainer, pl_module, "on_fl_model_loaded", editable)
        return editable

    def _send(self, trainer, pl_module, model: FLModel):
        outgoing = model if trainer.global_rank == 0 else None
        # A peer's hook may fail. Agree on success before rank zero publishes the evaluation.
        guarded = self._defer_evaluation_reply or self.scorer is not None or self.evaluator is not None
        with _evaluation_stage(trainer, "preparing metrics") if guarded else nullcontext():
            protected = dict(outgoing.metrics) if guarded and outgoing is not None and outgoing.metrics else {}
            _call_fl_hooks(trainer, pl_module, "on_fl_before_send", outgoing)
            if protected and (
                not isinstance(outgoing.metrics, dict)
                or any(outgoing.metrics.get(k) != v for k, v in protected.items())
            ):
                raise ValueError("on_fl_before_send must preserve automatically computed global metrics")
            if guarded and self._is_evaluation and outgoing is not None:
                if outgoing.params is not None or not isinstance(outgoing.metrics, dict) or not outgoing.metrics:
                    raise RuntimeError("on_fl_before_send must preserve a nonempty metrics-only evaluation reply")
        if outgoing is not None:
            self._send_model(outgoing)
        elif self._clear_peer_cache:
            # Only rank zero calls send(), which already performs its own scheduled cleanup.
            from nvflare.fuel.utils.memory_utils import cleanup_memory

            cleanup_memory(cuda_empty_cache=True)

    def _warn_ddp_fallback(self, reason):
        if not self._warned_ddp_fallback:
            self._warned_ddp_fallback = True
            self.logger.warning(
                "Lightning DDP is broadcasting the full model because %s. Peak memory may rise.", reason
            )

    def _reload_pending_model(self, trainer, pl_module, model: FLModel):
        if self._ddp_plan is not None:
            # fit() may use a different module than validate(). Recheck the training layout
            # against the original weights on rank zero without receiving the task again.
            has_hooks = _has_fl_hooks(trainer, "on_fl_receive", "on_fl_model_loaded")
            model, _, plan, _ = share_ddp_model(
                trainer, has_hooks=has_hooks, pending_model=model, on_fallback=self._warn_ddp_fallback
            )
            model, self._ddp_plan = confirm_ddp_model(
                trainer, pl_module, model, plan, has_hooks, self._warn_ddp_fallback
            )
        self._update_model(trainer, pl_module, model)

    def _update_model(self, trainer, pl_module, model: FLModel):
        """Apply a received model, including when fit reloads the pending validation model."""
        if self._ddp_plan is None:
            self._load_weights(pl_module, model)
        else:
            broadcast_ddp_weights(
                trainer, pl_module, self._ddp_plan.layout, lambda: self._load_weights(pl_module, model)
            )
        if model.current_round is not None:
            self.current_round = model.current_round

    def _load_weights(self, pl_module, model: FLModel):
        if model.params:
            try:
                report = inspect_model_params(pl_module.state_dict(), model.params)
                if report.shape_mismatches:
                    raise RuntimeError(report.format_shape_mismatch_error())

                if not report.matched_keys:
                    raise RuntimeError(report.format_zero_match_error())

                params_to_load = model.params
                if report.unexpected_keys:
                    if self._load_state_dict_strict:
                        raise RuntimeError(report.format_unexpected_keys_error())

                    self.logger.warning(report.format_unexpected_keys_warning())
                    params_to_load = {key: model.params[key] for key in report.matched_keys}

                result = pl_module.load_state_dict(params_to_load, strict=self._load_state_dict_strict)
                if result is not None:
                    missing_keys, unexpected_keys = result
                    if len(missing_keys) > 0:
                        self.logger.warning(
                            f"There were missing keys when loading the global state_dict: {missing_keys}"
                        )
                    if len(unexpected_keys) > 0:
                        self.logger.warning(
                            f"There were unexpected keys when loading the global state_dict: {unexpected_keys}"
                        )
            except Exception as e:
                self.logger.error(f"Failed to load state dict: {str(e)}")
                raise RuntimeError(f"Failed to load model state dict: {str(e)}")

    def _receive_model(self, trainer) -> Optional[FLModel]:
        """Receive a task. Step sync can defer its load until the next batch."""
        self._ddp_plan = None
        self._clear_peer_cache = False
        if is_replicated_ddp(trainer):
            has_hooks = _has_fl_hooks(trainer, "on_fl_receive", "on_fl_model_loaded")
            model, flags, self._ddp_plan, self._clear_peer_cache = share_ddp_model(
                trainer, self._receive_task, has_hooks, on_fallback=self._warn_ddp_fallback
            )
            self._is_training, self._is_evaluation, self._is_submit_model = flags
            return model

        model = None
        _is_training = False
        _is_evaluation = False
        _is_submit_model = False
        if self.rank == 0:
            model, (_is_training, _is_evaluation, _is_submit_model) = self._receive_task()

        model = trainer.strategy.broadcast(model, src=0)
        self._is_training = trainer.strategy.broadcast(_is_training, src=0)
        self._is_evaluation = trainer.strategy.broadcast(_is_evaluation, src=0)
        self._is_submit_model = trainer.strategy.broadcast(_is_submit_model, src=0)
        return model

    @staticmethod
    def _receive_task():
        return receive(), (is_train(), is_evaluate(), is_submit_model())

    def _send_model(self, output_model: FLModel):
        try:
            send(output_model, clear_cache=False)
        except Exception as e:
            raise RuntimeError(f"failed to send FL model: {e}")


class FLCallback(_FLCallbackBase):
    def __init__(self, rank: int = 0, load_state_dict_strict: bool = True, update_fit_loop: bool = True):
        """FL callback for lightning API: one FL round per ``trainer.fit()`` call.

        A directly installed callback reports skipped training in ``on_fit_end``.
        Use ``patch(trainer)`` to let Lightning finish teardown before the error is raised.

        Args:
            rank: global rank of the PyTorch Lightning trainer.
            load_state_dict_strict: exposes `strict` argument of `torch.nn.Module.load_state_dict()`
                used to load the received model. Defaults to `True`.
                See https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.load_state_dict for details.
                NVFlare still validates incoming keys and shapes before calling ``load_state_dict()``.
                With ``True``, unexpected incoming keys are treated as contract
                drift and fail fast. With ``False``, unexpected keys are logged
                and ignored, while compatible keys are still loaded.
            update_fit_loop: whether to increase `trainer.fit_loop.max_epochs` and `trainer.fit_loop.epoch_loop.max_steps` each FL round.
                Defaults to `True` which is suitable for most PyTorch Lightning applications.
        """
        super().__init__(rank=rank, load_state_dict_strict=load_state_dict_strict)
        self.total_local_epochs = 0
        self.total_local_steps = 0
        self.max_epochs_per_round = None
        self.max_steps_per_round = None
        self._update_fit_loop = update_fit_loop

    def reset_state(self, trainer):
        """Resets the state.

        If the next round of federated training needs to reuse the same callback
        instance, the reset_state() needs to be called first
        Not only resets the states, also sets states for next round
        """
        # set states for next round
        if self.current_round is not None:
            self._set_next_round_budget(trainer)
        self._clear_round_state()

    def _set_next_round_budget(self, trainer):
        """Record the per-round budget and extend the fit loop by one round past the trained progress."""
        if self.max_epochs_per_round is None and trainer.max_epochs and trainer.max_epochs > 0:
            self.max_epochs_per_round = trainer.max_epochs
        if self.max_steps_per_round is None and trainer.max_steps and trainer.max_steps > 0:
            self.max_steps_per_round = trainer.max_steps

        # record total local epochs/steps
        self.total_local_epochs = trainer.current_epoch
        self.total_local_steps = trainer.global_step

        # for next round
        trainer.num_sanity_val_steps = 0  # Turn off sanity validation steps in following rounds of FL

        if self._update_fit_loop:
            if self.total_local_epochs and self.max_epochs_per_round is not None:
                trainer.fit_loop.max_epochs = self.max_epochs_per_round + self.total_local_epochs
            if self.total_local_steps and self.max_steps_per_round is not None:
                trainer.fit_loop.epoch_loop.max_steps = self.max_steps_per_round + self.total_local_steps

    def on_train_start(self, trainer, pl_module):
        super().on_train_start(trainer, pl_module)
        if self.evaluator is not None:
            self._configure_scorer(trainer, pl_module)
        input_model = self._pending_train_model
        self._pending_train_model = None
        if input_model is None:
            input_model = self._receive_and_update_model(trainer, pl_module)
        else:
            self._reload_pending_model(trainer, pl_module, input_model)
        if input_model and self._is_training:
            self._start_round(trainer, pl_module, input_model)

    def on_train_end(self, trainer, pl_module):
        if self._fit_error:
            self._restore_fit_state(trainer)
            return
        self._finish_round_and_send(trainer, pl_module)

    def on_exception(self, trainer, pl_module, exception):
        if not self._consecutive_empty_epochs:
            return
        super().on_exception(trainer, pl_module, exception)
        # A monitor can fail after the empty epoch but before RestoreState.on_fit_end.
        # Only a round with no progress can reuse the state loaded at fit start.
        if not self._restart_error and self.total_local_steps:
            for callback in trainer.callbacks:
                if isinstance(callback, RestoreState):
                    callback._save_state(trainer)

    def _params_to_send(self, trainer, pl_module):
        return pl_module.cpu().state_dict()


class _StepSyncFLCallback(_FLCallbackBase):
    """FL callback that exchanges the model every N optimizer steps within one ``trainer.fit()``."""

    def __init__(self, sync_every_n_steps: int, rank: int = 0, load_state_dict_strict: bool = True):
        super().__init__(rank=rank, load_state_dict_strict=load_state_dict_strict)
        self.sync_every_n_steps = sync_every_n_steps
        self._trainer_step_budget = None
        self._received_model = None
        self._evaluation_pending = False
        self._validated_batch = False

    def on_fit_start(self, trainer, pl_module):
        super().on_fit_start(trainer, pl_module)
        self._evaluation_pending = False
        # Only rank 0 receives SESSION_OPEN in attach mode. Agree before sanity checks or the first receive.
        if isinstance(trainer.strategy, DDPStrategy):
            self.auto_validate, self.train_with_evaluation = trainer.strategy.broadcast(
                (self.auto_validate, self.train_with_evaluation), src=0
            )
        use_scorer = self.auto_validate or self.train_with_evaluation or self.evaluator is not None
        if isinstance(trainer.strategy, DDPStrategy):
            use_scorer = trainer.strategy.reduce_boolean_decision(use_scorer, all=False)
        if use_scorer:
            self._configure_scorer(trainer, pl_module)
        if self.scorer is None and self.train_with_evaluation:
            raise ValueError(
                "Scoring incoming models during step sync requires compute_metrics(batch), "
                "@flare.compute_metrics or an evaluator."
            )
        if (
            self.scorer is None
            and self.auto_validate
            and not trainer.strategy.reduce_boolean_decision(trainer.enable_validation)
        ):
            raise ValueError(
                "auto_validate=True requires compute_metrics(batch) with validation data or "
                "validation_step(), a validation data loader and limit_val_batches > 0 on every rank."
            )
        if self.auto_validate and self.scorer is None and trainer.global_rank == 0:
            self.logger.warning(
                "Using Lightning validation for standalone requests only. Define compute_metrics(batch) "
                "to score incoming global models before training."
            )
        # An empty epoch can exhaust max_epochs without taking a step. Lift exhausted limits
        # before Lightning skips training, keeping usable budgets for scheduler estimation.
        steps_exhausted = 0 <= trainer.max_steps <= trainer.global_step
        epochs_exhausted = trainer.max_epochs is not None and 0 <= trainer.max_epochs <= trainer.current_epoch
        if steps_exhausted or epochs_exhausted:
            self._lift_trainer_limits(trainer)

    def on_train_start(self, trainer, pl_module):
        super().on_train_start(trainer, pl_module)
        budget = trainer.estimated_stepping_batches
        self._trainer_step_budget = int(budget) if 0 < budget < float("inf") else None
        if self._trainer_limits is None:
            self._lift_trainer_limits(trainer)
        if self._pending_train_model is None:
            self._receive_next_round(trainer)

    def _lift_trainer_limits(self, trainer):
        self._save_trainer_limits(trainer)
        trainer.fit_loop.max_epochs = -1
        trainer.fit_loop.epoch_loop.max_steps = -1
        trainer.fit_loop.min_epochs = 0
        trainer.fit_loop.epoch_loop.min_steps = None

    def _receive_next_round(self, trainer):
        model = self._receive_model(trainer)
        if model and self._is_training:
            self._received_model = model
            return
        self._evaluation_pending = model is not None and self._is_evaluation and self.auto_validate
        trainer.should_stop = True

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if self._defer_evaluation_reply:
            self._validated_batch = True

    def _score_pending_model(self, trainer, model):
        # Lightning has already torn down fit. Only the data module owns its
        # validation resources. Explicit loaders stay under the caller's control.
        dm = trainer.datamodule if self.eval_dataloader is None and self.fit_val_loader is None else None
        original_device = model.device
        try:
            with _evaluation_stage(trainer, "restoring evaluation device"):
                model.to(trainer.strategy.root_device)
            with self.scorer.after_fit(trainer, model, dm) as scorer:
                self._receive_and_update_model(trainer, model)
                self.metrics = scorer(trainer, model)
        finally:
            with _evaluation_stage(trainer, "restoring the original device"):
                model.to(original_device)

    def _validate_after_fit(
        self, trainer, model, train_dataloaders=None, val_dataloaders=None, datamodule=None, *args, **kwargs
    ):
        """Use the validation inputs from fit(), including Lightning's positional data module."""
        if isinstance(train_dataloaders, pl.LightningDataModule):
            datamodule = train_dataloaders
        # The receive that stopped training already agreed on the first task across ranks.
        # Never poll after shutdown, a local early stop or a pending non-evaluation task.
        while self._evaluation_pending:
            self._evaluation_pending = False
            self._validated_batch = False
            self._defer_evaluation_reply = True
            try:
                if self.scorer is not None:
                    # Lightning unwraps torch.compile() models before training. The original
                    # wrapper prefixes state_dict keys with _orig_mod.
                    self._score_pending_model(trainer, trainer.lightning_module)
                else:
                    with _evaluation_stage(trainer, "validation"):
                        trainer.validate(model, dataloaders=val_dataloaders, datamodule=datamodule, verbose=False)
                        # An empty IterableDataset can still run epoch hooks that log default values.
                        if not self._validated_batch:
                            raise RuntimeError(
                                "NVFlare evaluation task ran no validation batches. Check the validation loader "
                                "and limit_val_batches."
                            )
                        if not self.metrics:
                            raise RuntimeError(
                                "NVFlare evaluation task produced no metrics. Check self.log() in validation_step()."
                            )
                # Wait for every rank to finish validation, including user teardown hooks.
                with _evaluation_stage(trainer, "sending metrics"):
                    self._send_evaluation(trainer, trainer.lightning_module)
            finally:
                self._defer_evaluation_reply = False
                self.metrics = None
            with _evaluation_stage(trainer, "receiving the next task"):
                if trainer.global_rank == 0:
                    # receive() caches the task for on_validation_start or the caller.
                    self._evaluation_pending = receive() is not None and is_evaluate()
            self._evaluation_pending = trainer.strategy.broadcast(self._evaluation_pending, src=0)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if self._training_round_started:
            return
        input_model, self._pending_train_model = self._pending_train_model, None
        if input_model is not None:
            self._reload_pending_model(trainer, pl_module, input_model)
        else:
            if self._received_model is None:
                self._receive_next_round(trainer)
            received, self._received_model = self._received_model, None
            if received is None:
                self._pause_lr_schedulers(trainer)
                _skip_rest_of_epoch(pl_module)
                return
            input_model = self._load_received_model(trainer, pl_module, received)
        self._start_round(trainer, pl_module, input_model)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
        if self._trainer_step_budget is not None and trainer.global_step > self._trainer_step_budget:
            self.logger.warning(
                f"Training passed the trainer's own limit of {self._trainer_step_budget} optimizer steps "
                "(max_epochs / max_steps) because the server's num_rounds decides how long step sync runs. "
                "An LR scheduler sized from that limit (e.g. OneCycleLR, or CosineAnnealingLR with T_max from "
                "estimated_stepping_batches) is now past its end; size it for num_rounds * sync_every_n_steps."
            )
            self._trainer_step_budget = None
        if not self._training_round_started:
            return
        round_steps = self._get_round_num_steps(trainer)
        if round_steps > self.sync_every_n_steps:
            raise RuntimeError(
                f"Step sync checks the sync point once per batch, but this batch took the round to {round_steps} "
                f"optimizer steps, past sync_every_n_steps={self.sync_every_n_steps}. With manual optimization, "
                "take one optimizer step per batch or set sync_every_n_steps to a multiple of the steps per batch."
            )
        if round_steps == self.sync_every_n_steps:
            self._finish_round_and_send(trainer, pl_module)

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)
        if not trainer.should_stop:
            self._restore_lr_scheduler_configs(trainer)
        if not self._training_round_started and self._received_model is None and not trainer.should_stop:
            self._receive_next_round(trainer)

    def on_train_end(self, trainer, pl_module):
        self._restore_fit_state(trainer)
        self._received_model = None
        if not self._training_round_started:
            return
        if self._get_round_num_steps(trainer) == 0:
            self.logger.warning(
                f"Training stopped before the first optimizer step of round {self.current_round}. No result is sent "
                "for it, so the server handles this site as one that stopped responding."
            )
            self._algorithm_handler_manager.abort_round()
            self._training_round_started = False
            self._round_start_global_step = None
            return
        self._finish_round_and_send(trainer, pl_module)

    def on_fit_end(self, trainer, pl_module):
        if self._trainer_limits is not None:  # A skipped training loop also skips on_train_end.
            self._restore_fit_state(trainer)
        super().on_fit_end(trainer, pl_module)

    def _params_to_send(self, trainer, pl_module):
        if trainer.global_rank != 0:
            return None
        return {
            key: value.detach().to("cpu", copy=True) if isinstance(value, Tensor) else copy.deepcopy(value)
            for key, value in pl_module.state_dict().items()
        }


def _skip_rest_of_epoch(pl_module):
    instance_hooks = vars(pl_module)
    had_instance_hook = "on_train_batch_start" in instance_hooks
    previous = instance_hooks.get("on_train_batch_start")

    def skip(*args, **kwargs):
        if had_instance_hook:
            pl_module.on_train_batch_start = previous
        else:
            del pl_module.on_train_batch_start
        return -1

    pl_module.on_train_batch_start = skip


def _has_fl_hooks(trainer, *names: str) -> bool:
    return any(callable(getattr(cb, name, None)) for cb in getattr(trainer, "callbacks", []) for name in names)


def _call_fl_hooks(trainer, pl_module, name: str, fl_model: Optional[FLModel]):
    for callback in getattr(trainer, "callbacks", []):
        hook = getattr(callback, name, None)
        if callable(hook):
            hook(trainer, pl_module, fl_model)


def _extract_metrics(metrics: Dict[str, Tensor]):
    result_metrics = {}
    for key, t in metrics.items():
        result_metrics[key] = t.item()
    return result_metrics
