# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime client template for a converted Hugging Face Trainer job.

Copy and adapt this into the ``client.py`` packaged by ``job.py``. After FLARE
initialization, ``trainer_factory`` builds the source project's model,
tokenizer/processor, datasets, collator, arguments, callbacks, and Trainer once.
The client patches that Trainer and uses it to train in each federated round.
The patched Trainer handles model exchange with the NVFLARE server. The
companion job template owns FedAvg simulation, and the snapshot preflight
resolves artifacts before simulation.

Keep ``evaluate_before_train=True`` when source-backed per-round evaluation or
best-model selection is required. Set it to ``False`` only for a valid
train-only source path.

The entry is rankless for CPU, single-GPU, and other single-process training.
The public Client API resolves an initialized process-group rank or global
``RANK`` and rejects an unresolved multi-process launch. For a preserved
multi-GPU launch, follow
``references/huggingface-state-and-distributed.md``.
"""

import nvflare.client.hf as flare
from nvflare.app_common.abstract.fl_model import MetaKey


def make_hf_argument_parser(dataclass_types):
    """Create a strict parser for generated clients that use Hugging Face dataclasses."""
    from transformers import HfArgumentParser

    return HfArgumentParser(dataclass_types, allow_abbrev=False)


def _add_step_weight_callback(trainer):
    from transformers import TrainerCallback

    class StepWeightCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.completed_steps = 0

        def on_step_end(self, args, state, control, **kwargs):
            if not trainer.accelerator.optimizer_step_was_skipped:
                self.completed_steps += 1

        def on_train_end(self, args, state, control, **kwargs):
            model = trainer.accelerator.unwrap_model(trainer.model)
            if getattr(model, "__fl_meta__", None) is None:
                model.__fl_meta__ = {}
            model.__fl_meta__[MetaKey.NUM_STEPS_CURRENT_ROUND] = self.completed_steps

    # Register before patch() so the metadata is ready when its callback sends.
    trainer.add_callback(StepWeightCallback())


def main(trainer_factory, *, evaluate_before_train=True, weight_by_optimizer_steps=False):
    """Run one persistent patched Trainer in single-process or distributed mode.

    The client exchanges model parameters and metrics with the NVFLARE server
    and reads the configured site datasets. The Trainer may write checkpoints
    and logs to its configured output locations. Set weight_by_optimizer_steps
    for a FedAvg recipe that weights by completed optimizer steps. FedAvg
    skips contributions with zero steps.
    """
    print(
        "This client receives the global model and sends model updates, available evaluation metrics, and "
        "any configured optimizer step counts to the NVFLARE server. Deployed jobs exchange these over the "
        "network. Review site-derived metrics and metadata against the job's privacy settings before deployment.",
        flush=True,
    )
    flare.init()
    trainer = trainer_factory()
    if weight_by_optimizer_steps:
        _add_step_weight_callback(trainer)
    flare.patch(trainer)

    while flare.is_running():
        if evaluate_before_train:
            trainer.evaluate()
        trainer.train()
