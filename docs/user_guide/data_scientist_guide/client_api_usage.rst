.. _client_api_usage:

################
Client API Usage
################

The FLARE Client API provides an easy way for users to convert their centralized,
local training code into federated learning code with the following benefits:

* Only requires a few lines of code changes, without the need to restructure the code or implement a new class
* Reduces the number of new FLARE specific concepts exposed to users
* Easy adaptation from existing local training code using different frameworks
  (PyTorch, PyTorch Lightning, HuggingFace)

Core concept
============

The general structure of the popular federated learning (FL) workflow, "FedAvg" is as follows:

#. FL server initializes an initial model
#. For each round (global iteration):

   #. FL server sends the global model to clients
   #. Each FL client starts with this global model and trains on their own data
   #. Each FL client sends back their trained model
   #. FL server aggregates all the models and produces a new global model

On the client side, the training workflow is as follows:

#. Receive the model from the FL server
#. Perform local training on the received global model and/or evaluate the
   received global model for model selection
#. Send the new model back to the FL server

To convert a centralized training code to federated learning, we need to
adapt the code to do the following steps:

#. Obtain the required information from received :ref:`fl_model`
#. Run local training
#. Put the results in a new :ref:`fl_model` to be sent back

For a general use case, there are three essential methods for the Client API:

* ``init()``: Initializes NVFlare Client API environment.
* ``receive()``: Receives model from NVFlare side.
* ``send()``: Sends the model to NVFlare side.

Users can use the Client API to change their centralized training code to
federated learning, for example:

.. code-block:: python

    import nvflare.client as flare

    flare.init() # 1. Initializes NVFlare Client API environment.
    input_model = flare.receive() # 2. Receives model from NVFlare side.
    params = input_model.params # 3. Obtain the required information from received FLModel

    # original local training code begins
    new_params = local_train(params)
    # original local training code ends

    output_model = flare.FLModel(params=new_params) # 4. Put the results in a new FLModel
    flare.send(output_model) # 5. Sends the model to NVFlare side.

With 5 lines of code changes, we convert the centralized training code to
a federated learning setting.

Defining and Running the FL Job
================================

After modifying your training script with the Client API, you need to create a ``job.py`` file to define how the job runs:

.. code-block:: python

    # job.py - Define and run the FL job
    from nvflare.app_common.np.recipes.fedavg import NumpyFedAvgRecipe
    from nvflare.recipe import SimEnv

    recipe = NumpyFedAvgRecipe(
        name="my-fl-job",
        min_clients=2,
        num_rounds=3,
        # Model can be class instance, array, or dict config
        # For pre-trained weights: initial_ckpt="/server/path/to/model.npy"
        model=[[1, 2, 3], [4, 5, 6]],
        train_script="client.py",  # Points to your Client API script
    )

    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

Then run your federated learning job:

.. code-block:: bash

    python job.py

That's it! Your training script (with Client API) and job definition work together to run federated learning.

See the **Learn More** section at the bottom for detailed guides and resources.

A task-lifetime PyTorch training script running in process can opt into
disk-backed model inputs with ``enable_task_input_disk_offload=True``.
References in ``model.params`` and ``model.meta`` let the script reread a tensor
during the task or return an unchanged parameter by reference. See
:ref:`task_worker_input_offload` for configuration, supported reference
operations, and one-pass reads with the default mapped tensors.

PyTorch task results remain concrete tensors by default. The optional client setting
``enable_task_result_disk_offload=True`` enables disk-backed PyTorch result
upload. Before opting in, custom resident callbacks that read or edit tensors
must declare ``requires_materialized_task_result(task_name)``. See
:ref:`task_result_callbacks` for configuration, the consumer example and the
memory trade-off.

Client API Reference
====================

Below is a table overview of key Client APIs.

.. list-table:: Client API
   :widths: 25 25 50
   :header-rows: 1

   * - API
     - Description
     - API Doc Link
   * - init
     - Initializes NVFlare Client API environment.
     - :func:`init<nvflare.client.api.init>`
   * - receive
     - Receives model from NVFlare side.
     - :func:`receive<nvflare.client.api.receive>`
   * - broadcast_model
     - Synchronizes replicated PyTorch weights across ranks at one site.
     - :func:`broadcast_model<nvflare.client.api.broadcast_model>`
   * - send
     - Sends the model to NVFlare side.
     - :func:`send<nvflare.client.api.send>`
   * - system_info
     - Gets NVFlare system information.
     - :func:`system_info<nvflare.client.api.system_info>`
   * - get_job_id
     - Gets job id.
     - :func:`get_job_id<nvflare.client.api.get_job_id>`
   * - get_site_name
     - Gets site name.
     - :func:`get_site_name<nvflare.client.api.get_site_name>`
   * - is_running
     - Returns whether the NVFlare system is up and running.
     - :func:`is_running<nvflare.client.api.is_running>`
   * - is_train
     - Returns whether the current task is a training task.
     - :func:`is_train<nvflare.client.api.is_train>`
   * - is_evaluate
     - Returns whether the current task is an evaluation task.
     - :func:`is_evaluate<nvflare.client.api.is_evaluate>`
   * - is_submit_model
     - Returns whether the current task is a submit_model task.
     - :func:`is_submit_model<nvflare.client.api.is_submit_model>`

.. list-table:: Lightning APIs
   :widths: 25 25 50
   :header-rows: 1

   * - API
     - Description
     - API Doc Link
   * - patch
     - Patches the PyTorch Lightning Trainer for usage with FLARE.
     - :func:`patch<nvflare.app_opt.lightning.api.patch>`

PyTorch DDP weight synchronization
----------------------------------

For a PyTorch client with one model replica per process, construct
``DistributedDataParallel`` (DDP) once. DDP synchronizes gradients during
training. When a new global model arrives, rank 0 also needs to share its
weights with the other ranks at the site. Call ``broadcast_model`` on every
rank at the same point between rounds.

.. code-block:: python

    import torch.distributed as dist
    import nvflare.client as flare

    # Inside a round, after all ranks have agreed to continue.
    params = flare.receive().params if dist.get_rank() == 0 else None
    flare.broadcast_model(ddp_model, params=params)

Rank 0 loads the full state dict using the underlying module's keys, without a
``module.`` prefix. If the source has already loaded the model, all ranks can
call ``flare.broadcast_model(ddp_model)`` instead. The default source is global
rank 0. Use the same ``src`` on every rank in the DDP group. An unwrapped
module uses the default process group.

Parameters and persistent buffers go directly into each replica's existing
storage. Optimizer state, task metadata and round control stay with the
training script. Only rank 0 calls ``flare.is_running()``, ``flare.receive()``
and ``flare.send()``. See the
:github_nvflare_link:`PyTorch DDP example <examples/advanced/multi-gpu/pt/client.py>`
for the complete loop.

Use matching, contiguous replicas with Gloo on CPU or NCCL on CUDA. Set the
current CUDA device on each rank before initializing NCCL. The helper checks
the source model's device against the process group's configured backends,
including default and combined groups. Nonpersistent TorchMetrics counters
stay local. Metrics with persistent state, sharded models and
custom state loaders or load hooks are unsupported. If loading or validating
the state fails, all participating ranks raise before broadcasting weights.

Lightning step-level sync
-------------------------

By default, ``flare.patch(trainer)`` runs one FL round per ``trainer.fit()`` call, so the shortest
round is one epoch. For models where an epoch takes hours, set ``sync_every_n_steps`` to exchange
the model with the server every N optimizer steps within a single ``fit()``:

.. code-block:: python

    import nvflare.client.lightning as flare

    flare.patch(trainer, sync_every_n_steps=10)
    trainer.fit(model, datamodule=dm)

This switches the execution model from one ``fit()`` per FL round to one ``fit()`` spanning all rounds,
so the fit-per-round loop, which validates each received global model before training on it, becomes:

.. code-block:: python

    # One fit() per round (default)
    flare.patch(trainer)
    while flare.is_running():
        input_model = flare.receive()
        trainer.validate(model, datamodule=dm)  # scores the received global model
        trainer.fit(model, datamodule=dm)

    # One fit() for all rounds (step mode)
    flare.patch(trainer, sync_every_n_steps=10)
    trainer.fit(model, datamodule=dm)  # in-fit validation scores the site's local weights

If Lightning skips the training loop entirely, the patched ``fit()`` raises ``RuntimeError`` after
Lightning finishes cleanup in both modes. Installing ``FLCallback`` directly raises the error in
``on_fit_end``, which can interrupt later teardown hooks. Use ``flare.patch(trainer)`` when your
module relies on those hooks to release resources.
Check for an empty training DataLoader or ``limit_train_batches=0`` before retrying. In fit-per-round
mode, also check that ``max_steps`` and ``max_epochs`` allow another round. A skipped fit sends no
result, so retrying it unchanged inside ``while flare.is_running()`` cannot advance the round.

In step mode, NVFlare lifts any ``max_steps`` or ``max_epochs`` limit the trainer has already
reached at ``on_fit_start``. This includes zero limits and limits reached in an earlier fit.

.. note::

   When you resume on a fresh trainer with ``trainer.fit(model, ckpt_path=...)``, Lightning
   restores the saved step and epoch counts **after** ``on_fit_start``. If either count reaches
   its limit, Lightning can skip training and the patched ``fit()`` raises ``RuntimeError``
   before exchanging a model. Set ``max_steps`` and ``max_epochs`` above the corresponding
   saved counts, or use ``max_steps=-1, max_epochs=-1`` to disable both limits.

If an iterable loader has no known length and there is no epoch limit, an empty epoch causes
``fit()`` to raise after cleanup. With ``reload_dataloaders_every_n_epochs=N`` set to a positive
value, NVFlare first allows up to ``N`` more epochs for a scheduled reload to supply data.
For example, with ``N=1``, a second loader that supplies batches lets the same round continue.
If it is also empty, the fit fails without sending an update for the pending round. This applies
even when ``training_step`` fetches its own batches from ``dataloader_iter``.

For a retry after an empty attempt, NVFlare restores Lightning's epoch counters so the attempt
does not shift an epoch-based learning-rate schedule. Correct the loader before retrying.

* **Fit per round** allows a retry if the current round completed no batches and took no optimizer
  steps. The default ``restore_state=True`` preserves optimizer and scheduler state from prior rounds.
* **Step sync** allows a retry only if the entire ``fit()`` completed no batches and took no optimizer
  steps. Even if the loader ran out between rounds, another ``fit()`` would reset the optimizer and
  scheduler after the previous round.

After progress in the failed fit, the callback blocks another ``fit()``. Restart the client with a
fresh trainer and callback using the state from the last completed round, or the initial state if
the first round failed. Lightning's ``ddp_spawn`` strategy requires a new trainer even after an
empty fit because it permits only one ``fit()`` per trainer.

During training, the weights being scored depend on when validation runs.

* **Before each fit**, fit-per-round scripts can call ``trainer.validate()`` to score the incoming
  global model and include its metrics with the training update.
* **Inside a fit**, Lightning's scheduled validation scores the site's local weights in both modes.
  Its metrics and the ``ModelCheckpoint`` or ``EarlyStopping`` callbacks that monitor them describe
  the local model.

**Automatic global model evaluation**

A federated round can start halfway through a local epoch. To measure the weights the server sent
before the site trains on them, set ``auto_validate=True`` on the PyTorch recipe in ``job.py``.
It defaults to ``False``. In the Lightning module, define one method that returns scalar batch means.

.. code-block:: python

    # Inside your LightningModule
    def compute_metrics(self, batch):
        x, y = batch
        logits = self(x)
        return {"accuracy": (logits.argmax(1) == y).float().mean()}

In ``client.py``, keep the same call to ``flare.patch(trainer, sync_every_n_steps=100)`` and
``trainer.fit(model, datamodule=dm)``. FLARE calls the method on the validation data before each
round's first optimizer step and attaches the score to the training update. If the server later
sends a separate model to evaluate, FLARE uses the same method and returns metrics only.
You do not need ``validation_step()`` for these scores. Lightning may log that it skips its own
validation loop when you supply validation data without that method. FLARE still runs its scorer.

To keep global scoring independent of Lightning's validation lifecycle, pass a dedicated
loader to FLARE. With ``compute_metrics(batch)``, this example needs no ``val_dataloader()``
or ``validation_step()`` on the module. Keep ``eval_loader`` open until ``fit()`` returns.

.. code-block:: python

    flare.patch(trainer, sync_every_n_steps=100, eval_dataloader=eval_loader)
    trainer.fit(model, train_dataloaders=train_loader)

You can also pass ``evaluator=my_evaluator`` alongside ``eval_dataloader`` to keep the
metric calculation outside the module.

* FLARE looks for ``compute_metrics(batch)`` first. To keep a different method name, mark one
  method with ``@flare.compute_metrics``. Return the batch means directly. Calling ``self.log()``
  inside the scorer can overwrite ``trainer.callback_metrics`` with the last batch's value.
  Keep training counters and local TorchMetrics state separate. For local validation, call
  this method from ``validation_step()`` and log its results there.
* Use a single validation DataLoader supplied to ``fit()``, the data module or the model. The
  global scorer uses the full loader, independently of Lightning's local validation schedule
  and ``limit_val_batches``. If a ``LightningDataModule`` or ``LightningModule`` supplies
  ``val_dataloader()``, FLARE calls ``setup("validate")`` on that object, gets a fresh loader
  and calls ``teardown("validate")`` for each standalone request after training. Keep loaders
  passed directly to ``fit()`` or ``flare.patch()`` usable after fit.
  For mutable datasets, persistent workers or different local transforms,
  pass ``eval_dataloader=separate_loader`` to ``flare.patch()`` with an independent dataset instance.
  Supply batches ready for evaluation. FLARE applies device and precision conversion directly.
* FLARE weights batch means by sample count. For ``compute_metrics()``, use batch-first tensors
  with the sample count in the first dimension. FLARE raises an error if those counts conflict
  with each other or with the expected batch size. A custom ``collate_fn`` requires ordered
  batches from a standard ``BatchSampler`` with a known sample count. For other custom
  batching schemes, sequence-first inputs such as
  ``[sequence_length, batch_size]`` or stateful metrics like AUROC, pass
  ``evaluator=my_evaluator`` to ``flare.patch()``. This overrides method discovery.
  Define ``my_evaluator(model, dataloader)`` to iterate over device-ready batches and return
  a dictionary of finite scalar scores for the full dataset. Use fresh state for each model.
  For example, a Hugging Face or vision-language batch can contain ``input_ids`` of shape
  ``(B, L)`` and shared ``position_ids`` of shape ``(1, L)``. For ``B > 1`` the leading dimensions
  disagree. Use ``evaluator=`` and count examples from ``input_ids.shape[0]``.
* For standard DDP batch scoring, supply an unsharded sequential loader with ``drop_last=False``.
  FLARE divides examples among ranks without padding. A full-dataset evaluator runs on rank
  zero with the original loader, including when you pass it to ``trainer.validate()``. Custom
  batches must cover every example exactly once. Avoid collectives in either scoring function.
  Peers wait for rank zero to finish the full pass. Set the process group timeout above the
  longest expected pass, for example ``DDPStrategy(timeout=timedelta(minutes=30))``.
* If you keep your own evaluation callback, leave automatic scoring off or remove the duplicate
  calculation. Send hooks may add metrics but cannot overwrite an automatic score.

**Manual per-round evaluation**

You can also score incoming models with ``on_fl_model_loaded`` and ``on_fl_before_send``.
For single-device and replicated DDP training, rank 0
can run a full, unsharded evaluation loader with a forward pass free of distributed collectives:

.. code-block:: python

    class GlobalModelEval(pl.Callback):
        def __init__(self, val_loader):
            self.val_loader = val_loader  # independent dataset/loader from scheduled val_dataloaders
            self._metrics = None

        def on_fl_model_loaded(self, trainer, pl_module, fl_model):
            self._metrics = None
            if trainer.global_rank != 0 or not flare.is_train():
                return
            devices = [pl_module.device] if pl_module.device.type == "cuda" else []
            training_modes = {m: m.training for m in pl_module.modules()}
            pl_module.eval()
            try:
                with torch.no_grad(), torch.random.fork_rng(devices=devices):
                    # Also save/restore Python, NumPy, MPS, or custom DataLoader generator RNGs if used,
                    # and wrap the forward pass and loss in torch.autocast(...) if matching mixed-precision training.
                    total_loss, total = 0.0, 0
                    for x, y in self.val_loader:
                        x = x.to(device=pl_module.device, dtype=pl_module.dtype)
                        y = y.to(pl_module.device)
                        logits = pl_module(x)
                        loss = F.cross_entropy(logits, y, reduction="sum")
                        total_loss += loss.item()
                        total += y.size(0)
                self._metrics = {"val_loss": total_loss / total} if total else None
            finally:
                for m, mode in training_modes.items():
                    m.training = mode

        def on_fl_before_send(self, trainer, pl_module, fl_model):
            if fl_model is not None and self._metrics is not None:
                fl_model.metrics = self._metrics
                self._metrics = None

Because ``GlobalModelEval`` reports ``val_loss``, configure the server's model selector to match:

* For recipes (e.g., ``FedAvgRecipe``): set ``key_metric="val_loss"`` and ``key_metric_mode="min"`` (the
  default ``key_metric="accuracy"`` ignores ``val_loss``, and setting ``key_metric="val_loss"`` alone
  treats higher loss as better).
* For ``IntimeModelSelector`` directly: set ``IntimeModelSelector(key_metric="val_loss", negate_key_metric=True)``
  (the selector defaults to ``val_accuracy``).

Check ``flare.is_train()`` on rank 0 because ``on_fl_model_loaded`` also fires for evaluate tasks and
a pre-fit ``validate()`` can load the first training model before ``fit()`` starts. Use an independent
validation dataset and loader instance so stateful datasets do not perturb scheduled validation,
preserve module training modes and RNG streams, and wrap the forward pass and loss in ``torch.autocast`` if
matching mixed-precision training. Scoring time inside ``on_fl_model_loaded`` counts toward
time-based ``val_check_interval``; use batch- or epoch-based validation to keep cadence tied to training
progress.

Each received global model is loaded in place, so the optimizer, LR scheduler, AMP scaler and
data position carry over between rounds. Rank 0 sends at the end of the sync batch and receives the
next task at the start of the next batch (or at the end of the epoch, for a sync on an epoch's last
batch), and every rank loads the next global model there. Validation and other callbacks in between
run while the server aggregates. Training ends when the server stops sending training tasks. When the
last sync falls between validation intervals, Lightning skips the last local validation.

This order changes when events are noticed: a shutdown or a pending evaluate task is found only after
the validation that follows a sync, and a validation that stops training (``EarlyStopping``) or raises
does so before the next receive.

**Scoring the final model**

The server creates the last global model after clients send their last updates. To score those
weights, set two options in the PyTorch recipe in ``job.py``. Both default to ``False``.

.. code-block:: python

    from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe

    recipe = FedAvgRecipe(
        model=model,
        min_clients=2,
        train_script="client.py",
        evaluate_final_model=True,
        auto_validate=True,
    )

* ``evaluate_final_model=True`` asks the server to send the final aggregate back for scoring.
* ``auto_validate=True`` lets Lightning step sync answer that request. If a global scorer is
  configured, it also scores the model that starts each training round.

Keep the usual step-sync code in ``client.py``.

.. code-block:: python

    from pytorch_lightning import Trainer
    import nvflare.client.lightning as flare

    trainer = Trainer()
    flare.patch(trainer, sync_every_n_steps=100)
    trainer.fit(model, datamodule=dm)

If your module already uses ``validation_step()`` and has no global scorer, FLARE answers
standalone requests through Lightning's ``trainer.validate()`` after training. Incoming
models are left to your existing callbacks. This path needs validation data, a positive
``limit_val_batches`` and a data module that supports ``setup("validate")`` if one is used.
Log epoch metrics with names matching the server's ``key_metric``. Use ``sync_dist=True``
for scalar values that Lightning should reduce across ranks.

.. note::

   With native Lightning validation, the default DDP sampler can repeat samples to give
   each rank the same number of examples. For example, five samples across two ranks
   can produce six predictions. ``sync_dist=True`` combines the results and still counts
   the repeated sample. When each sample must count exactly once, use ``compute_metrics()``
   with FLARE's unpadded shards or a full-dataset ``evaluator`` on rank zero.

FLARE checks the selected evaluation path at fit startup. Without a usable scorer or
native validation setup, training stops before the first optimizer step. Missing metrics
or empty validation runs also cause an error. Automatic handling supports a single device
and standard DDP with persistent ranks.

Rank 0 sends metrics only. The client waits for the next task or shutdown. A different task stays
pending for your script. The module retains the last evaluated weights. Restore a local
checkpoint if you need the previous weights. See the
:doc:`post-fit evaluation design </design/lightning_post_fit_evaluation>` for the task sequence
and failure handling.

Leave ``auto_validate`` off for fit-per-round clients, which call validation explicitly.
It requires ``sync_every_n_steps`` in ``flare.patch()``. If your step-sync script already
answers validation requests, keep the option off and keep your existing loop.

.. code-block:: python

    trainer.fit(model, datamodule=dm)
    while True:
        evaluate = trainer.global_rank == 0 and flare.is_running() and flare.is_evaluate()
        if not trainer.strategy.broadcast(evaluate, src=0):
            break
        trainer.validate(model, datamodule=dm)

**Training limits**

Once training starts, the server's ``num_rounds`` decides how long training runs. Step mode lifts the
remaining trainer limits, so epochs keep cycling the data until the server stops sending training tasks. A site
that stops on its own (``EarlyStopping``, ``max_time``) sends its open round and leaves without answering
later rounds. When the FedAvg server sends it a task again, that task fails and the job aborts, because the
round can no longer reach ``min_clients`` responses. ``min_clients`` is also the number of sites sampled
per round, so lowering it only avoids the abort while the stopped site is not sampled again. Each site reports N steps per round, so FedAvg weights
sites equally.

LR schedulers that count optimizer steps (warmup and decay, ``StepLR``, ``ExponentialLR``) work unchanged.
A scheduler sized from the trainer's run length, such as ``OneCycleLR`` or ``CosineAnnealingLR`` with
``T_max`` from ``trainer.estimated_stepping_batches``, must be sized for the run the server drives:
``num_rounds * sync_every_n_steps`` optimizer steps. Pass ``num_rounds`` to the training script, for
example as a script argument. ``OneCycleLR`` raises once it is stepped past ``total_steps``, and the
callback logs a warning when training passes the trainer's own limit.

In this mode, ``restore_state`` and ``update_fit_loop`` have no effect. Optimizer state carries
over between rounds only with job lifetime. With task lifetime
(``launch_once=False``) each round starts a fresh optimizer, so step mode gives no benefit over
``max_steps=N`` there.

When the script runs in an external process, set ``shutdown_timeout`` (for example 30 seconds) in the
recipe or ``ScriptRunner``. In step mode the script is still inside ``fit()`` when the job ends, and with
the default of 0 the process is terminated at once, so the DataLoader workers are killed, a traceback is
logged, and code after ``fit()`` does not run. With a timeout, ``fit()`` returns and the script ends normally.

Any callback in ``trainer.callbacks`` can define these hooks, in both modes:

* ``on_fl_receive(trainer, pl_module, fl_model)``: before the received model is loaded. Edits to
  ``fl_model`` change what is loaded, not the copy the Client API keeps for ``DIFF`` transfers.
* ``on_fl_model_loaded(trainer, pl_module, fl_model)``: after it is loaded.
* ``on_fl_before_send(trainer, pl_module, fl_model)``: before the model is sent; ``fl_model`` is
  ``None`` on ranks other than 0.

With Lightning's standard multi-rank ``DDPStrategy``, rank 0 loads the global model and broadcasts
its parameters and persistent buffers directly into each replica. This avoids staging a serialized
copy of the weights on every GPU. If any rank defines ``on_fl_receive`` or ``on_fl_model_loaded``,
NVFlare broadcasts the full model so the hook can access the incoming weights. PyTorch load hooks
and state that cannot be updated in place also use this fallback. Rank 0 logs a warning the first
time a callback falls back to broadcasting the full model. Ordinary nonpersistent TorchMetrics
counters such as those in ``Accuracy`` stay local and allow in-place synchronization. Metrics with
persistent state still require local loading. Large metadata entries consume memory on every rank.

When ``cuda_empty_cache=True`` and ``memory_gc_rounds`` is positive, DDP peers clear their CUDA
cache on the same send schedule as rank 0. This applies to both training modes.

.. list-table:: HuggingFace APIs
   :widths: 25 25 50
   :header-rows: 1

   * - API
     - Description
     - API Doc Link
   * - patch
     - Patches a HuggingFace ``Trainer`` or TRL ``SFTTrainer`` for usage with FLARE.
     - :func:`patch<nvflare.app_opt.hf.api.patch>`
   * - is_running
     - Coordinates the FL loop for a patched HuggingFace trainer.
     - :func:`is_running<nvflare.client.hf.is_running>`

.. list-table:: Metrics Logger
   :widths: 25 25 50
   :header-rows: 1

   * - API
     - Description
     - API Doc Link
   * - SummaryWriter
     - SummaryWriter mimics the usage of Tensorboard's SummaryWriter.
     - :class:`SummaryWriter<nvflare.client.tracking.SummaryWriter>`
   * - WandBWriter
     - WandBWriter mimics the usage of weights and biases.
     - :class:`WandBWriter<nvflare.client.tracking.WandBWriter>`
   * - MLflowWriter
     - MLflowWriter mimics the usage of MLflow.
     - :class:`MLflowWriter<nvflare.client.tracking.MLflowWriter>`


Working Examples
================

For complete working examples across different frameworks:

* PyTorch: :github_nvflare_link:`hello-pt <examples/hello-world/hello-pt>`
* NumPy: :github_nvflare_link:`hello-numpy <examples/hello-world/hello-numpy>`
* PyTorch Lightning: :github_nvflare_link:`hello-lightning <examples/hello-world/hello-lightning>`
* TensorFlow: :github_nvflare_link:`hello-tf <examples/hello-world/hello-tf>`
* HuggingFace Trainer: :github_nvflare_link:`hello-huggingface <examples/hello-world/hello-huggingface>`
* Multi-GPU/multi-node Slurm: :github_nvflare_link:`LLM-HF <examples/advanced/llm_hf/MULTINODE.md>`
* Independently managed trainer: :github_nvflare_link:`Client API Attach <examples/advanced/client-api-attach>`

Each example includes a training entry point (for example, ``client.py`` or an externally managed ``trainer.py``) and a
Job Recipe definition (``job.py``).

Learn More
==========

* :ref:`job_recipe` - How to define and run FL jobs with your training script
* :ref:`client_api` - Programming Guide with detailed examples and technical details
* :ref:`hf_client_api` - HuggingFace Trainer integration guide
* :ref:`client_api_attach` - Connect a trainer owned by an external system
* :mod:`nvflare.client.api` - Complete API reference documentation
* :mod:`nvflare.app_opt.lightning.api` - PyTorch Lightning integration

.. toctree::
   :hidden:

   hf_client_api
   /design/lightning_step_sync
   /design/lightning_post_fit_evaluation
