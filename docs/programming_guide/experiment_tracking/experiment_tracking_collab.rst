.. _experiment_tracking_collab:

#######################################
Experiment Tracking with the Collab API
#######################################

Use ``collab.log_scalar`` in a published trainer method or in the coordinator's
``@collab.main`` method. For example, to plot loss against the training round,
log the loss in the method that computes it.

.. code-block:: python

   from nvflare.collab import collab

   collab.log_scalar("train/loss", loss, step=round_number)

Supply a nonempty tag, a numeric scalar and a nonnegative integer step.
For tags that work across all three backends, use letters, numbers, underscores
and slashes, such as ``validation/accuracy``. Each backend enforces its own
naming rules.

Returning a loss lets the coordinator use it in a calculation. Only the
logging call creates a tracking event. For example, after computing the
mean of the clients' losses, the coordinator can record its own series.

.. code-block:: python

   collab.log_scalar("federated/mean_loss", mean_loss, step=round_number)

Choose where to record metrics
==============================

To compare the client losses with the coordinator's mean in TensorBoard,
configure your :ref:`CollabRecipe <collab_api>` before execution or export.

.. code-block:: python

   from nvflare.recipe import add_experiment_tracking

   add_experiment_tracking(recipe, "tensorboard", forward_client_metrics=True)

On a new Collab recipe, the default ``forward_client_metrics=False``
leaves client losses off the server dashboard. The coordinator can still
compute and log the mean from the replies.

.. list-table::
   :header-rows: 1

   * - Arguments after ``recipe, "tensorboard"``
     - Server records
     - Each client records
   * - Defaults
     - Coordinator mean
     - Nothing
   * - ``forward_client_metrics=True``
     - Client losses and coordinator mean
     - Nothing
   * - ``client_side=True, server_side=False``
     - Nothing
     - Its own loss
   * - ``client_side=True``
     - Coordinator mean
     - Its own loss
   * - ``client_side=True, forward_client_metrics=True``
     - Client losses and coordinator mean
     - Its own loss

See the :ref:`Recipe API reference <recipe_tracking_options>` for all
flag combinations and their requirements.

To select sites, call ``recipe.set_per_site_config(...)`` immediately after
creating the recipe. Then pass ``clients=["site-1"]``, for example, to
``add_experiment_tracking``. This selects where the call adds client receivers,
forwarding or both.

Forwarding sends the selected clients' ``collab.log_scalar`` events to
subscribed server receivers. Existing analytics routes remain active.
Only log values approved for the destination. Keep credentials at the
receiving site.

On Collab recipes, MLflow and W&B record the coordinator's
``collab.log_scalar`` events by default. To collect client scalars without
the coordinator's series, set ``forward_client_metrics=True`` and add
``"track_server": False`` to ``tracking_config``. For W&B, keep the required
``wandb_args`` dictionary in the same configuration.

If you customize the server receiver's ``events`` list, include
``collab_log_scalar`` for coordinator scalars and ``fed.collab_log_scalar``
for forwarded ones. When both forwarding and client receivers are enabled,
the explicit list applies to the server and the clients listen for local events.

Check the recorded series
=========================

Delivery and storage are best effort. Check receiver logs and the saved
series, including the last step. Overlapping subscriptions can write duplicate
points. With W&B, use increasing steps at each site. The receiver combines
tags for the same step and skips late records for earlier steps. Let W&B
generate a separate run ID for each site. A fixed ID shared by multiple
workers can mix their histories.

Each W&B worker can queue up to 1,024 pending tasks. When the queue fills,
the receiver warns once for that site and drops new records until space
becomes available.

The :github_nvflare_link:`two-client Collab example <examples/advanced/collab/experiment_tracking>`
shows the same workload with TensorBoard, job-local MLflow and offline W&B.
