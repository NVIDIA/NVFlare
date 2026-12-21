.. _experiment_tracking_collab:

#######################################
Experiment Tracking with the Collab API
#######################################

Use the same logging calls in trainers and coordinators. Each site's
records appear separately in TensorBoard, MLflow or Weights & Biases (W&B).

Log a run
=========

To compare sites in MLflow, enable tracking on your
:ref:`CollabRecipe <collab_api>` before execution or export.

.. code-block:: python

   from nvflare.recipe import add_experiment_tracking

   add_experiment_tracking(recipe, "mlflow")

The FLARE server collects client records and logs the coordinator's own
measurements. For TensorBoard, use ``"tensorboard"``. For W&B, use ``"wandb"``
and supply ``wandb_args`` with ``project``, ``name`` and ``job_type`` in
``tracking_config``. See the
:github_nvflare_link:`two-client example <examples/advanced/collab/experiment_tracking>`
for all three backends.

.. important::

   Starting in 2.10, the default setup forwards **all standard client analytics**
   to the server, including text, tags and parameters from other FLARE writers.
   Review :ref:`collab_tracking_migration` before running an existing job.
   Jobs that omit tracking keep their existing routes.

In a published trainer method, record settings once and measurements each step.

.. code-block:: python

   from nvflare.collab import collab

   if step == 0:
       collab.log_params({"optimizer": "sgd", "learning_rate": 0.01})
       collab.set_tag("split", "validation")
       collab.log_text("Validation after each local epoch.", "notes/protocol.txt")
   collab.log_metrics({"validation/loss": loss, "validation/accuracy": accuracy}, step=step)

Returning a loss in a training reply creates no tracking event. To plot the
mean, compute it from the replies in the coordinator's ``@collab.main``
method and log it explicitly.

.. code-block:: python

   collab.log_metric("federated/mean_loss", sum(losses) / len(losses), step=step)

If a client shares the project's name, the client keeps its name and the
coordinator uses ``server``.

Choose records for your backend
===============================

.. list-table::
   :header-rows: 1

   * - Collab calls
     - TensorBoard
     - MLflow
     - W&B
   * - ``log_metric``, ``log_scalar``
     - Scalar
     - Metric
     - History
   * - ``log_metrics``, ``log_scalars``
     - Grouped scalars
     - Individual metrics
     - History
   * - ``log_param``, ``log_params``
     - Numbers as scalars, strings as text
     - Run parameters
     - History
   * - ``log_text``
     - Text summary
     - Text artifact
     - Unsupported
   * - ``set_tag``, ``set_tags``
     - Unsupported
     - Run tags
     - Unsupported

Use ``collab.log_scalar("loss", loss, step=step)`` for a single series or
``collab.log_scalars("validation", metrics, step=step)`` to name a TensorBoard
group. Both require a nonnegative integer step. Steps are optional for
``log_metric`` and ``log_metrics``. Supply them to align sites on the same axis.

For ``log_text(text, artifact_file_path)``, use a run-relative POSIX path
without absolute paths, parent references or URL components. TensorBoard
uses the path as the text summary tag.

For lower-level control, ``collab.log(key, value, data_type, **kwargs)``
accepts an ``AnalyticsDataType`` from ``nvflare.apis.analytix`` and record
options such as ``global_step``. Collab rejects ``AnalyticsDataType.MODEL``.

Delivery is best effort. Check the saved records through the last step.
W&B combines values at the same step and skips late records for earlier
steps. Let W&B generate separate run IDs for each site.

Each W&B worker queues up to 1,024 pending tasks. If a worker falls behind
and its queue fills, FLARE warns once for that site and drops new records
until space is available. Other sites continue logging independently.
