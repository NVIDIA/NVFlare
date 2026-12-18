.. _experiment_tracking_collab:

#######################################
Experiment Tracking with the Collab API
#######################################

Use the same tracking calls in a published trainer method and the
coordinator's ``@collab.main`` method. FLARE takes the site name from the
active Collab call. You supply the step for time series.

Choose where to record client data
==================================

Configure your :ref:`CollabRecipe <collab_api>` before execution or export.
For example, to compare sites in MLflow, run a receiver on the FLARE server.

.. code-block:: python

   from nvflare.recipe import add_experiment_tracking

   add_experiment_tracking(recipe, "mlflow", client_metrics="server")

* ``client_metrics="server"`` adds or reuses forwarding from the clients.
  The server receiver records each site's analytics separately and also
  handles records that the coordinator logs explicitly. If a client has
  the same name as the project, its records keep the client name and the
  coordinator uses the reserved name ``server``.
* ``client_metrics="client"`` installs a receiver at each client to handle
  its local events. This choice adds no forwarding or server receiver.

Either receiver can write to a remote tracking service. Forwarding carries
**all standard analytics events** from the selected sites, including text,
parameters and records from other writers. Existing routes stay active.
Only log data approved for those destinations. Keep credentials at the
receiving site and out of the job configuration.

Log a run
=========

In a trainer, record the settings once and log the measurements each step.
This example uses MLflow to store the run tags and the text artifact.

.. code-block:: python

   from nvflare.collab import collab

   if step == 0:
       collab.log_params({"optimizer": "sgd", "learning_rate": 0.01})
       collab.set_tag("split", "validation")
       collab.log_text("Validation after each local epoch.", "notes/protocol.txt")
   collab.log_metrics({"validation/loss": loss, "validation/accuracy": accuracy}, step=step)

Returning a loss to the coordinator lets it use the value in a calculation.
The reply travels independently of tracking, even with client receivers.
To plot the mean, compute it in the coordinator and log it explicitly.

.. code-block:: python

   collab.log_scalar("federated/mean_loss", mean_loss, step=step)

Choose records for your backend
===============================

Collab uses the same analytics records as the :ref:`Client API writers
<experiment_tracking_apis>`. A receiver stores the types its backend supports.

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

Use ``collab.log_metric("loss", loss, step=step)`` for one value and
``collab.log_metrics(metrics, step=step)`` for a dictionary. To name a
TensorBoard group, use ``collab.log_scalars("validation", metrics, step=step)``.
Both scalar helpers require a nonnegative integer step. Pass an explicit
step to the metric helpers as well to align sites on the same axis.

Use ``collab.log_param("optimizer", "sgd")`` for a single setting and
``collab.set_tags({"split": "validation", "model": "linear"})`` for several
MLflow tags. For ``log_text(text, artifact_file_path)``, supply a file path
relative to the MLflow run's artifact directory. Use forward slashes and
omit parent references, absolute paths and URLs. TensorBoard uses this
path as the text summary tag.

For lower-level control, ``collab.log(key, value, data_type, **kwargs)``
accepts an ``AnalyticsDataType`` from ``nvflare.apis.analytix`` and the
options for that record type, such as ``global_step``. Choose a type the
receiver can store. Collab rejects ``AnalyticsDataType.MODEL``. Keep model
payloads and secrets out of tracking records.

Customize the receivers
=======================

On a new Collab recipe, omitting ``client_metrics`` installs only a server
receiver, so you can record coordinator results without adding forwarding.
Add ``client_side=True`` to keep training details in client receivers and
record coordinator results separately. To record client events at both
destinations, call the helper once with each ``client_metrics`` choice.
See :ref:`per-site tracking options <recipe_tracking_options>`.

The local event is ``analytix_log_stats``. Forwarding sends
``fed.analytix_log_stats``. With default subscriptions, Collab enables
coordinator tracking for MLflow and W&B. To receive just client records
at the server, set ``"track_server": False`` in ``tracking_config`` for
these backends. If you customize ``events``, include the local event and
set ``"track_server": True`` to record the coordinator as well.

Check the recorded results
==========================

Delivery and storage are best effort. Check receiver logs and the saved
records, including the last step. Overlapping subscriptions can write duplicate
points. With W&B, use increasing steps at each site. The receiver combines
values for the same step and skips late records for earlier steps. Let W&B
generate a separate run ID for each site. A fixed ID shared by multiple
workers can mix their histories.

Each W&B worker can queue up to 1,024 pending tasks. When the queue fills,
the receiver warns once for that site and drops new records until space
becomes available.

The :github_nvflare_link:`two-client Collab example <examples/advanced/collab/experiment_tracking>`
shows both receiver choices with TensorBoard, job-local MLflow and offline W&B.
