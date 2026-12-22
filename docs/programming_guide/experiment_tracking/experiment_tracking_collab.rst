.. _experiment_tracking_collab:

#######################################
Experiment Tracking with the Collab API
#######################################

To compare client and coordinator metrics in MLflow, enable tracking on
your :ref:`CollabRecipe <collab_api>` before you run or export it.

.. code-block:: python

   from nvflare.recipe import add_experiment_tracking

   add_experiment_tracking(recipe, "mlflow")

The FLARE server records each site's logs separately. The tracking backend
can be local or remote. See the
:github_nvflare_link:`two-client example <examples/advanced/collab/experiment_tracking>`
for TensorBoard, MLflow and Weights & Biases (W&B) setup.

.. important::

   Starting in 2.10, this call forwards **all standard client analytics** to the
   server by default, including text, parameters and tags from other FLARE
   writers. Review :ref:`collab_tracking_migration` before running an existing job.

In a trainer's ``@collab.publish`` method, log each client's loss.

.. code-block:: python

   from nvflare.collab import collab

   collab.log_scalar("train/loss", loss, step=step)

To track a mean, compute it from the client replies in the coordinator's
``@collab.main`` method and log it explicitly.

.. code-block:: python

   collab.log_metric("federated/mean_loss", sum(losses) / len(losses), step=step)

.. csv-table::
   :header: "Collab calls", "TensorBoard", "MLflow", "W&B"

   "``log_metric``, ``log_scalar``", Scalar, Metric, History
   "``log_metrics``, ``log_scalars``", Grouped scalars, Individual metrics, History
   "``log_param``, ``log_params``", "Numbers as scalars, strings as text", Run parameters, History
   ``log_text``, Text summary, Text artifact, Unsupported
   "``set_tag``, ``set_tags``", Unsupported, Run tags, Unsupported

Use a nonnegative integer ``step`` to align measurements across sites.
A step is required for scalars and optional for metrics.
For ``log_text(text, artifact_file_path)``, use a run-relative path such as
``notes/method.txt``. For lower-level control, ``collab.log(key, value, data_type)``
accepts any FLARE ``AnalyticsDataType`` except ``MODEL``.

Delivery is best effort. W&B combines values at the same step and skips
late records for earlier steps. If a site's W&B queue fills (1,024 tasks),
FLARE warns once and drops new records for that site until space is available.
