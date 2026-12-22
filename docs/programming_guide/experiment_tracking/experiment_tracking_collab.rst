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
can be local or remote. For TensorBoard, use ``"tensorboard"``. For Weights
& Biases (W&B), use ``"wandb"`` and supply ``project``, ``name`` and ``job_type``
in ``tracking_config["wandb_args"]``, as in the
:github_nvflare_link:`two-client example <examples/advanced/collab/experiment_tracking>`.
Let W&B generate a separate run ID for each site.

.. important::

   By default, this call now forwards **all standard client analytics** to
   the server, including text, parameters and tags from other FLARE writers.
   Review :ref:`collab_tracking_migration` before running an existing job.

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
   ``log_metrics``, One scalar per key, Individual metrics, History
   ``log_scalars``, Grouped scalars, Individual metrics, History
   "``log_param``, ``log_params``", "Numbers as scalars, strings as text", Run parameters, History
   ``log_text``, Text summary, Text artifact, Unsupported
   "``set_tag``, ``set_tags``", Unsupported, Run tags, Unsupported

Use a nonnegative integer ``step`` to align measurements across sites.
Scalars require a step. For metrics without a step, TensorBoard and MLflow
use step 0. W&B uses the current step, keeps the last value per key at that
step and skips late records for earlier steps.

For ``log_text(text, artifact_file_path)``, use a run-relative path such as
``notes/method.txt``. For lower-level control, ``collab.log(key, value, data_type)``
accepts a backend-supported ``AnalyticsDataType`` other than ``MODEL``.

Delivery is best effort. If a site's W&B queue fills (1,024 tasks), FLARE
warns once and drops new records for that site until space is available.
