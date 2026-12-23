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

Trainers and coordinators use the same four logging methods.
In a trainer's ``@collab.publish`` method, record the loss each round.

.. code-block:: python

   from nvflare.collab import collab

   collab.log_metric("train/loss", loss, step=step)

In the coordinator's ``@collab.main`` method, compute statistics from
the client replies and log them together.

.. code-block:: python

   mean_loss = sum(losses) / len(losses)
   collab.log_metrics({"federated/mean_loss": mean_loss, "federated/max_loss": max(losses)}, step=step)

Both metric methods require a nonnegative integer ``step`` passed by keyword.
At each site, ``log_metric()`` and ``log_metrics()`` write to the same series
for a given key. Use distinct keys such as ``train/loss`` and ``validation/loss``.
W&B keeps the last value per key at each step and skips late records for
earlier steps.

Log run settings once with ``collab.log_param("rounds", 6)`` or
``collab.log_params({"objective": "squared_error", "update_fraction": 0.5})``.
MLflow stores parameters on the run. TensorBoard displays numbers as
scalars and strings as text. W&B includes them in the run history.

Delivery is best effort. If a site's W&B queue fills (1,024 tasks), FLARE
warns once and drops new records for that site until space is available.
