.. _experiment_tracking_mlflow:

FL Experiment Tracking with MLflow
==================================

Introduction
-------------

This example trains a PyTorch image classifier with one server and two clients.
The clients stream metrics to the server as NVFlare events. The server buffers
the events and records the metrics in MLflow.

Adding MLflow Logging to Configurations
------------------------------------------------

The job recipe and client training script are in the example directory.

- :github_nvflare_link:`job.py <examples/advanced/experiment-tracking/mlflow/hello-pt-mlflow/job.py>`
- :github_nvflare_link:`client.py <examples/advanced/experiment-tracking/mlflow/hello-pt-mlflow/client.py>`

The recipe enables server-side tracking with ``add_experiment_tracking(recipe, "mlflow")``.
In ``client.py``, :class:`MLflowWriter<nvflare.app_opt.tracking.mlflow.mlflow_writer.MLflowWriter>`
records metrics such as ``local_accuracy`` as ``analytix_log_stats`` events.
:class:`ConvertToFedEvent<nvflare.app_common.widgets.convert_to_fed_event.ConvertToFedEvent>`
forwards them as ``fed.analytix_log_stats`` events to the server, where
:class:`MLflowReceiver<nvflare.app_opt.tracking.mlflow.mlflow_receiver.MLflowReceiver>`
writes them to the configured MLflow backend.

Run the Example
---------------

Set up and activate an NVIDIA FLARE Python environment as described in
:ref:`getting_started`. From the directory where you want to clone NVFlare,
install the example's dependencies, download CIFAR-10, and start the simulator.

.. code-block:: shell

   git clone https://github.com/NVIDIA/NVFlare.git
   cd NVFlare/examples/advanced/experiment-tracking/mlflow/hello-pt-mlflow
   python3 -m pip install -r ../requirements.txt
   (cd ../.. && ./prepare_data.sh)
   python3 job.py


Viewing the MLflow UI
---------------------------------
The simulator prints the results directory when the job finishes. By default,
the server creates ``mlflow.db`` under
``/tmp/nvflare/jobs/workdir/fedavg_mlflow/server``. If you used a different
workspace, search its server directory. Use the absolute path returned by
``find`` in the SQLite URI.

.. code-block:: shell

   find /tmp/nvflare/jobs/workdir/fedavg_mlflow/server -type f -name mlflow.db
   mlflow ui --backend-store-uri "sqlite:////absolute/path/to/mlflow.db"

Open the address printed by ``mlflow ui`` to view the recorded metrics.
For a site-configured HTTP or HTTPS tracking endpoint, open that service's UI.
For a site-configured local SQLite or FileStore backend, run ``mlflow ui``
from a host that can access the store. Pass the configured URI as
``--backend-store-uri``. For example, use this command for a site-configured
SQLite database.

.. code-block:: shell

   mlflow ui --backend-store-uri "sqlite:////srv/mlflow/tracking.db"

For a FileStore backend, use its configured ``file:`` URI. If the installed
MLflow version requires FileStore opt-in, set ``MLFLOW_ALLOW_FILE_STORE=true``
in the UI process's environment.

.. code-block:: shell

   MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri "file:///srv/mlflow/mlruns"

The full source code for this exercise can be found in
:github_nvflare_link:`examples/advanced/experiment-tracking/mlflow <examples/advanced/experiment-tracking/mlflow>`.
