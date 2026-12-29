.. _experiment_tracking_apis:

########################
Experiment Tracking APIs
########################

.. figure:: ../../resources/experiment_tracking_diagram.png
    :height: 500px

To track training metrics such as accuracy or loss or AUC, we need to log these metrics with one of the experiment tracking systems.
Here we will discuss the following topics:

- Logging metrics with MLflow, TensorBoard, or Weights & Biases
- Streaming metrics to the FL server
- Streaming to FL clients

Logging metrics with MLflow, TensorBoard, or Weights & Biases
=============================================================

Integrate MLflow logging to efficiently stream metrics to the MLflow server with just three lines of code:

.. code-block:: python

  from nvflare.client.tracking import MLflowWriter

  mlflow = MLflowWriter()

  mlflow.log_metric("loss", running_loss / 2000, global_step)

In this setup, we use ``MLflowWriter`` instead of using the MLflow API directly.
This abstraction is important, as it enables users to flexibly redirect your logging metrics to any destination, which we discuss in more detail later.

The use of MLflow, TensorBoard, or Weights & Biases syntax will all work to stream the collected metrics to any supported experiment tracking system.
Choosing to use TBWriter, MLflowWriter, or WandBWriter is user preference based on your existing code and requirements.

- ``MLflowWriter`` uses the Mlflow API operation syntax ``log_metric()``
- ``TBWriter`` uses the TensorBoard SummaryWriter operation ``add_scalar()``
- ``WandBWriter`` uses the Weights & Biases API operation ``log()``

Here are the APIs:

.. code-block:: python

  class TBWriter(LogWriter):
    def add_scalar(self, tag, scalar_value, global_step=None, walltime=None,
                   new_style=False, double_precision=False, **kwargs):
    def add_scalars(self, main_tag, tag_scalar_dict, global_step=None, walltime=None, **kwargs):


  class WandBWriter(LogWriter):
    def log(self, metrics: Dict[str, float], step: Optional[int] = None):


  class MLflowWriter(LogWriter):
      def log_param(self, key: str, value: any) -> None:
      def log_params(self, values: dict) -> None:
      def log_metric(self, key: str, value: float, step: Optional[int] = None) -> None:
      def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
      def log_text(self, text: str, artifact_file_path: str) -> None:
      def set_tag(self, key: str, tag: any) -> None:
      def set_tags(self, tags: dict) -> None:


``TBWriter`` and ``nvflare.client.tracking.SummaryWriter`` accept the PyTorch
TensorBoard scalar argument names and positional order shown above. Existing
FLARE keywords remain supported: ``scalar`` for ``scalar_value``, and ``tag`` /
``scalars`` for ``main_tag`` / ``tag_scalar_dict``. Supplying both an argument and
its legacy alias raises ``TypeError``. The writers also validate scalar options
before sending a record: ``walltime`` must be ``None`` or a real numeric scalar
(booleans are rejected), and ``new_style`` / ``double_precision`` must be booleans.
Real numeric timestamps, including NumPy integer and floating-point scalars and
``decimal.Decimal`` values, are converted to Python ``float`` values for transport.
Invalid option types raise ``TypeError`` in the calling process.
Explicit ``False`` format flags and ``walltime=None`` are preserved in analytics
records. Omitted options remain absent so custom receivers can apply their own
defaults.

With ``TBAnalyticsReceiver``, ``walltime`` overrides the event timestamp in
seconds since the epoch. For ``add_scalar``, ``new_style=True`` writes a tensor
summary; adding ``double_precision=True`` stores that tensor as float64.
``double_precision`` has no effect when ``new_style=False``. The writers'
``flush()`` methods are compatibility no-ops; the receiver flushes and closes its
event files when the run ends.

For records from generic logging APIs or older senders, ``TBAnalyticsReceiver``
validates each incoming scalar option independently. An invalid option produces a
warning and uses its default, so invalid timestamp metadata does not drop the
metric or discard valid formatting options.

After you've modified the training code, you can use the NVFlare's job configuration to configure the system to stream the logs appropriately.

Streaming metrics to FL server
==============================

All metric key values are captured as events, with the flexibility to stream them to the most suitable destinations.
Let's add the ``ConvertToFedEvent`` to convert these metrics events to federated events so they will be sent to the server.

Add this component to config_fed_client.json:

.. code-block:: json

    {
        "id": "event_to_fed",
        "path": "nvflare.app_common.widgets.convert_to_fed_event.ConvertToFedEvent",
        "args": {"events_to_convert": ["analytix_log_stats"], "fed_event_prefix": "fed."}
    }

``ClientAPIExecutor`` carries Client API log records in all three execution
modes. With ``execution_mode="in_process"``, add ``ConvertToFedEvent`` as shown
above to forward local analytics events to the server. The
``external_process`` and ``attach`` backends forward the same records as
federated analytics events directly; they do not require a separate
``MetricRelay``, metrics ``CellPipe``, or ``ExternalConfigurator``.


On the server, configure the experiment tracking system in ``config_fed_server.json`` using one of the following receivers.
Note that any of the receivers can be used regardless of the which writer is used.

- ``MLflowReceiver`` for MLflow
- ``TBAnalyticsReceiver`` for TensorBoard
- ``WandBReceiver`` for Weights & Biases

For example, here we add the ``MLflowReceiver`` component to the components configuration array:

.. code-block:: json

  {
    "id": "mlflow_receiver",
    "path": "nvflare.app_opt.tracking.mlflow.mlflow_receiver.MLflowReceiver",
    "args": {
      "kw_args": {
        "experiment_name": "hello-pt-experiment",
        "run_name": "hello-pt-with-mlflow",
        "experiment_tags": {
          "mlflow.note.content": "markdown for the experiment"
        },
        "run_tags": {
          "mlflow.note.content": "markdown describes details of experiment"
        }
      },
      "artifact_location": "artifacts"
    }
  }

Notice the ``args`` are user defined, such as tracking_uri, experiment_name, tags etc., and will be specific to which receiver is configured.

When a study has a configured endpoint, the receiver uses it automatically
and lets the tracking backend select the artifact location.
For other jobs, ``tracking_uri=None`` creates ``mlflow.db`` in the receiving site's
job result directory. An explicit job-local SQLite database must resolve
inside that directory. Job-local artifact paths must stay inside the job run
directory. A FileStore backend requires a site-configured study endpoint.
If the installed MLflow version requires FileStore opt-in, set
``MLFLOW_ALLOW_FILE_STORE=true`` in the receiving process's environment.

For job-local tracking, use a named experiment when the built-in ``Default``
experiment's artifact location is outside the job directory. Set
``kw_args["experiment_name"]`` to a new name or let NVFlare choose one.

Site operators configure a single endpoint per study in ``local/resources.json``
or its ``resources.json.default`` fallback.

.. code-block:: json

  {
    "mlflow_study_tracking_uris": {
      "cardiology": "https://mlflow.example.com:5000"
    }
  }

Apply this setting at each site that runs a receiver. Job authors use
``add_experiment_tracking(recipe, "mlflow")`` and submit the job under the study.
An explicit job URI must match the study endpoint exactly. Job configuration
and MLflow environment variables cannot authorize other backends. Configure
only backends trusted with the site's credentials, tracking data, and artifacts.


You can change other arguments such as the experiment name, run name, tags
(including Markdown descriptions), and the artifact location for job-local tracking.

Start the MLflow server with one of the following commands:

::

  mlflow server --host 127.0.0.1 --port 5000

::

  mlflow ui -port 5000


.. _streaming_metrics_to_clients:

Streaming metrics to FL clients
===============================

If streaming metrics to the FL server isn't preferred due to privacy or other concerns, users can alternatively stream metrics to the FL client.
In such cases, there's no need to add the ``ConvertToFedEvent`` component on the client side.
If you exported the job from a recipe, remove the ``event_to_fed`` component from the client configuration when it is present.
FedAvg-style recipes add it even without ``add_experiment_tracking()``, and it sends metrics to the server.
Additionally, since we're not streaming to the server side, there's no requirement to configure receivers in the server configuration.

Instead to receive records on the client side, configure the metrics receiver in the client configuration instead of the server configuration.

For example, in the TensorBoard configuration, add this component to ``config_fed_client.json``:

.. code-block:: json

  {
    "id": "tb_analytics_receiver",
    "path": "nvflare.app_opt.tracking.tb.tb_receiver.TBAnalyticsReceiver",
    "args": {"events": ["analytix_log_stats"]}
  }

Note that the ``events`` argument is ``analytix_log_stats``, not ``fed.analytix_log_stats``, indicating that this is a local event.

``ClientAPIExecutor(execution_mode="in_process")`` emits local
``analytix_log_stats`` events, so the client-side receiver can consume them
directly. Out-of-process backends emit federated analytics events for server-side
receivers instead.
