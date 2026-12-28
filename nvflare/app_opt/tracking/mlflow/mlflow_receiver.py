# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import pathlib
import time
import timeit
from typing import Dict, List, Optional
from urllib.parse import unquote, urlsplit

from mlflow.entities import Metric, Param, RunTag
from mlflow.tracking.client import MlflowClient
from mlflow.utils.file_utils import local_file_uri_to_path

from nvflare.apis.analytix import ANALYTIC_EVENT_TYPE, AnalyticsData, AnalyticsDataType, LogWriterName, TrackConst
from nvflare.apis.dxo import from_shareable
from nvflare.apis.fl_constant import EventScope, FLContextKey, ProcessType, ReservedKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.job_def import JobMetaKey, get_job_meta_study
from nvflare.apis.shareable import Shareable
from nvflare.app_common.utils.file_utils import resolve_path_under_root
from nvflare.app_common.widgets.streaming import AnalyticsReceiver

DEFAULT_RUN_NAME = "FLARE FL Run"
_BUFFER_TYPES = (AnalyticsDataType.METRICS, AnalyticsDataType.PARAMETERS, AnalyticsDataType.TAGS)


class MlflowConstants:
    EXPERIMENT_TAG = "experiment_tag"
    RUN_TAG = "run_tag"
    EXPERIMENT_NAME = "experiment_name"


def get_current_time_millis():
    return int(round(time.time() * 1000))


def _get_job_name_from_fl_ctx(fl_ctx: FLContext, default=None):
    # TODO: it might be good to have a function in fl_context to get the job name
    job_meta = fl_ctx.get_prop(ReservedKey.JOB_META)
    if job_meta and isinstance(job_meta, dict):
        return job_meta.get(JobMetaKey.JOB_NAME, default)
    return default


def _validate_artifact_path(path: str) -> None:
    """Require a run-relative POSIX file path usable by both local and remote artifact stores."""
    if not isinstance(path, str):
        raise TypeError("artifact path must be a string")
    # A receiver may pass this path to a filesystem or append it to an HTTP endpoint.
    if (
        any(part.rstrip(" ") in ("", ".", "..") for part in path.split("/"))
        or any(char in path for char in "\\:?#")
        or not path.isprintable()
        or unquote(path) != path
    ):
        raise ValueError("artifact path must be a relative POSIX file path without traversal or URL components")


class MLflowReceiver(AnalyticsReceiver):
    def __init__(
        self,
        tracking_uri: Optional[str] = None,
        kw_args: Optional[dict] = None,
        artifact_location: Optional[str] = None,
        events: Optional[List[str]] = None,
        buffer_flush_time=1,
        track_server: bool = False,
    ):
        """Record analytics from clients and optionally the coordinator in separate MLflow runs.

        Args:
            tracking_uri (Optional[str], optional): MLflow tracking server URI. When this is not specified, metrics
                go to the study's site-configured endpoint or to a local SQLite database in the job result directory.
                An explicit URI must match the configured study endpoint, or identify a job-local SQLite database when a study
                endpoint is absent. Remote tracking servers must be started before running the job. Defaults to None.
            kw_args (Optional[dict], optional): keyword arguments:
                "experiment_name" (str): Specifies the experiment name. If not specified, the default name of "FLARE FL Experiment" will be used.
                "run_name" (str): Specifies the run name
                "experiment_tags" (dict, optional): Tags used when creating the MLflow experiment.
                "mlflow.note.content" is a special MLflow tag. When provided, it displays as experiment
                description field on the MLflow UI. You can use Markdown syntax for the description.
                "run_tags" (dict, optional): Tags used when creating the MLflow run. "mlflow.note.content" is a special MLflow tag.
                When provided, it displays as run description field on the MLflow UI.
                You can use Markdown syntax for the description.
            artifact_location (Optional[str], optional): Relative artifact location for job-local tracking.
                A configured study backend uses its own artifact location. Currently only text is supported.
            events (optional, List[str]): A list of events that this receiver will handle.
            track_server: Start a coordinator run on its first supported local record. Defaults to False.
            buffer_flush_time (int, optional): The time in seconds between deliveries of event data to the MLflow tracking server. The
                data is buffered and then delivered to the MLflow tracking server in batches, and
                the buffer_flush_time controls the frequency of the sending. By default, the buffer
                flushes every second. You can reduce the time to a fraction of a second if you prefer
                less delay. Keep in mind that reducing the buffer_flush_time will potentially cause high
                traffic to the MLflow tracking server, which in some cases can actually cause more latency.
        """
        if not isinstance(tracking_uri, (str, type(None))):
            raise ValueError("tracking_uri needs to be either None or str")
        if not isinstance(track_server, bool):
            raise TypeError("track_server must be a bool")
        self.track_server = track_server
        if events is None and not track_server:
            events = ["fed." + ANALYTIC_EVENT_TYPE]
        super().__init__(events=events)
        self.artifact_location = artifact_location if artifact_location is not None else "artifacts"

        self.kw_args = kw_args if kw_args else {}
        self.tracking_uri = tracking_uri
        self._site_approved_tracking_uri = False
        self._job_id_tag = None
        self.mlflow_clients: Dict[str, MlflowClient] = {}
        self.experiment_id = None
        self.run_ids = {}
        self._failed_starts = set()
        self.buffer = {}
        self.time_start = 0
        self.time_since_flush = 0
        self.buffer_flush_time = buffer_flush_time

    def _get_tracking_uri(self, fl_ctx: FLContext):
        self._site_approved_tracking_uri = False
        workspace = fl_ctx.get_workspace()
        job_id = fl_ctx.get_job_id()
        result_root = os.path.realpath(workspace.get_result_root(job_id))
        job_uri = self.tracking_uri or None
        site_uri = self._get_study_tracking_uri(fl_ctx, workspace)
        if site_uri is not None:
            if job_uri is not None and job_uri != site_uri:
                raise ValueError("tracking_uri conflicts with the site's MLflow endpoint for this study")
            self._site_approved_tracking_uri = True
            return site_uri

        if job_uri is None:
            mlflow_db = resolve_path_under_root(result_root, "mlflow.db", "MLflow database")
            return self._sqlite_uri(mlflow_db)

        uri = urlsplit(job_uri)
        if not job_uri.startswith("sqlite:///") or uri.query or uri.fragment or uri.netloc:
            raise ValueError("tracking_uri must use job-local SQLite or a backend configured for the study")
        path = unquote(job_uri[len("sqlite:///") :], errors="strict")
        if path in ("", ":memory:"):
            raise ValueError("tracking_uri must specify a job-local database path")

        # SQLAlchemy decodes SQLite URL paths. Check that destination and encode
        # the canonical path once so the driver opens the exact path we checked.
        relative_path = os.path.relpath(os.path.abspath(path), result_root)
        path = resolve_path_under_root(result_root, relative_path, "tracking_uri")
        return self._sqlite_uri(path)

    @staticmethod
    def _sqlite_uri(path):
        from sqlalchemy.engine import URL, make_url

        uri = URL.create("sqlite", database=path).render_as_string()
        if make_url(uri).database != path:
            raise ValueError("tracking_uri cannot represent the validated SQLite database path")
        return uri

    @staticmethod
    def _get_study_tracking_uri(fl_ctx: FLContext, workspace):
        resources_file = workspace.get_resources_file_path()
        resources = {}
        if resources_file and os.path.isfile(resources_file):
            with open(resources_file) as f:
                resources = json.load(f)
        if not isinstance(resources, dict):
            raise ValueError("site resources must be a JSON object")
        endpoints = resources.get("mlflow_study_tracking_uris", {})
        if not isinstance(endpoints, dict) or any(
            not study or not isinstance(uri, str) or not uri.strip() or uri == "*" for study, uri in endpoints.items()
        ):
            raise ValueError("site mlflow_study_tracking_uris must map study names to nonempty tracking URIs")
        # The server assigns the study during submission. Privacy scope is
        # separate job-supplied metadata and cannot select a tracking backend.
        study = get_job_meta_study(fl_ctx.get_prop(ReservedKey.JOB_META))
        return endpoints.get(study)

    def initialize(self, fl_ctx: FLContext):
        """Initializes MlflowClient for each site.

        This method:
        1. Sets up the FL context and timing
        2. Validates and prepares experiment configuration
        3. Determines participating sites
        4. Sets up MLflow clients and experiments for each site
        5. Initializes data buffers

        Args:
            fl_ctx (FLContext): The FLContext containing runtime information

        Raises:
            ValueError: If the backend or artifact path is not permitted, or experiment name is empty
            RuntimeError: If unable to determine participating sites
        """
        # Initialize context and timing
        self.time_start = 0

        # Validate and prepare experiment configuration
        tracking_uri = self._get_tracking_uri(fl_ctx)
        art_full_path = None
        if not self._site_approved_tracking_uri:
            art_full_path = self._get_artifact_location(self.artifact_location, fl_ctx)
        experiment_name = self.kw_args.get(TrackConst.EXPERIMENT_NAME, "FLARE FL Experiment")
        if not experiment_name:
            self.log_error(fl_ctx, "Experiment name cannot be empty")
            raise ValueError("Experiment name cannot be empty")

        experiment_tags = self._get_tags(TrackConst.EXPERIMENT_TAGS, kwargs=self.kw_args)

        # Determine participating sites
        if fl_ctx.get_process_type() == ProcessType.SERVER_JOB:
            clients = fl_ctx.get_engine().get_clients()
            if not clients:
                raise RuntimeError("No clients found in server context")
            site_names = [c.name for c in clients]
            self._set_server_record_origin(fl_ctx, site_names)
            if self.track_server and set(self.events) == {ANALYTIC_EVENT_TYPE}:
                site_names = []
            if self.track_server and self._server_record_origin:
                site_names.append(self._server_record_origin)
        else:
            # Client context - track only this client
            site_name = fl_ctx.get_identity_name()
            if not site_name:
                raise RuntimeError("Unable to determine client identity")
            site_names = [site_name]

        self.log_info(fl_ctx, f"Initializing MLflow tracking for sites: {site_names}")

        # Reuse one job ID even if the coordinator logs later in a simulation.
        self._job_id_tag = self._get_job_id_tag(fl_ctx)
        try:
            self._mlflow_setup(art_full_path, experiment_name, experiment_tags, site_names, fl_ctx, tracking_uri)
        except Exception:
            # START_RUN failures do not receive a matching finalize call.
            self._failed_starts.update(self.run_ids)
            self.finalize(fl_ctx)
            self.run_ids.clear()
            raise

        self.log_info(fl_ctx, "MLflow tracking initialization completed successfully")

    def _mlflow_setup(
        self,
        art_full_path,
        experiment_name,
        experiment_tags,
        site_names: List[str],
        fl_ctx: FLContext,
        tracking_uri: str,
    ):
        """Prepare the experiment and site clients. The coordinator starts its run on its first record.

        Args:
            art_full_path (str | None): Full job-local artifact path, or None to use the backend's default.
            experiment_name (str): Experiment name.
            experiment_tags (dict): Experiment tags.
            site_names (List[str]): List of sites.
            fl_ctx (FLContext): An FLContext.
            tracking_uri (str): Validated tracking backend for this receiver.
        """
        for site_name in site_names:
            if site_name in self.mlflow_clients:
                continue
            mlflow_client = MlflowClient(tracking_uri=tracking_uri)
            self.mlflow_clients[site_name] = mlflow_client
            if self.experiment_id is None:
                self.experiment_id = self._get_or_create_experiment(
                    mlflow_client, experiment_name, art_full_path, experiment_tags, fl_ctx
                )
            if site_name != self._server_record_origin:
                self._start_run(site_name, fl_ctx)

    def _start_run(self, site_name: str, fl_ctx: FLContext):
        job_name = _get_job_name_from_fl_ctx(fl_ctx)
        run_name = self._get_run_name(self.kw_args, site_name, self._job_id_tag, job_name)
        tags = self._get_run_tags(self.kw_args, self._job_id_tag, run_name)
        run = self.mlflow_clients[site_name].create_run(experiment_id=self.experiment_id, run_name=run_name, tags=tags)
        run_id = run.info.run_id
        if not isinstance(run_id, str) or not run_id.strip():
            raise RuntimeError(f"MLflow returned no valid run ID for site {site_name}.")
        # Register the run before artifact validation so a failed setup can still close it.
        self.run_ids[site_name] = run_id
        self._validate_artifact_uri(run.info.artifact_uri, fl_ctx)
        self.buffer[site_name] = {kind: [] for kind in _BUFFER_TYPES}

    def _get_run_name(self, kwargs: dict, site_name: str, job_id_tag: str, job_name: str):
        run_name = kwargs.get(TrackConst.RUN_NAME, DEFAULT_RUN_NAME)
        job_name_str = job_name if job_name is not None else "unknown_job"
        return f"{site_name}-{job_id_tag[:6]}-{job_name_str}-{run_name}"

    def _get_run_tags(self, kwargs, job_id_tag: str, run_name: str):
        run_tags = self._get_tags(TrackConst.RUN_TAGS, kwargs=kwargs)
        run_tags["job_id"] = job_id_tag
        run_tags["run_name"] = run_name
        return run_tags

    def _get_job_id_tag(self, fl_ctx: FLContext) -> str:
        """Gets a unique job id tag."""
        job_id = fl_ctx.get_job_id()
        if job_id == "simulate_job":
            # Since all jobs run in the simulator have the same job_id of "simulate_job"
            # Use timestamp as unique identifier for simulation runs
            job_id = str(int(time.time()))
        return job_id

    def _get_tags(self, tag_key: str, kwargs: dict):
        if tag_key not in kwargs:
            self.logger.debug("Optional MLflow setting '%s' was omitted.", tag_key)
            return {}
        tags = kwargs[tag_key]
        if not isinstance(tags, dict):
            raise ValueError(f"{tag_key} must be a dict")
        # Each run adds its own identifiers to a copy of the configured tags.
        return tags.copy()

    def _get_artifact_location(self, relative_path: str, fl_ctx: FLContext):
        workspace = fl_ctx.get_engine().get_workspace()
        run_dir = workspace.get_run_dir(fl_ctx.get_job_id())
        return resolve_path_under_root(run_dir, relative_path, "artifact_location")

    def _validate_artifact_uri(self, artifact_uri: str, fl_ctx: FLContext):
        if self._site_approved_tracking_uri:
            # The operator-approved backend owns its artifact routing too.
            return None
        uri = urlsplit(artifact_uri)
        if not artifact_uri.startswith("file:///") or uri.netloc or uri.query or uri.fragment:
            raise ValueError("unapproved MLflow backend must use job-local artifact storage")
        path = local_file_uri_to_path(artifact_uri)
        if not os.path.isabs(path):
            raise ValueError("MLflow artifact storage must use an absolute file URI")
        run_dir = os.path.realpath(fl_ctx.get_workspace().get_run_dir(fl_ctx.get_job_id()))
        path = os.path.realpath(path)
        return resolve_path_under_root(run_dir, os.path.relpath(path, run_dir), "MLflow artifact storage")

    def _get_or_create_experiment(
        self,
        mlflow_client: MlflowClient,
        experiment_name: str,
        artifact_location: str,
        experiment_tags: Optional[dict],
        fl_ctx: FLContext,
    ) -> Optional[str]:
        experiment_id = None
        experiment = mlflow_client.get_experiment_by_name(name=experiment_name)
        if not experiment:
            self.logger.info(f"Experiment with name '{experiment_name}' does not exist. Creating a new experiment.")
            kwargs = {"name": experiment_name, "tags": experiment_tags}
            if artifact_location is not None:
                kwargs["artifact_location"] = pathlib.Path(artifact_location).as_uri()
            experiment_id = mlflow_client.create_experiment(**kwargs)
            experiment = mlflow_client.get_experiment_by_name(name=experiment_name)
        else:
            experiment_id = experiment.experiment_id

        # A job-local database can contain job-supplied experiment metadata.
        try:
            self._validate_artifact_uri(experiment.artifact_location, fl_ctx)
        except ValueError as ex:
            if experiment_name == "Default":
                raise ValueError(
                    "The MLflow 'Default' experiment has no valid job-local artifact location. "
                    "Set kw_args['experiment_name'] to a new name such as 'training' to use job-local tracking."
                ) from ex
            raise
        self.logger.info(f"Experiment={experiment}")
        return experiment_id

    def save(self, fl_ctx: FLContext, shareable: Shareable, record_origin: str):
        dxo = from_shareable(shareable)
        data = AnalyticsData.from_dxo(dxo, receiver=LogWriterName.MLFLOW)
        if not data:
            return
        # Only records MLflow can store should start a coordinator run.
        if data.data_type == AnalyticsDataType.TEXT:
            if data.path is None:
                return
            _validate_artifact_path(data.path)
        elif self.get_target_type(data.data_type) not in _BUFFER_TYPES:
            return

        if self._server_record_origin and record_origin == self._server_record_origin:
            # A forwarded event can claim the coordinator's name. Only a local event may write its run.
            if not self.track_server or fl_ctx.get_prop(FLContextKey.EVENT_SCOPE) != EventScope.LOCAL:
                return
            if record_origin in self._failed_starts:
                return
            if record_origin not in self.run_ids:
                # Do not retry a partially created run on subsequent events.
                try:
                    self._start_run(record_origin, fl_ctx)
                except Exception:
                    self._failed_starts.add(record_origin)
                    raise

        if self.time_start == 0:
            self.time_start = timeit.default_timer()

        if data.data_type == AnalyticsDataType.TEXT:
            mlflow_client = self.get_mlflow_client(record_origin)
            if not mlflow_client:
                raise RuntimeError(f"mlflow client is None for site {record_origin}.")
            run_id = self.get_run_id(record_origin)
            if not run_id:
                raise RuntimeError(f"run_id is missing for site {record_origin}.")

            if not self._site_approved_tracking_uri:
                artifact_root = self._validate_artifact_uri(mlflow_client.get_run(run_id).info.artifact_uri, fl_ctx)
                target = resolve_path_under_root(artifact_root, data.path, "MLflow artifact file")
                # MLflow copies into an existing directory, which would change the checked destination.
                if os.path.exists(target) and not os.path.isfile(target):
                    raise ValueError("MLflow artifact destination must be a file")
            mlflow_client.log_text(run_id=run_id, text=data.value, artifact_file=data.path)
        else:
            self.buffer_data(data, record_origin)
            self.time_since_flush += timeit.default_timer() - self.time_start
            if self.time_since_flush >= self.buffer_flush_time:
                self.flush_buffers(record_origin)

    def buffer_data(self, data: AnalyticsData, record_origin: str) -> None:
        """Buffer the data to send later.

        A buffer for each data_type is in each site_buffer, all of which are in self.buffer

        Args:
            data (AnalyticsData): Data.
            record_origin (str): Origin of the data, or site name.
        """
        site_buffer = self.buffer[record_origin]
        target_type = self.get_target_type(data.data_type)
        buf = site_buffer[target_type]

        if data.data_type == AnalyticsDataType.PARAMETER:
            buf.append(Param(data.tag, str(data.value)))
        elif data.data_type == AnalyticsDataType.TAG:
            buf.append(RunTag(data.tag, str(data.value)))
        elif data.data_type == AnalyticsDataType.METRIC:
            buf.append(Metric(data.tag, data.value, get_current_time_millis(), data.step or 0))
        elif data.data_type == AnalyticsDataType.PARAMETERS:
            for k, v in data.value.items():
                buf.append(Param(k, str(v)))
        elif data.data_type == AnalyticsDataType.TAGS:
            for k, v in data.value.items():
                buf.append(RunTag(k, str(v)))
        elif data.data_type == AnalyticsDataType.METRICS:
            for k, v in data.value.items():
                buf.append(Metric(k, v, get_current_time_millis(), data.step or 0))

    def get_target_type(self, data_type: AnalyticsDataType):
        if data_type == AnalyticsDataType.METRIC:
            return AnalyticsDataType.METRICS
        elif data_type == AnalyticsDataType.PARAMETER:
            return AnalyticsDataType.PARAMETERS
        elif data_type == AnalyticsDataType.TAG:
            return AnalyticsDataType.TAGS
        else:
            return data_type

    def flush_buffers(self, record_origin):
        """Flush buffers and send all the data to the MLflow tracking server.

        Args:
            record_origin (str): Origin of the data, or site name.
        """
        mlflow_client = self.get_mlflow_client(record_origin)
        if not mlflow_client:
            raise RuntimeError(f"mlflow client is None for site {record_origin}.")

        run_id = self.get_run_id(record_origin)
        if not run_id:
            raise RuntimeError(f"run_id is missing for site {record_origin}.")

        site_buff = self.buffer[record_origin]

        metrics_arr = self.flush_buffer(site_buff[AnalyticsDataType.METRICS])
        params_arr = self.flush_buffer(site_buff[AnalyticsDataType.PARAMETERS])
        tags_arr = self.flush_buffer(site_buff[AnalyticsDataType.TAGS])

        mlflow_client.log_batch(run_id=run_id, metrics=metrics_arr, params=params_arr, tags=tags_arr)

        self.time_start = 0
        self.time_since_flush = 0

    def flush_buffer(self, log_buffer: List):
        item_arr = list(log_buffer)
        log_buffer.clear()
        return item_arr

    def finalize(self, fl_ctx: FLContext):
        # A failed site must not prevent other sites from flushing and closing.
        for site, run_id in self.run_ids.items():
            failed = site in self._failed_starts
            if not failed:
                try:
                    self.flush_buffers(site)
                except Exception as e:
                    failed = True
                    self.log_error(fl_ctx, f"MLflow flush failed for {site} ({type(e).__name__}).", fire_event=False)
            try:
                self.mlflow_clients[site].set_terminated(run_id, status="FAILED" if failed else "FINISHED")
            except Exception as e:
                self.log_error(fl_ctx, f"MLflow run close failed for {site} ({type(e).__name__}).", fire_event=False)

    def get_run_id(self, site_id: str) -> Optional[str]:
        return self.run_ids.get(site_id, None)

    def get_mlflow_client(self, site_id: str) -> MlflowClient:
        return self.mlflow_clients.get(site_id, None)
