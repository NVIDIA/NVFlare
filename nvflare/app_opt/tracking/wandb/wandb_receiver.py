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
import logging
import os
import time
from configparser import ConfigParser
from contextlib import nullcontext
from copy import deepcopy
from logging.handlers import QueueHandler
from multiprocessing import Pipe, Process, Queue
from pathlib import Path
from queue import Full
from threading import Thread
from typing import List, NamedTuple, Optional
from urllib.parse import urlsplit

import requests
import wandb

from nvflare.apis.analytix import AnalyticsData, AnalyticsDataType, LogWriterName
from nvflare.apis.dxo import from_shareable
from nvflare.apis.fl_constant import EventScope, FLContextKey, ProcessType
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.app_common.widgets.streaming import AnalyticsReceiver
from nvflare.fuel.utils.validation_utils import check_positive_finite_number
from nvflare.private.fed.resource_stats.cpu_consumed import mark_child_cpu_coverage_uncertain

logger = logging.getLogger(__name__)
_MAX_PENDING_TASKS = 1024


class WandBTask(NamedTuple):
    task_owner: str
    task_type: str
    task_data: dict
    step: int


def _normalize_base_url(url):
    if not isinstance(url, str) or not url or any(c.isspace() for c in url):
        raise ValueError("W&B base URL must be a nonempty HTTP(S) URL")
    parsed = urlsplit(url)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("W&B base URL must be HTTP(S), without credentials, query or fragment")
    # Compare the destination the installed SDK will actually use, including
    # its supported cloud URL aliases and trailing-slash normalization.
    return wandb.Settings(base_url=url).base_url


def _operator_base_url():
    configured = os.environ.get("WANDB_BASE_URL")
    if configured:
        return _normalize_base_url(configured)

    # Match the SDK's global settings location. Job-local wandb/settings is
    # deliberately excluded from the authority to choose a backend.
    config_dir = Path(os.environ.get("WANDB_CONFIG_DIR") or "~/.config/wandb").expanduser()
    settings = ConfigParser(interpolation=None)
    try:
        with (config_dir / "settings").open() as settings_file:
            settings.read_file(settings_file)
    except FileNotFoundError:
        pass
    return _normalize_base_url(settings.get("default", "base_url", fallback=wandb.Settings().base_url))


def _get_base_url(settings):
    return settings["base_url"] if isinstance(settings, dict) else settings.base_url


def _verify_backend(base_url):
    credentials = requests.utils.get_netrc_auth(base_url)
    key = os.environ.get("WANDB_API_KEY") or (credentials[1] if credentials else None)
    if not key:
        raise ValueError("No W&B API key available for the selected backend")
    response = requests.post(
        f"{base_url}/graphql",
        json={"query": "query { viewer { id } }"},
        auth=("api", key),
        timeout=(1.0, 1.0),
        allow_redirects=False,
    )
    if response.status_code != 200 or not (response.json().get("data") or {}).get("viewer"):
        raise ValueError("The selected W&B backend did not verify the API key")


def _get_job_id_tag(fl_ctx: FLContext) -> str:
    """Gets a unique job id tag."""
    job_id = fl_ctx.get_job_id()
    if job_id == "simulate_job":
        # Since all jobs run in the simulator have the same job_id of "simulate_job"
        # Use timestamp as unique identifier for simulation runs
        job_id = str(int(time.time()))
    return job_id


def _process_queue_tasks(queue, log_prefix: str, worker_logger=logger):
    """Run one site's W&B session without sharing receiver state with the parent."""
    cnt = 0
    run = None
    current_step = 0
    metrics_buffer = {}
    original_base_url = os.environ.get("WANDB_BASE_URL")
    try:
        while True:
            wandb_task: WandBTask = queue.get()
            cnt += 1
            if wandb_task.task_type == "stop":
                worker_logger.info(
                    "%s received request to stop at %s for run %s", log_prefix, wandb_task.task_owner, run
                )
                # Log the last step's metrics before stopping.
                if current_step in metrics_buffer:
                    wandb.log(metrics_buffer[current_step], current_step)
                break
            elif wandb_task.task_type == "init":
                worker_logger.info("%s received request to init at %s", log_prefix, wandb_task.task_owner)
                settings = wandb_task.task_data.get("settings")
                if settings is not None:
                    # Older SDKs consult this environment variable during
                    # login even when the per-run endpoint is explicit.
                    os.environ["WANDB_BASE_URL"] = _get_base_url(settings)
                run = wandb.init(**wandb_task.task_data)
            elif wandb_task.task_type == "log":
                if cnt % 500 == 0:
                    worker_logger.info("%s processed %d tasks", log_prefix, cnt)

                if wandb_task.step is not None:
                    if wandb_task.step < current_step:
                        worker_logger.warning(
                            "%s Received out-of-order step: %s (current: %s)", log_prefix, wandb_task.step, current_step
                        )
                        continue

                    # Log the previous step before buffering the new one.
                    if wandb_task.step > current_step and current_step in metrics_buffer:
                        wandb.log(metrics_buffer.pop(current_step), current_step)
                    current_step = wandb_task.step
                # Metrics without a step belong to the current step.
                metrics_buffer.setdefault(current_step, {}).update(wandb_task.task_data)
    finally:
        try:
            if run:
                run.finish()
        finally:
            if original_base_url is None:
                os.environ.pop("WANDB_BASE_URL", None)
            else:
                os.environ["WANDB_BASE_URL"] = original_base_url


class _WorkerLogHandler(QueueHandler):
    def enqueue(self, record):
        self.queue.send(record)


def _run_worker(queue, log_prefix, log_writer):
    # Send only receiver records to the job's logger. The worker does not own
    # the job's file handlers, even if it inherited them under fork.
    with log_writer:
        worker_logger = logging.Logger(logger.name, level=logging.DEBUG)
        worker_logger.addHandler(_WorkerLogHandler(log_writer))
        _process_queue_tasks(queue, log_prefix, worker_logger)


def _forward_worker_logs(log_reader):
    with log_reader:
        while True:
            try:
                record = log_reader.recv()
            except (EOFError, OSError):
                return
            if logger.isEnabledFor(record.levelno):
                logger.handle(record)


class WandBReceiver(AnalyticsReceiver):
    def __init__(
        self,
        wandb_args: dict,
        mode: str = "offline",
        events: Optional[List[str]] = None,
        process_timeout: float = 10.0,
        track_server: bool = False,
    ):
        """Set track_server to start a separate run on the first local server metric.

        Each worker buffers up to 1,024 pending tasks. If that queue fills, new
        records are dropped with a warning per site so training can continue.
        """
        super().__init__(events=events)
        check_positive_finite_number("process_timeout", process_timeout)
        if not isinstance(track_server, bool):
            raise TypeError("track_server must be a bool")
        self.track_server = track_server
        self._server_name = None
        self._worker_args = None
        self._job_id_tag = None
        self.mode = mode
        self.wandb_args = wandb_args
        self.queues = {}
        self.processes = {}
        self._log_threads = []
        self._overflow_sites = set()
        self._finalized = False
        self.process_timeout = process_timeout

    def _get_wandb_args(self, fl_ctx):
        """Pin credential-bearing traffic to a site-approved backend before SDK login."""
        args = deepcopy(self.wandb_args)
        for key in ("name", "project", "job_type"):
            if key not in args:
                raise ValueError(f"wandb_args must include '{key}'")
        settings = args.get("settings")
        if settings is None:
            settings = {}
        if not isinstance(settings, (dict, wandb.Settings)):
            raise ValueError("wandb_args.settings must be a dict or wandb.Settings")

        def get_setting(key):
            if isinstance(settings, dict):
                return settings.get(key)
            if key == "base_url" and key not in getattr(settings, "model_fields_set", {key}):
                return None
            return getattr(settings, key, None)

        # Proxy and TLS overrides can bypass the destination restriction.
        if any(
            get_setting(key) for key in ("http_proxy", "https_proxy", "x_proxies", "_proxies", "insecure_disable_ssl")
        ):
            raise ValueError("job W&B settings cannot override proxies or disable TLS verification")

        default_url = _operator_base_url()
        # Only the receiving site's canonical resources file can authorize an
        # additional backend. ConfigService also searches job-controlled paths.
        resources_file = fl_ctx.get_workspace().get_resources_file_path()
        resources = {}
        if resources_file and os.path.isfile(resources_file):
            with open(resources_file) as f:
                resources = json.load(f)
        if not isinstance(resources, dict):
            raise ValueError("site resources must be a JSON object")
        allowed_urls = resources.get("wandb_base_urls", [])
        if not isinstance(allowed_urls, list):
            raise ValueError("site wandb_base_urls must be a list of HTTP(S) URLs")
        approved = {default_url, *(_normalize_base_url(url) for url in allowed_urls)}
        base_url = _normalize_base_url(get_setting("base_url") or default_url)
        if base_url not in approved:
            raise ValueError("W&B base_url requires approval in site wandb_base_urls")
        if isinstance(settings, dict):
            settings["base_url"] = base_url
            settings["insecure_disable_ssl"] = False
        else:
            settings.base_url = base_url
            settings.insecure_disable_ssl = False
        args["settings"] = settings
        return args

    def initialize(self, fl_ctx: FLContext):
        wandb_args = self._get_wandb_args(fl_ctx)
        # Determine participating sites
        if fl_ctx.get_process_type() == ProcessType.SERVER_JOB:
            clients = fl_ctx.get_engine().get_clients()
            if not clients:
                raise RuntimeError("No clients found in server context")
            site_names = [c.name for c in clients]
            if self.track_server:
                self._server_name = fl_ctx.get_identity_name()
        else:
            # Client context - track only this client
            site_name = fl_ctx.get_identity_name()
            if not site_name:
                raise RuntimeError("Unable to determine client identity")
            site_names = [site_name]

        self.log_info(fl_ctx, f"Initializing WandB tracking for sites: {site_names}")

        # Reuse the validated destination and simulator job ID if the server logs later.
        self._worker_args = wandb_args
        self._job_id_tag = _get_job_id_tag(fl_ctx)

        if self.mode == "online":
            try:
                _verify_backend(_get_base_url(wandb_args["settings"]))
            except Exception:
                self.log_warning(fl_ctx, "Could not verify the selected W&B backend. Using offline mode.")
                self.mode = "offline"

        try:
            for site_name in site_names:
                self._start_run(fl_ctx, site_name)
                time.sleep(0.2)
        except Exception:
            # AnalyticsReceiver only finalizes successfully initialized receivers.
            self.finalize(fl_ctx)
            raise

    def _start_run(self, fl_ctx: FLContext, site_name: str):
        self.log_info(fl_ctx, f"initialize WandB run for site {site_name}")
        # Queue serialization runs asynchronously. Each worker needs its own snapshot.
        task_args = deepcopy(self._worker_args)
        run_name = task_args["name"]
        task_args["name"] = f"{site_name}-{self._job_id_tag}-{run_name}"
        task_args["group"] = f"{run_name}-{self._job_id_tag}"
        task_args["mode"] = self.mode
        config = task_args.setdefault("config", {})
        config["job_id"] = self._job_id_tag
        config["client"] = site_name
        config["run_name"] = run_name

        task = WandBTask(task_owner=site_name, task_type="init", task_data=task_args, step=0)
        self._start_worker(task, f"[run={self._job_id_tag}, site={site_name}]")

    def _start_worker(self, task: WandBTask, log_prefix: str):
        queue = Queue(maxsize=_MAX_PENDING_TASKS)
        log_reader, log_writer = Pipe(duplex=False)
        try:
            # Only the child reads tasks and writes logs. Close the parent's
            # duplicate ends after launch (or on failure) so neither thread can
            # block on its own pipe after a worker dies. multiprocessing.Queue
            # exposes its read end only via _reader on CPython.
            if hasattr(queue, "_ignore_epipe"):
                queue._ignore_epipe = True
            with log_writer, getattr(queue, "_reader", nullcontext()):
                queue.put(task)
                process = Process(target=_run_worker, args=(queue, log_prefix, log_writer))
                process.start()
        except BaseException:
            log_reader.close()
            queue.cancel_join_thread()
            queue.close()
            raise

        mark_child_cpu_coverage_uncertain()
        try:
            forwarder = Thread(target=_forward_worker_logs, args=(log_reader,), daemon=True)
            forwarder.start()
        except BaseException:
            # A lazy coordinator launch can fail after initialization has finished.
            log_reader.close()
            try:
                self._terminate_worker(process)
            finally:
                queue.cancel_join_thread()
                queue.close()
            raise

        self.queues[task.task_owner] = queue
        self.processes[task.task_owner] = process
        self._log_threads.append(forwarder)

    def save(self, fl_ctx: FLContext, shareable: Shareable, record_origin: str):
        if self._finalized:
            return
        dxo = from_shareable(shareable)
        data = AnalyticsData.from_dxo(dxo, receiver=LogWriterName.WANDB)
        if not data:
            return

        if self._server_name and record_origin == self._server_name:
            if fl_ctx.get_prop(FLContextKey.EVENT_SCOPE) != EventScope.LOCAL:
                return
            if data.data_type not in (AnalyticsDataType.METRIC, AnalyticsDataType.METRICS):
                return
            # A failed run retains its process entry so later metrics cannot restart it.
            if record_origin not in self.processes:
                self._start_run(fl_ctx, record_origin)

        q = self.get_task_queue(record_origin)
        if q is None:
            return
        process = self.processes[record_origin]
        if process.exitcode is not None:
            del self.queues[record_origin]
            q.close()
            process.join(0)
            self.log_error(
                fl_ctx, f"W&B worker for {record_origin} exited with code {process.exitcode}.", fire_event=False
            )
            return
        if data.data_type in (AnalyticsDataType.PARAMETER, AnalyticsDataType.METRIC):
            log_data = {data.tag: data.value}
        elif data.data_type in (AnalyticsDataType.PARAMETERS, AnalyticsDataType.METRICS):
            log_data = data.value
        else:
            return
        task = WandBTask(task_owner=record_origin, task_type="log", task_data=log_data, step=data.step)
        try:
            q.put(task, block=False)
        except Full:
            if record_origin not in self._overflow_sites:
                self._overflow_sites.add(record_origin)
                self.log_warning(fl_ctx, f"W&B queue full for {record_origin}. Dropping records.", fire_event=False)

    def finalize(self, fl_ctx: FLContext):
        """Flush and reap each worker, even if another site's queue is unavailable."""
        if self._finalized:
            return
        self._finalized = True
        for site, queue in self.queues.items():
            try:
                if self.processes[site].exitcode is None:
                    # Give a saturated worker time to drain and flush its final step.
                    stop = WandBTask(task_owner=site, task_type="stop", task_data={}, step=0)
                    queue.put(stop, timeout=self.process_timeout)
            except Exception as ex:
                self.log_error(fl_ctx, f"Cannot stop W&B worker for {site} ({type(ex).__name__}).", fire_event=False)

        for site, queue in self.queues.items():
            process = self.processes[site]
            try:
                process.join(self.process_timeout)
                if process.is_alive():
                    self.log_error(
                        fl_ctx, f"W&B worker for {site} timed out before flushing metrics.", fire_event=False
                    )
                    self._terminate_worker(process)
                elif process.exitcode:
                    self.log_error(
                        fl_ctx, f"W&B worker for {site} exited with code {process.exitcode}.", fire_event=False
                    )
            except Exception as ex:
                self.log_error(fl_ctx, f"Cannot join W&B worker for {site} ({type(ex).__name__}).", fire_event=False)
            try:
                # A failed worker can leave the feeder blocked on an unread pipe.
                if process.exitcode != 0:
                    queue.cancel_join_thread()
                queue.close()
            except Exception as ex:
                self.log_error(fl_ctx, f"Cannot close W&B queue for {site} ({type(ex).__name__}).", fire_event=False)
        self.queues.clear()

        # Drain the last records before the job closes its log handlers.
        for forwarder in self._log_threads:
            forwarder.join(self.process_timeout)

    def _terminate_worker(self, process):
        process.terminate()
        process.join(self.process_timeout)
        if process.is_alive():
            process.kill()
            process.join(self.process_timeout)

    def get_task_queue(self, record_origin):
        return self.queues.get(record_origin, None)
