.. _logging_configuration:

#####################
Logging Configuration
#####################

FLARE uses python logging with the `dictConfig API <https://docs.python.org/3/library/logging.config.html#logging.config.dictConfig>`_ following the `configuration dictionary schema <https://docs.python.org/3/library/logging.config.html#configuration-dictionary-schema>`_.
FLARE Loggers are designed to follow the package level hierarchy using dot separated logger names in order to facilitate granular control at different levels.

We provide a :ref:`Default Logging Configuration <default_logging_configuration>` file **log_config.json.default** for all NVFLARE sub-systems with pre-configured handlers for console level colors, logs, error logs, structured json logs, and fl training logs.

Overwrite the default configuration by :ref:`Modifying Logging Configurations <modifying_logging_configurations>` files,
or change the logging configuration during runtime by using the :ref:`Dynamic Logging Configuration Commands <dynamic_logging_configuration_commands>` ``configure_site_log`` and ``configure_job_log``.

**********************************
Logging Configuration and Features
**********************************

.. _default_logging_configuration:

Default Logging Configuration
=============================

The default logging configuration json file (**log_config.json.default**, ``LogMode.FULL``) is divided into 3 main sections: formatters, handlers, and loggers.
This file can be found at :github_nvflare_link:`log_config.json <nvflare/fuel/utils/log_config.json>`.
See the `configuration dictionary schema <https://docs.python.org/3/library/logging.config.html#configuration-dictionary-schema>`_ for more details.

.. code-block:: json

    {
        "version": 1,
        "disable_existing_loggers": false,
        "formatters": {
            "baseFormatter": {
                "()": "nvflare.fuel.utils.log_utils.BaseFormatter",
                "fmt": "%(asctime)s - %(name)s - %(levelname)s - %(fl_ctx)s - %(message)s"
            },
            "consoleFormatter": {
                "()": "nvflare.fuel.utils.log_utils.ColorFormatter",
                "fmt": "%(asctime)s - %(name)s - %(levelname)s - %(fl_ctx)s - %(message)s"
            },
            "jsonFormatter": {
                "()": "nvflare.fuel.utils.log_utils.JsonFormatter",
                "fmt": "%(asctime)s - %(name)s - %(fullName)s - %(levelname)s - %(fl_ctx)s - %(message)s"
            }
        },
        "filters": {
            "FLFilter": {
                "()": "nvflare.fuel.utils.log_utils.LoggerNameFilter",
                "logger_names": ["custom", "nvflare.app_common", "nvflare.app_opt"]
            },
            "ConciseFilter": {
                "()": "nvflare.fuel.utils.log_utils.ConciseLogFilter",
                "logger_names": ["custom", "nvflare.app_common", "nvflare.app_opt"]
            }
        },
        "handlers": {
            "consoleHandler": {
                "class": "logging.StreamHandler",
                "level": "DEBUG",
                "formatter": "consoleFormatter",
                "filters": [],
                "stream": "ext://sys.stdout"
            },
            "logFileHandler": {
                "class": "logging.handlers.RotatingFileHandler",
                "level": "DEBUG",
                "formatter": "baseFormatter",
                "filename": "log.txt",
                "mode": "a",
                "maxBytes": 20971520,
                "backupCount": 10
            },
            "errorFileHandler": {
                "class": "logging.handlers.RotatingFileHandler",
                "level": "ERROR",
                "formatter": "baseFormatter",
                "filename": "error_log.txt",
                "mode": "a",
                "maxBytes": 20971520,
                "backupCount": 10
            },
            "jsonFileHandler": {
                "class": "logging.handlers.RotatingFileHandler",
                "level": "DEBUG",
                "formatter": "jsonFormatter",
                "filename": "log.json",
                "mode": "a",
                "maxBytes": 20971520,
                "backupCount": 10
            },
            "FLFileHandler": {
                "class": "logging.handlers.RotatingFileHandler",
                "level": "DEBUG",
                "formatter": "baseFormatter",
                "filters": ["FLFilter"],
                "filename": "log_fl.txt",
                "mode": "a",
                "maxBytes": 20971520,
                "backupCount": 10,
                "delay": true
            }
        },
        "loggers": {
            "root": {
                "level": "INFO",
                "handlers": ["consoleHandler", "logFileHandler", "errorFileHandler", "jsonFileHandler", "FLFileHandler"]
            }
        }
    }

We use different formatters, filters, and handlers to output log records to the console and various log files, which are described in more detail below.

Formatters
==========

`Formatters <https://docs.python.org/3/library/logging.html#formatter-objects>`_ are used to specify the format of log records.
We provide several useful formatters by default:

BaseFormatter
-------------
The :class:`BaseFormatter<nvflare.fuel.utils.log_utils.BaseFormatter>` is the default formatter serving as the base class for other FLARE formatters.

- All the default `Formatter <https://docs.python.org/3/library/logging.html#logging.Formatter>`_ arguments such as **fmt** with `log record attributes <https://docs.python.org/3/library/logging.html#logrecord-attributes>`_ and the **datefmt** `date format string <https://docs.python.org/3/library/logging.html#logging.Formatter.formatTime>`_ can be specified.
- The **record.name** is shortened to the logger base name, and **record.fullName** is set to the logger full name.

Example configuration and output:

.. code-block:: json

    "baseFormatter": {
        "()": "nvflare.fuel.utils.log_utils.BaseFormatter",
        "fmt": "%(asctime)s - %(name)s - %(fullName)s - %(levelname)s - %(fl_ctx)s - %(message)s",
        "datefmt": "%m-%d-%Y- %H:%M:%S"
    }

.. code-block:: shell

    01-14-2025 14:44:46 - ClientAPIExecutor - nvflare.app_common.executors.client_api_executor.ClientAPIExecutor - INFO - [identity=site-1, run=fc711945-a7cf-4834-9fc4-aa9cb60e327b, peer=example_project, peer_run=fc711945-a7cf-4834-9fc4-aa9cb60e327b, task_name=train, task_id=a16b7a02-b2ea-4eb5-895a-b40d507b2c5c] - execute for task (train)


ColorFormatter
--------------
The :class:`ColorFormatter<nvflare.fuel.utils.log_utils.ColorFormatter>` uses ANSI color codes to format log records based on log level and/or logger names.

We provide the :class:`ANSIColor<nvflare.fuel.utils.log_utils.ANSIColor>` class for commonly used colors and default mappings for log levels.
To customize the colors, use either string of a color name specified in ANSIColor.COLORS, or an ANSI color code (semicolons can be used for additional ANSI arguments).

- **level_colors**: dict of levelname: ANSI color. Defaults to ANSIColor.DEFAULT_LEVEL_COLORS.
- **logger_colors**: dict of loggername: ANSI color. Defaults to {}.

Example configuration:

.. code-block:: json

    "consoleFormatter": {
        "()": "nvflare.fuel.utils.log_utils.ColorFormatter",
        "fmt": "%(asctime)s - %(name)s - %(levelname)s - %(fl_ctx)s - %(message)s",
        "level_colors": {
            "NOTSET": "grey",
            "DEBUG": "grey",
            "INFO": "grey",
            "WARNING": "yellow",
            "ERROR": "red",
            "CRITICAL": "bold_red"
        },
        "logger_colors": {
            "nvflare.app_common": "blue",
            "nvflare.app_opt": "38;5;212"
        }
    }


JsonFormatter
-------------
The :class:`JsonFormatter<nvflare.fuel.utils.log_utils.JsonFormatter>` converts the log records into a json string.

Example configuration and output:

.. code-block:: json

    "jsonFormatter": {
        "()": "nvflare.fuel.utils.log_utils.JsonFormatter",
        "fmt": "%(asctime)s - %(name)s - %(levelname)s - %(fl_ctx)s - %(message)s"
    }

.. code-block:: json

    {"asctime": "2025-01-14 14:44:46,559", "name": "ClientAPIExecutor", "fullName": "nvflare.app_common.executors.client_api_executor.ClientAPIExecutor", "levelname": "INFO", "fl_ctx": "[identity=site-1, run=fc711945-a7cf-4834-9fc4-aa9cb60e327b, peer=example_project, peer_run=fc711945-a7cf-4834-9fc4-aa9cb60e327b, task_name=train, task_id=a16b7a02-b2ea-4eb5-895a-b40d507b2c5c]", "message": "execute for task (train)"}


Filters
=======

`Filters <https://docs.python.org/3/library/logging.html#filter-objects>`_ are used to allow certain log records to pass through based on specified criteria.

LoggerNameFilter
----------------
:class:`LoggerNameFilter<nvflare.fuel.utils.log_utils.LoggerNameFilter>` filters loggers based on a list of logger_names.
Filters utilize the logger hierarchy, so any descendants of the specified names will also be allowed through the filter.
By default, LoggerNameFilter is configured with allow_all_error_logs to allow all logs with level greater than INFO though even if they are not from a logger in logger_names.

- **logger_names**: list of logger names to allow through filter
- **exclude_logger_names**: list of logger names to disallow through filter (takes precedence over allowing from logger_names)
- **allow_all_error_logs**: allow all log records with levelno > logging.INFO through filter, even if they are not from a logger in logger_names. Defaults to True.

We leverage this in our FLFilter, which filters loggers related to fl training or custom code.

.. code-block:: json

    "FLFilter": {
        "()": "nvflare.fuel.utils.log_utils.LoggerNameFilter",
        "logger_names": ["custom", "nvflare.app_common", "nvflare.app_opt"]
    }

ConciseLogFilter
----------------
:class:`ConciseLogFilter<nvflare.fuel.utils.log_utils.ConciseLogFilter>` extends ``LoggerNameFilter`` for the
``msg_only`` console mode. It allows records from loggers outside the ``nvflare`` namespace so
user training logs are visible without requiring :func:`custom_logger<nvflare.fuel.utils.log_utils.custom_logger>`.
For ``nvflare`` loggers, it applies the inherited ``LoggerNameFilter`` rules, allowing configured logger names and,
by default, all records above INFO.

We configure this as ``ConciseFilter`` with the same NVFlare application logger allowlist used by ``FLFilter``:

.. code-block:: json

    "ConciseFilter": {
        "()": "nvflare.fuel.utils.log_utils.ConciseLogFilter",
        "logger_names": ["custom", "nvflare.app_common", "nvflare.app_opt"]
    }

Handlers
========
`Handlers <https://docs.python.org/3/library/logging.html#handler-objects>`_ are responsible for sending log records to a destination, while applying any specified Formatter or Filters (applied sequentially).

consoleHandler
--------------

The consoleHandler uses the `StreamHandler <https://docs.python.org/3/library/logging.handlers.html#streamhandler>`_ to send logging output to a stream, such as sys.stdout.

Example configuration:

.. code-block:: json

    "consoleHandler": {
        "class": "logging.StreamHandler",
        "level": "DEBUG",
        "formatter": "consoleFormatter",
        "filters": ["FLFilter"],
        "stream": "ext://sys.stdout"
    }


FileHandlers
------------
We use `FileHandlers <https://docs.python.org/3/library/logging.handlers.html#filehandler>`_ to send different formatted and filtered log records to different files.

In the pre-configured handlers, more specifically we utilize the `RotatingFileHandler <https://docs.python.org/3/library/logging.handlers.html#rotatingfilehandler>`_ to rollover to backup files after a certain file size is reached.
FLARE dynamically interprets the ``filename`` to be relative to the either the workspace root directory (for site log files), or the run directory (for job log files).

Example configuration:

.. code-block:: json

    "logFileHandler": {
        "class": "logging.handlers.RotatingFileHandler",
        "level": "DEBUG",
        "formatter": "baseFormatter",
        "filename": "log.txt",
        "mode": "a",
        "maxBytes": 20971520,
        "backupCount": 10
    }

The following log file handlers are pre-configured:

- logFileHandler with baseFormatter to write all logs to ``log.txt``
- errorFileHandler  with baseFormatter and level "ERROR" to write error level logs to ``error_log.txt``
- jsonFileHandler with jsonFormatter to write json formatted logs to ``log.json``
- FLFileHandler with baseFormatter and FLFilter to write fl training and custom logs to ``log_fl.txt``

The server startup script appends raw standard error to ``server-stderr.log`` in the server workspace.
This captures output from the server and job processes that inherit its standard error, including output
written before Python logging is configured. The script writes to the file first and forwards the output
to the console as capacity permits. A stalled console can miss diagnostics that are present in the file.

.. _loggers:

Loggers
=======

Loggers can be configured in the logger section to have a level and handlers.

We define the root logger with INFO level and add the desired handlers.

.. code-block:: json

    "root": {
        "level": "INFO",
        "handlers": ["consoleHandler", "logFileHandler", "errorFileHandler", "jsonFileHandler", "FLFileHandler"]
    }

Given the hierarchical structure of loggers, specific loggers can be configured using their dot separated names.
Furthermore, any intermediate logger parents are already created and are configurable.

When creating loggers for custom code, we provide a user custom logger function:

:func:`custom_logger<nvflare.fuel.utils.log_utils.custom_logger>`: From a logger, return a new logger with "custom" prepended to the logger name.
This provides an explicit namespace that passes through the default FLFilter into ``log_fl.txt``. The concise and
message-only console modes additionally display logs from all other non-NVFlare namespaces. Progress mode
selects workflow progress plus warnings and errors.

When creating loggers for FLARE code, we provide several developer functions to help adhere to the package logger hierarchy:

- :func:`get_obj_logger<nvflare.fuel.utils.log_utils.get_obj_logger>` for classes
- :func:`get_script_logger<nvflare.fuel.utils.log_utils.get_script_logger>` for scripts
- :func:`get_module_logger<nvflare.fuel.utils.log_utils.get_module_logger>` for modules


.. _modifying_logging_configurations:

********************************
Modifying Logging Configurations
********************************

.. _log_config_argument:

Log Config Argument
===================
We provide a log config argument (``-l`` or ``log_config`` in simulator mode, and ``config`` in the dynamic logging admin commands for POC and production mode).
This argument can be any of the following:

- log configuration json file (``/path/to/my_log_config.json``, ``my_log_config.json``)
- predefined console :class:`LogMode<nvflare.fuel.utils.log_utils.LogMode>` (``concise``, ``progress``, ``msg_only``, ``full``, ``verbose``)

    - ``concise`` (default for simulator mode): all non-NVFlare logs plus selected NVFlare application logs, with
      simplified log attributes. This preserves the existing NVFlare 2.9 behavior.
    - ``progress``: training rounds and metrics for deep-learning, traditional-ML, Swarm, cyclic,
      and XGBoost jobs, evaluation progress, and workflow phases for federated statistics, PSI, and
      survival analysis, plus warnings and errors. INFO progress is formatted as messages only; WARNING,
      ERROR, and CRITICAL records keep a textual severity label as well as terminal
      color. Detailed records remain in
      ``log.txt`` and ``log.json``. ``log_fl.txt`` retains its existing application-log
      selection and timestamped file formatter, including both progress records and the
      application INFO records used by monitoring tools. Built-in workflows, aggregation writers,
      and evaluation writers supply these messages; arbitrary client prints remain in diagnostic logs. Jobs assembled
      directly with ``FedJob`` or JSON must configure their own reporting components.

      Custom executors used with ``MetricsArtifactWriter`` can publish a current post-training metric mapping, such as
      ``{"auc": 0.85}``, in ``AppConstants.PROGRESS_METRICS`` contribution metadata. The writer prefers that mapping
      for progress display and records it separately as per-site ``progress_metrics`` in metric artifacts. The per-site
      ``metrics`` values retain their aggregation or evaluation phase, leaving ``INITIAL_METRICS`` available for its
      established incoming-model and model-selection semantics.
    - ``msg_only``: the same log selection as ``concise``, formatted as messages only
    - ``full`` (default in workspaces in poc and production mode): all info level logs
    - ``verbose``: debug level logs with detailed log attributes

- log level name or number (``debug``, ``info``, ``warning``, ``error``, ``critical``, ``30``)
- For admin commands only: read the current log configuration file log_config.json from the workspace (``reload``)

.. _fl_log_level_env_var:

FL_LOG_LEVEL Environment Variable
=================================

The ``FL_LOG_LEVEL`` environment variable can be used to set the log configuration without passing a command-line argument or API parameter.
It accepts the same values as the :ref:`Log Config Argument <log_config_argument>` above (``concise``, ``progress``, ``msg_only``,
``full``, ``verbose``, a filepath, or a log level).

This environment variable is applied across all modes: simulator, POC, and production.

**Precedence** (highest to lowest):

1. Explicit parameter (``-l`` CLI flag or ``log_config`` API argument)
2. ``FL_LOG_LEVEL`` environment variable
3. Default (``concise`` for simulator CLI, workspace ``log_config.json`` for POC/production)

Example usage:

.. code-block:: shell

    # Only show error level logs
    FL_LOG_LEVEL=error python job.py

    # Use verbose logging
    FL_LOG_LEVEL=verbose nvflare simulator -w /tmp/nvflare/workspace -n 2 -t 2 job_folder

    # Set for all NVFLARE processes in the session
    export FL_LOG_LEVEL=error


Simulator log configuration
===========================

Users can specify a log configuration in the simulator command with the ``-l`` simulator :ref:`Log Config Argument <log_config_argument>`:

.. code-block:: shell

    nvflare simulator -w /tmp/nvflare/hello-numpy -n 2 -t 2 hello-world/hello-numpy -l log_config.json

Or using the ``log_config`` argument of the Job API simulator run:

.. code-block:: python

    job.simulator_run("/tmp/nvflare/hello-numpy", log_config="log_config.json")

POC log configurations
======================
If you search the POC workspace, you will find the following:

.. code-block:: shell

    find /tmp/nvflare/poc  -name "log_config.json*"

    /tmp/nvflare/poc/server/local/log_config.json.default
    /tmp/nvflare/poc/site-1/local/log_config.json.default
    /tmp/nvflare/poc/site-2/local/log_config.json.default

You can add a ``log_config.json`` to make changes.

We also recommend using the :ref:`Dynamic Logging Configuration Commands <dynamic_logging_configuration_commands>`.

Startup kits log configurations
===============================

The log configuration files are located in the startup kits under the local directory.

If you search for the ``log_config.json.*`` files in the startup kits workspace, you will find the following files:

.. code-block:: shell

    find . -name "log_config.json.*"

    ./site-1/local/log_config.json.default
    ./site-2/local/log_config.json.default
    ./server1/local/log_config.json.default

The server ``log_config.json.default`` is the default logging configuration used by the FL Server and clients. To overwrite the default,
you can change ``log_config.json.default`` to ``log_config.json`` and modify the configuration.

We also recommend using the :ref:`Dynamic Logging Configuration Commands <dynamic_logging_configuration_commands>`.

.. _dynamic_logging_configuration_commands:

**************************************
Dynamic Logging Configuration Commands
**************************************

When running the FLARE system (POC mode or production mode), there are two sets of logs: the site logs and job logs.
The current site log configuration will be used for the site logs as well as the log config of any new job started on that site.
In order to access the generated logs in the workspaces refer to :ref:`access_server_workspace` and :ref:`client_workspace`.

We provide two admin commands to enable users to dynamically configure the site or job level logging when running the FLARE system.
Note these command effects will last until reconfiguration or as long as the corresponding site or job is running.
However these commands do not overwrite the log configuration file in the workspace- the log configuration file can be reloaded using "reload".

- **target**: ``server``, ``client <clients>...``, or ``all``
- **config**: the log config argument can be any of the following (For more details, refer to :ref:`Log Config Argument <log_config_argument>` above):

    - path to a json log configuration file (``/path/to/my_log_config.json``)
    - predefined log mode (``concise``, ``progress``, ``msg_only``, ``full``, ``verbose``)
    - log level name or number (``debug``, ``info``, ``warning``, ``error``, ``critical``, ``30``)
    - read the current log configuration file log_config.json from the workspace (``reload``)

To configure the target site logging (does not affect currently running jobs):

.. code-block:: shell

    configure_site_log target config

To configure the target job logging (the job must be running):

.. code-block:: shell

    configure_job_log job_id target config

See :ref:`operating_nvflare` for how to use commands and :ref:`command_categories` for the default authorization policy.
