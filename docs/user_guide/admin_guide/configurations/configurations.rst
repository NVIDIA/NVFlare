.. _configurations:

###################
Configuration Files
###################

**Configuration File Format**

FLARE job and core site configuration files are `JSON <https://www.json.org/json-en.html>`_.
A ``.json.default`` file is used when the matching ``.json`` file does not exist.
The generic configuration loader no longer supports HOCON (``.conf``) or
OmegaConf (``.yml``/``.yaml``), including their ``.default`` variants.

YAML is still supported by tools that have their own YAML readers, using PyYAML.
The format depends on which tool reads the file:

.. list-table:: Configuration formats by purpose
   :header-rows: 1
   :widths: 25 10 65

   * - Purpose
     - Format
     - Examples
   * - Job definition and execution
     - JSON
     - ``meta.json``, ``config_fed_server.json``, ``config_fed_client.json``
   * - Core site settings
     - JSON
     - ``fed_server.json``, ``fed_client.json``, ``fed_admin.json``,
       ``resources.json``, ``comm_config.json``, ``log_config.json``
   * - CLI settings
     - JSON
     - ``~/.nvflare/config.json``
   * - Provisioning
     - YAML
     - ``project.yml`` and provisioning templates
   * - Deployment and study launch settings
     - YAML
     - Kubernetes/Helm manifests and ``local/study_runtime.yaml``
   * - Integration test orchestration
     - YAML
     - ``tests/integration_test/test_configs.yml`` and its test scenario files

A YAML test scenario describes which jobs to submit and which results to expect;
the job's metadata and FLARE execution configs still use JSON. Training code can
also read its own application-specific YAML files independently of FLARE's
configuration loader.

.. _config_file_locations:

**Where Configuration Files Live**

Each site workspace separates provisioned identity (``startup/``), site policy
(``local/``), and deployed jobs (one folder per job). Site configuration must be
placed in ``startup/`` or ``local/`` as listed below:

.. list-table:: Site and job configuration files
   :header-rows: 1
   :widths: 30 12 18 40

   * - File
     - Folder
     - Maintained by
     - Notes
   * - ``fed_server.json``, ``fed_client.json``, ``fed_admin.json``,
       certificates
     - ``startup/``
     - Provisioning
     - Site identity, endpoints and credentials. In secure mode, signed startup
       content is verified when the site starts; regenerate it by provisioning
       rather than editing it.
   * - ``resources.json``
     - ``local/``
     - Site admin
     - Site components and policies, such as resource managers,
       ``class_allow_list``, ``allow_log_streaming`` and
       :ref:`site metadata <site_config>`. Provisioning writes
       ``resources.json.default``.
   * - ``comm_config.json``
     - ``local/``
     - Site admin
     - :ref:`Communication settings <communication_configuration>`. Read only
       from ``local/``.
   * - ``job_resources.json``
     - ``local/``
     - Site admin
     - Optional components added only to job processes.
   * - ``authorization.json``, ``privacy.json``, ``log_config.json``
     - ``local/``
     - Site admin
     - Provisioning writes ``.default`` (``.sample`` for privacy) copies; see
       :ref:`logging_configuration`.
   * - ``*__resources.json``, ``*__p_resources.json``,
       ``*__j_resources.json``
     - ``startup/`` or ``local/``
     - Provisioning builders or site admin
     - Extra components for both, parent-only (``__p_``) or job-only
       (``__j_``) processes. Files in ``startup/`` are loaded before those in
       ``local/``.
   * - ``meta.json``, ``config_fed_server.json``, ``config_fed_client.json``
     - Job folder
     - Job author
     - Job definition and the
       :ref:`job-level variables <job_configuration>` a job may set.

**Lookup rules**

- A ``.json`` file is used when present; otherwise its ``.json.default`` copy in the
  same folder.
- Server and client processes look up site configuration in ``local/`` first, then
  ``startup/``. They do not search job folders, so a ``resources.json``,
  ``comm_config.json`` or ``fed_*.json`` file inside a job does not change site
  settings.
- ``comm_config.json`` is read only from ``local/``. When it is absent, communication
  variables come from ``NVFLARE_*`` environment variables or their built-in defaults.
- For configuration variables, command-line ``--set`` values take precedence over
  configuration files, then ``NVFLARE_*`` environment variables, then built-in
  defaults.
- Job processes read job configuration from the job's own folder. A job tunes its
  behavior through the variables and component arguments in its job configuration,
  not by shipping replacement site files.

See the sections below for more in-depth information about the different capabilities and types of configuration files:

.. toctree::
   :maxdepth: 1

   variable_resolution
   job_configuration
   server_port_consolidation
   communication_configuration
   logging_configuration
   site_config
