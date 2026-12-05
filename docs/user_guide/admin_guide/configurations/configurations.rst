.. _configurations:

###################
Configuration Files
###################

**Configuration File Format**

FLARE job and core site configuration files are `JSON <https://www.json.org/json-en.html>`_.
A ``.json.default`` file is used when the matching ``.json`` file does not exist.

Site startup merges ``fed_server.json``, ``fed_client.json`` or ``fed_admin.json``
with ``resources.json`` and any extra resource files. When two files set the same
key to values of the same JSON type, the earlier file wins; ``components`` lists
are combined. Startup stops with an error naming the file and the key path
(for example ``admin.admin_timeout``) when the files set the same key to:

- values of different JSON types, for example ``"admin_timeout": 10`` in one file
  and ``10.0`` in the other;
- lists of different lengths;
- lists whose items are not objects, such as a list of strings.

To fix it, remove the redundant setting or give it the same JSON type.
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

Provisioned site workspaces separate identity (``startup/``), site policy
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
       rather than editing it. Relays read ``rootCA.pem`` only from ``startup/``.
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
     - :ref:`Communication settings <communication_configuration>` for provisioned
       servers, clients, their job processes and relays; see the scope rule below.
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
       (``__j_``) processes. Settings in ``startup/`` extras win over conflicting
       settings in ``local/`` extras; component lists are combined.
   * - ``meta.json``, ``config_fed_server.json``, ``config_fed_client.json``
     - Job folder
     - Job author
     - Job definition and the
       :ref:`job-level variables <job_configuration>` a job may set.

**Lookup rules**

- **Keep site and job settings separate.** Use the site folders in the table above.
  Server/client site configuration searches ``local/`` before ``startup/`` and
  excludes deployed job folders. Jobs configure their own documented variables
  and component arguments in ``config_fed_server.json`` and
  ``config_fed_client.json``; job files do not replace site configuration.
- **Defaults are whole-file fallbacks.** Within a search root, ``name.json`` wins
  over ``name.json.default``. Search-root priority comes first, so a
  ``local/name.json.default`` wins over ``startup/name.json`` when both folders
  are searched. Missing keys in a selected ``.json`` do not come from its
  ``.json.default`` copy.
- **Earlier resource files win conflicting settings; component lists are combined.**
  Merge priority is ``fed_server.json`` or ``fed_client.json``, then
  ``resources.json``, then optional ``job_resources.json`` for job processes, then
  ``startup/`` extras, then ``local/`` extras. The base files beat all extras, and
  ``startup/`` extras beat ``local/`` extras. Within each extras folder, common
  files precede the applicable parent/job files; lexical filename order breaks
  ties within each group, with the earlier filename winning.
- **Communication-file scope is process-specific.** Provisioned servers, clients,
  their job processes and relays read only ``local/comm_config.json``, or
  ``local/comm_config.json.default`` when it is absent; copies in subfolders of
  ``local/`` are ignored. When neither file exists, supported startup overrides, environment variables and
  built-in defaults apply. The simulator and ``IPCAgent`` search their own
  configuration folders; the ``local/``-only rule does not cover them.
- **Supported runtime overrides have a fixed priority.** Parsed startup arguments
  win over ``--set`` values, then the setting's configuration, then ``NVFLARE_*``
  environment variables, then its default. Jobs retain their documented tuning
  options. Restart the affected process after changing configuration unless the
  feature provides a documented reload command.

Component authors can find lookup mechanics, value conversion and update behavior
in :ref:`runtime_variable_lookup`.

See the sections below for more in-depth information about the different capabilities and types of configuration files:

.. toctree::
   :maxdepth: 1

   variable_resolution
   job_configuration
   server_port_consolidation
   communication_configuration
   logging_configuration
   site_config
