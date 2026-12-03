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

- Search roots are checked in the supplied order. Within each root, recursive
  lookup tries ``.json`` before ``.json.default``. Thus a ``local/x.json.default``
  wins over ``startup/x.json``, while a nested ``x.json`` wins over a root-level
  ``x.json.default`` within the same search root.
  This selects a whole file: missing keys in a selected ``.json`` do not fall back
  to the matching ``.json.default``.
- For duplicate filenames within one search root, the root directory is checked
  first, followed by depth-first traversal of child directories in lexical order.
  Extra resource files are loaded from ``startup/`` before ``local/``, in the
  declared pattern order (common, then the applicable parent/job pattern) and
  lexical filename order per pattern.
  Filesystem enumeration order does not choose the winner.
- Server and client processes look up site configuration in ``local/`` first, then
  ``startup/``. They do not search job folders, so a ``resources.json``,
  ``comm_config.json`` or ``fed_*.json`` file inside a job does not change site
  settings.
- ``comm_config.json`` is read only from ``local/``. When it is absent, communication
  variables use explicit startup overrides, ``NVFLARE_*`` environment variables,
  or their built-in defaults.
- For variables read through ``ConfigService``, precedence is: parsed startup
  arguments, command-line ``--set`` values, the configuration dictionary or section
  requested by the caller, ``NVFLARE_*`` environment variables, then the caller's
  default. If the caller supplies several configuration sources, the first source
  containing the variable wins. Relay startup registers its arguments and ``--set``
  values using the same rule.
- Site configuration is registered before site components are constructed. Resolved
  job configuration is registered before job components are constructed. Variable
  getters resolve their loaded sources on every call; previously recorded values
  are diagnostic information and cannot override a later lookup.
- Job processes read job configuration from the job's own folder. A job tunes its
  behavior through the variables and component arguments in its job configuration,
  not by shipping replacement site files.
- Component constructor arguments are passed from the resolved ``args`` dictionary;
  they are not automatically replaced by same-named ``--set`` or environment values.
  See :ref:`variable_resolution` for references inside those arguments.

**Missing values, conversions and updates**

- ``0``, ``false``, the empty string and an empty dictionary are configured values,
  not requests to continue to a lower-priority source.
- A missing key or JSON ``null`` in a configuration dictionary/section is skipped;
  lookup continues through the remaining configuration sources and environment.
  A field present with Python ``None`` in parsed startup arguments (including a
  parser default) or the override dictionary selects the caller's default and
  stops fallback. The literal strings ``"None"`` and ``"null"`` are strings, not
  Python ``None``.
- After a source wins, its value is converted by the requested getter. A conversion
  error is reported rather than silently selecting a lower-priority source.
  Existing boolean conversion accepts booleans, integer zero/nonzero, and strings:
  ``true``, ``t``, ``yes``, ``y`` and ``1`` are true, ignoring case; other strings
  are false.
- Determinism applies to the same input values, search roots, requested source
  order, getter type and default. A later update to a source can intentionally
  change a later lookup. Callers requiring an atomic update of multiple settings
  must serialize that update with readers; getters do not provide a multi-setting
  snapshot transaction.

Most components read their settings during initialization. Changing a file or an
environment variable does not automatically reconfigure an existing component or
connection. Reload the relevant configuration and recreate affected components, or
restart the process, as appropriate.

See the sections below for more in-depth information about the different capabilities and types of configuration files:

.. toctree::
   :maxdepth: 1

   variable_resolution
   job_configuration
   server_port_consolidation
   communication_configuration
   logging_configuration
   site_config
