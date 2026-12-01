.. _nvflare_cli:

###########################
NVFlare CLI
###########################

``nvflare`` is the main command-line entry point for local development,
provisioning, distributed provisioning, job submission, and runtime operations.

Running ``nvflare -h`` shows the current command surface:

.. code-block:: none

   usage: nvflare [-h] [--version] [--format {txt,json,jsonl}]
                  [--connect-timeout CONNECT_TIMEOUT] ...

Global options
==============

- ``--version`` / ``-V``: print the installed NVFlare package version
- ``--format {txt,json,jsonl}``: select human-readable output or a JSON
  envelope. JSON Lines output is supported only by the streaming
  ``nvflare job monitor`` command; other commands reject ``jsonl``.
- ``--connect-timeout``: control the connection timeout for remote commands;
  the value must be a finite positive number

Human-readable argument errors print command help first, then the specific
message and hint. ``--format json`` prints only the JSON response or JSON
error envelope, which is intended for automation and agent-style callers.

Command groups
==============

- ``poc``: manage a local proof-of-concept deployment
- ``provision``: centralized provisioning workflow
- ``cert`` / ``package``: distributed (manual) provisioning workflow
- :ref:`auth <admin_credential_status>` verifies sign-in, shows credential status, and clears cached provider credentials.
- :ref:`pki doctor <pki_doctor>` diagnoses startup-kit credentials before deployment.
- ``deploy``: prepare existing server or client startup kits for deployment
  runtimes such as Docker or Kubernetes
- ``job``: submit and manage jobs
- ``resources``: query saved resource reports for a job or study
- ``study``: manage multi-study lifecycle (register, enroll sites, manage users)
- ``system``: inspect and operate a running FL system
- ``config``: manage local CLI settings, including startup-kit registration
  and active-kit selection
- ``recipe``: list built-in recipe families for exported jobs
- ``examples``: download release-matched runnable examples from GitHub
- ``preflight-check``: validate a provisioned startup kit before deployment
  (``preflight_check`` and ``preflight`` remain compatibility aliases)
- ``dashboard``: start the Dashboard service

Deprecated commands still exposed in help, such as ``simulator`` and
``authz_preview``, are documented only briefly and should not be used for new
workflows unless you are maintaining an older setup.

.. toctree::
   :maxdepth: 1

   fl_simulator
   poc_command
   config_command
   provision_command
   distributed_provisioning
   deploy_command
   job_cli
   resources_command
   study_command
   system_command
   cert_command
   package_command
   recipe_command
   examples_command
   preflight_check
   dashboard_command
