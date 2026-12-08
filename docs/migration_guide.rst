.. _migration_guide:

################
Migration Guide
################

This guide covers API and configuration changes when upgrading between FLARE releases.

Tracking Backend Approval on the 2.7 Branch
===========================================

Review the changes below if your jobs use MLflow, Weights & Biases, or custom
container streaming. Container streams now support only exact ``dict``,
``list``, ``set``, and ``collections.OrderedDict`` values. Convert custom
container subclasses to one of these types before sending or registration.
See the :github_nvflare_link:`streaming guide
<examples/advanced/streaming/README.md>` for the supported wire types.

MLflow Tracking Backend by Site
-------------------------------

Jobs that previously supplied an external ``tracking_uri`` must use an endpoint
approved by the receiving site's administrator. Configure one endpoint per
receiving site in its canonical ``local/resources.json`` or its
``resources.json.default`` fallback:

.. code-block:: json

   {
     "mlflow_tracking_uri": "https://mlflow.example.com"
   }

The job author enables tracking with
``add_experiment_tracking(recipe, "mlflow")``. An older job with the exact configured URI remains
valid; a different URI fails during receiver initialization. Without a site
endpoint, omit ``tracking_uri`` to use job-local SQLite; the database and
artifacts stay inside the job results. The default store moves from the
``mlflow/`` directory to ``mlflow.db`` in the same job result directory.
Every FileStore backend, including one under the job results, requires site
approval. If your MLflow version requires FileStore opt-in, set
``MLFLOW_ALLOW_FILE_STORE=true`` in the receiving process.

A job-local run using MLflow's built-in ``Default`` experiment may point to
artifacts outside the job and be rejected. Use a named experiment; the
receiver's default name is ``FLARE FL Experiment``. See
:doc:`programming_guide/experiment_tracking/experiment_tracking_apis`
for the configuration and storage rules.

Weights & Biases Backend Approval
---------------------------------

Jobs using ``WandBReceiver`` with a custom ``wandb_args.settings.base_url``
require receiving-site approval unless the URL matches that site's
``WANDB_BASE_URL``. When that variable is unset, the receiver uses the saved
global W&B host, with the cloud endpoint as the final default. Add trusted URLs
to ``wandb_base_urls`` in the receiving site's canonical ``local/resources.json``
or its default fallback. Apply this at every site running the receiver, including
client-side tracking. Job settings cannot provide proxy overrides or disable TLS
verification. See :ref:`experiment_tracking_log_writer` for configuration.

Upgrading from 2.7.0/2.7.1 to 2.7.2
======================================

Recipe API Changes
------------------

**initial_model renamed to model**

The ``initial_model`` parameter in all recipes has been renamed to ``model`` for clarity:

.. code-block:: python

    # Before (2.7.0/2.7.1)
    recipe = FedAvgRecipe(
        ...
        initial_model=SimpleNetwork(),
    )

    # After (2.7.2)
    recipe = FedAvgRecipe(
        ...
        model=SimpleNetwork(),
    )

The ``model`` parameter now also accepts dict-based configuration with optional pretrained checkpoint:

.. code-block:: python

    recipe = FedAvgRecipe(
        ...
        model={"path": "my_module.MyModel", "args": {"hidden_size": 256}},
        initial_ckpt="pretrained.pt",
    )

**PTFedAvgEarlyStopping merged into PTFedAvg**

``PTFedAvgEarlyStopping`` has been merged into ``PTFedAvg`` with InTime aggregation support.
A backward-compatible alias is provided, but new code should use ``PTFedAvg``:

.. code-block:: python

    # Before
    from nvflare.app_opt.pt.fedavg_early_stopping import PTFedAvgEarlyStopping
    controller = PTFedAvgEarlyStopping(...)

    # After
    from nvflare.app_opt.pt.fedavg import PTFedAvg
    controller = PTFedAvg(...)

MONAI Integration
------------------

The separate ``nvflare-monai`` wheel package is deprecated. Use the Client API directly
for MONAI integration. See the updated examples in ``examples/advanced/monai/`` and the
`MONAI Migration Guide <https://github.com/NVIDIA/NVFlare/blob/main/integration/monai/MIGRATION.md>`_.

New Features (No Migration Required)
--------------------------------------

The following 2.7.2 features work automatically with no code changes:

- **TensorDownloader**: Transparent memory optimization for PyTorch model weight transfer.
  See :ref:`tensor_downloader`.
- **Server-side memory cleanup**: Automatic garbage collection and heap trimming.
  See :doc:`/programming_guide/memory_management`.

Backward Compatibility
-----------------------

- **Job Config API**: Existing ``FedJob``-based configurations continue to work alongside the new Recipe API.
- **Config-based Jobs**: JSON/YAML configuration-based jobs continue to work as before.
- **Executor/ModelLearner APIs**: Still functional but no longer the recommended pattern. Use Recipe API + Client API for new projects.

For the full list of changes, see the :doc:`What's New in 2.7.2 </release_notes/flare_272>` release notes.

Upgrading from 2.5/2.6 to 2.7
================================

FLARE 2.7.0 introduced several major changes:

- **Job Recipe API** (technical preview): A higher-level API for creating FL jobs. See :ref:`job_recipe`.
- **Client API** is now the recommended pattern for all new FL jobs.
- **Hierarchical FL**: New relay-based communication hierarchy for large-scale deployments.
  See :ref:`flare_hierarchical_architecture`.
- **Edge & Mobile**: Federated training on mobile devices (iOS/Android) with ExecuTorch.
  See :ref:`mobile_training`.
- **File Streaming**: Pull-based file download for large model transfers.
  See :ref:`file_streaming`.

For migrating from the older FLAdminAPI to the Client API, see :doc:`Migrating to FLARE API </programming_guide/migrating_to_flare_api>`.

For the full list of 2.7.0 changes, see :doc:`/release_notes/flare_270`.
