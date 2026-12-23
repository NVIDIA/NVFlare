.. _whats_new:

.. note::

   FLARE 2.10 drops support for NumPy 1.x. See :ref:`numpy_2_migration` for
   guidance on dependency updates and changes to type promotion.

.. note::

   In FLARE 2.10, ``StatisticsPrivacyFilter`` blocks the client result if
   ``result_cleanser_ids`` is empty or a listed cleanser is missing or disabled.
   Earlier versions silently skipped unavailable cleansers. Before upgrading,
   register and enable every cleanser required by your policy. Remove an ID
   only if the policy no longer requires that cleanser.
   See :ref:`federated_statistics`.

.. note::

   Upcoming in FLARE 2.10: job export no longer copies the source of a
   component class that comes from an installed package into an app's
   ``custom`` folder. Such a class, for example ``torch.nn.Linear``, is
   referenced by class path only, and an app that held only such classes is no
   longer BYOC. Scripts and files added to a job explicitly are packaged as
   before. See :ref:`installed_package_export_migration`.

.. note::

   Upcoming in FLARE 2.10: PyTorch ``FedOptRecipe`` cross-site evaluation reuses
   the recipe's configured ``model_locator``, including a custom locator.

.. note::

   Upcoming in FLARE 2.10: once a server job has reported its final status or
   its process has exited, a late client failure or a late server-job heartbeat
   no longer changes the job's result. A server job that fails to initialize,
   including a component that raises while handling ``START_RUN``, now reports
   the failure itself and the job ends as ``FINISHED:EXECUTION_EXCEPTION``.
   ``shutdown`` is refused while a job is starting.

.. note::

   Upcoming in FLARE 2.10: an expired ``LazyAggregator.accept_timeout`` (default: 600 seconds)
   now raises ``TimeoutError`` and fails the job before aggregating or saving that round.
   Previously it logged a warning and continued, which could let pending worker updates
   contaminate a later round. The failed aggregator instance must be discarded.

.. include:: release_notes/flare_290.rst

Please refer to :ref:`previous_release` for previous releases.
