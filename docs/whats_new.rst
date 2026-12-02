.. _whats_new:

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

.. include:: release_notes/flare_290.rst

Please refer to :ref:`previous_release` for previous releases.
