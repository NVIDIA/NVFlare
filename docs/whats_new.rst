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

.. note::

   Upcoming in FLARE 2.10: a client job failure reported while the server job is
   running no longer fails the whole job. The server job is told that the client's
   job is gone and applies the job's ``min_clients`` and ``mandatory_clients``
   policy: the job fails only when no client is left, fewer than ``min_clients``
   remain, or a mandatory client is lost. A job that fails this way ends as
   ``FINISHED:EXECUTION_EXCEPTION``, whatever failure code the client reported.
   A client that reports an unsafe component still aborts the job. The same policy
   now applies to an external-process Client API trainer that is lost after its
   lazy result envelope was accepted, which failed the run unconditionally in 2.9.

.. note::

   Upcoming in FLARE 2.10: an expired ``LazyAggregator.accept_timeout`` (default: 600 seconds)
   now raises ``TimeoutError`` and fails the job before aggregating or saving that round.
   Previously it logged a warning and continued, which could let pending worker updates
   contaminate a later round. The failed aggregator instance must be discarded.

.. include:: release_notes/flare_290.rst

Please refer to :ref:`previous_release` for previous releases.
