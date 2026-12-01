.. _whats_new:

.. note::

   Upcoming in FLARE 2.10: PyTorch ``FedOptRecipe`` cross-site evaluation reuses
   the recipe's configured ``model_locator``, including a custom locator.

.. note::

   Upcoming in FLARE 2.10: a server job's final report or observed process exit
   closes the job-result decision. The isolated server job sends that report
   after required workspace-result uploads succeed; upload failure remains a
   job failure. Late client failures, heartbeats, and admin
   aborts cannot rewrite that result. An admin abort during the remaining
   client-outcome or statistics wait ends the wait and cancels remaining client
   jobs while preserving the server result. The reply says that execution has
   ended and the result is being finalized. The ``nvflare job abort`` CLI reports
   the action as ``REQUESTED`` and includes the server's message, rather than
   claiming that the stored job status is already ``ABORTED``. The existing
   configurable outcome wait (900 seconds by default) and failed/aborted-job
   statistics grace (up to 20 seconds) remain supported.

.. include:: release_notes/flare_290.rst

Please refer to :ref:`previous_release` for previous releases.
