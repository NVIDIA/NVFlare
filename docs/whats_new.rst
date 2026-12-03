.. _whats_new:

.. note::

   Upcoming in FLARE 2.10: PyTorch ``FedOptRecipe`` cross-site evaluation reuses
   the recipe's configured ``model_locator``, including a custom locator.

.. note::

   Upcoming in FLARE 2.10: an expired ``LazyAggregator.accept_timeout`` (default: 600 seconds)
   now raises ``TimeoutError`` and fails the job before aggregating or saving that round.
   Previously it logged a warning and continued, which could let pending worker updates
   contaminate a later round. The failed aggregator instance must be discarded.

.. include:: release_notes/flare_290.rst

Please refer to :ref:`previous_release` for previous releases.
