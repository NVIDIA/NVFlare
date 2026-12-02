.. _scatter_and_gather_workflow:

Scatter and Gather Workflow
---------------------------
The federated scatter and gather workflow is an included reference implementation of the default workflow in previous versions
of NVIDIA FLARE, with a server aggregating results from clients that have produced shareable results from their trainer.

At the core, the ``control_flow`` of :class:`nvflare.app_common.workflows.scatter_and_gather.ScatterAndGather` is a for loop:

.. image:: ../../resources/fed_sag_round.png
    :height: 400px

At the end of result collection, the workflow waits for any active contribution-acceptance callback
to finish and closes the round before firing ``BEFORE_AGGREGATION``. Results arriving after closure
are ignored, including during aggregation, persistence, and reset. Acceptance reopens when the next
round starts. No result is accepted before the first round number is assigned.
This behavior applies to every aggregator configured with ``ScatterAndGather`` and
``ScatterAndGatherScaffold``.

While a round is open, the workflow passes every result to the aggregator, including a late result
of an earlier round's task. Whether a result from another round is used is the aggregator's decision.
The built-in aggregators compare the result's contribution-round cookie with the current round and
discard a result that does not match. A custom aggregator that does not check the round receives
such results, and may use them, for example to weigh an update by its staleness.

Abort, stop, and exception cleanup close acceptance without waiting for an active callback.
Only normal aggregation waits for the workflow's acceptance lock, and that wait responds to abort or stop.
Already executing acceptance functions and event handlers must finish or handle their own cancellation.

Subclasses that override ``control_flow`` should call ``_open_round()`` before dispatching each round,
use ``_aggregate_train_results(fl_ctx, abort_signal)`` to close the round and aggregate, and call ``_close_round()``
when leaving the workflow, including on abort or exception.
The aggregation helper returns an empty ``Shareable`` on abort or stop; check ``_check_abort_signal``
immediately afterward and exit before processing the result.

The research controllers
:github_nvflare_link:`ScatterAndGatherFedSM <research/fed-sm/jobs/fedsm_prostate/app/custom/workflows/scatter_and_gather_fedsm.py>`
and
:github_nvflare_link:`ScatterAndGatherAutoFedRL <research/auto-fed-rl/src/autofedrl/autofedrl_scatter_and_gather.py>`
override their training loops and have not adopted these helpers. They retain their existing
late-result limitation; the round-closure guarantees above require adopting the helper contract.

Trainer
^^^^^^^
A :class:`Trainer<nvflare.app_common.executors.trainer.Trainer>` is a type of :class:`Executor<nvflare.apis.executor.Executor>` in NVIDIA FLARE.

The ``execute()`` method needs to get the required information from the ``Shareable``,
use that in its training process, then returning the local training result as a ``Shareable``.

You will need to configure your own ``Trainer`` in config_fed_client.json.
Example FL configurations can be found in :ref:`application`.

Learnable
^^^^^^^^^
:class:`Learnable<nvflare.app_common.abstract.learnable.Learnable>` is the result of an FL application.
For example, in the deep learning scenario, it can be the model weights.
In the AutoML case, it can be the network architecture.

A :class:`LearnablePersistor<nvflare.app_common.abstract.learnable_persistor.LearnablePersistor>` defines how to load
and save a ``Learnable``. ``Learnable`` is a subset of the model file (which can contain other data like LR schedule)
which is to be learned, like the model weights.

.. _aggregator:

Aggregator
^^^^^^^^^^
:class:`Aggregator<nvflare.app_common.abstract.aggregator.Aggregator>` defines the aggregation algorithm to aggregate the ``Shareable``.
For example, a simple aggregator would be just average all the ``Shareable`` of the same round.

Below is the signature for an aggregator.

.. literalinclude:: ../../../nvflare/app_common/abstract/aggregator.py
    :language: python
    :lines: 22-

Example with Scatter and Gather Workflow
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
See the :github_nvflare_link:`Hello Numpy Example <examples/hello-world/hello-numpy>` for an example application with
the scatter and gather workflow.
