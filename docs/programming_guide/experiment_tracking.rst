.. _experiment_tracking:

###################
Experiment Tracking
###################

FLARE supports TensorBoard, MLflow and Weights & Biases (W&B). A receiver
writes metrics at the site where it runs. Clients can keep their own records,
forward events to a server receiver, or do both.

Use :ref:`experiment_tracking_apis` in a Client API training script and
:ref:`experiment_tracking_log_writer` in an executor or learner. External
and attached Client API trainers can send analytics directly to the server.
Installing a local receiver does not redirect those events or disable
existing forwarding routes.

Tracking from the Collab API
============================

To compare the clients' training losses on one dashboard, add a receiver to
your existing ``CollabRecipe`` before you run or export it.

.. code-block:: python

   from nvflare.recipe import add_experiment_tracking

   add_experiment_tracking(recipe, "tensorboard", forward_client_metrics=True)

Inside a published method, log the loss with the step you want on the horizontal
axis. The coordinator can use the same call in ``@collab.main`` to log a mean
that it computes from the replies.

.. code-block:: python

   from nvflare.collab import collab

   collab.log_scalar("train/loss", loss, step=round_number)

Supply a nonempty tag, a numeric scalar and a nonnegative integer step.
For tags that work across all three backends, use letters, numbers, underscores
and slashes, such as ``validation/accuracy``. Each backend enforces its own
naming rules. The receiver attributes each record to the site running the
call. Returning a loss to the coordinator alone creates no tracking event.

Choose where to record metrics
------------------------------

* A new Collab recipe with only a server receiver records the coordinator's
  metrics. Add ``forward_client_metrics=True`` to send client analytics to
  the server as well.
* Use ``client_side=True, server_side=False`` for client receivers only.
  To keep local copies while forwarding, use ``client_side=True`` together
  with ``forward_client_metrics=True`` and leave the server enabled.
* To add forwarding or local receivers at specific sites, call
  ``recipe.set_per_site_config(...)`` immediately after creating the recipe,
  then pass a list such as ``clients=["site-1"]`` to ``add_experiment_tracking``.

Forwarding applies to **all standard analytics events** at the selected sites.
Tags name curves. They do not control access. Every server receiver subscribed
to the forwarded event can see it. For a shared destination, configure one
server receiver and select the clients in a single call. Overlapping event
subscriptions on separate receivers can write duplicate points. Keep
credentials at the receiving site.

``log_scalar`` validates the record and fires a local event. Delivery and
storage are best effort. Check receiver logs and the saved series, including
the last step. With W&B, use increasing steps at each site. The receiver
combines tags for the same step and skips late records for earlier steps.
Let W&B generate a separate run ID for each site. A fixed ID shared by
multiple workers can mix their histories.

The :github_nvflare_link:`two-client Collab example <examples/advanced/collab/experiment_tracking>`
shows the same workload with TensorBoard, job-local MLflow and offline W&B.

.. toctree::
   :maxdepth: 1

   experiment_tracking/experiment_tracking_apis
   experiment_tracking/experiment_tracking_log_writer
