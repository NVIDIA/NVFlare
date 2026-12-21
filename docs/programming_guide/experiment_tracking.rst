.. _experiment_tracking:

###################
Experiment Tracking
###################

FLARE supports TensorBoard, MLflow and Weights & Biases (W&B).
With centralized tracking, the FLARE server collects records from clients
so you can compare sites in one dashboard. This is the default when you
enable tracking on a ``CollabRecipe``.

You can also configure :ref:`client receivers <recipe_tracking_options>`.
A client receiver can write to a remote service and leaves existing
forwarding routes active. Check both before logging sensitive data.

Use :ref:`experiment_tracking_apis` in a Client API training script,
:ref:`experiment_tracking_log_writer` in an executor or learner, or
:ref:`experiment_tracking_collab` in a Collab trainer or coordinator.

.. toctree::
   :maxdepth: 1

   experiment_tracking/experiment_tracking_apis
   experiment_tracking/experiment_tracking_log_writer
   experiment_tracking/experiment_tracking_collab
