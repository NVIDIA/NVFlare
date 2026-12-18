.. _experiment_tracking:

###################
Experiment Tracking
###################

FLARE supports TensorBoard, MLflow and Weights & Biases (W&B).
Use :ref:`add_experiment_tracking <recipe_tracking_options>` to choose
where to run receivers.

* **Decentralized tracking** lets each client choose its own destination.
  Comparing records across sites requires access to those destinations.
* **Centralized tracking** forwards client analytics to a receiver on
  the FLARE server so you can compare sites in one dashboard.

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
