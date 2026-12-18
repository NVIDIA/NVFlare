.. _experiment_tracking:

###################
Experiment Tracking
###################

FLARE supports TensorBoard, MLflow and Weights & Biases (W&B). Choose where
to run the receivers that write your experiment records.

* **Decentralized tracking** with ``client_metrics="client"`` gives each
  client its own receiver. Sites can manage their own tracking destinations.
  Comparing records across sites requires access to those destinations.
* **Centralized tracking** with ``client_metrics="server"`` routes standard
  analytics events to a receiver on the FLARE server. You can compare sites
  in one dashboard. These events can include parameters, text and tags as
  well as numeric metrics.

See :ref:`add_experiment_tracking <recipe_tracking_options>` for recipe options.

You can run receivers on both clients and the server. Before logging sensitive
data, check both the forwarding routes in your job and the backend each
receiver uses. For example, FedAvg recipes can already forward client analytics
to the server, and a client receiver can write to a remote tracking service.
Adding a client receiver leaves existing forwarding routes in place.

Use :ref:`experiment_tracking_apis` in a Client API training script,
:ref:`experiment_tracking_log_writer` in an executor or learner, or
:ref:`experiment_tracking_collab` in a Collab trainer or coordinator.

.. toctree::
   :maxdepth: 1

   experiment_tracking/experiment_tracking_apis
   experiment_tracking/experiment_tracking_log_writer
   experiment_tracking/experiment_tracking_collab
