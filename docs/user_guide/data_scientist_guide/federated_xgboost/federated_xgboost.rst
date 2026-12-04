:orphan:

##############################
Federated XGBoost with NVFlare
##############################

.. deprecated:: 2.10

   NVFlare's XGBoost integration is deprecated as of NVFlare 2.10.
   Existing APIs remain available in 2.10. This includes tree-based
   bagging/cyclic and horizontal/vertical histogram-based training.

XGBoost (https://github.com/dmlc/xgboost) is an open-source project that
implements machine learning algorithms under the Gradient Boosting framework.
It is an optimized distributed gradient boosting library designed to be highly
efficient, flexible and portable.
This implementation uses MPI (message passing interface) for client
communication and synchronization.

MPI requires the underlying communication network to be perfect - a single
message drop causes the training to fail.

This is usually achieved via a highly reliable special-purpose network like NCCL.

The open-source XGBoost supports federated paradigm, where clients are in different
locations and communicate with each other with gRPC over internet connections.

We introduce federated XGBoost with NVFlare for a more reliable federated setup.

.. toctree::
   :maxdepth: 1

   secure_xgboost_user_guide
   reliable_xgboost_design
   reliable_xgboost_timeout
   secure_xgboost_design

