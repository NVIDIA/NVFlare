.. _system_configuration:

######################
System Configuration
######################

NVIDIA FLARE's behavior is controlled through configuration files. This section covers
all configurable aspects of the system.

.. toctree::
   :maxdepth: 1
   :hidden:

   configurations
   communication_configuration
   variable_resolution
   server_port_consolidation

Configuration Formats & Files
=============================

- :doc:`Configuration Files <configurations>` -- Supported formats, file locations, lookup order, and configuration reference

Communication & Networking
==========================

- :doc:`Communication Configuration <communication_configuration>` -- CellNet, gRPC, and connectivity settings
- :doc:`Single-Port Server Deployment <server_port_consolidation>` -- Simplified single-port setup

Job Configuration
=================

- :doc:`Variable Resolution <variable_resolution>` -- Variable substitution in job configs
