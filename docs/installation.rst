.. _installation:

#############
Installation
#############

This guide covers the installation of NVIDIA FLARE and its dependencies.
Before proceeding, make sure you understand the basics of federated learning
from the :ref:`fl_introduction` and have reviewed the :ref:`flare_overview` to understand what you'll be installing.

Prerequisites
=============
- Python 3.11 through 3.15
- pip
- Git for installation from source. The PyPI package and example downloader do not require Git.

Installing FLARE 2.10 with pip also installs NumPy 2.0 or later. If your
environment pins NumPy 1.x, see :ref:`numpy_2_migration`.

.. note::
   The server and client versions of nvflare must match, we do not support cross-version compatibility.

Supported Operating Systems
---------------------------
- Linux
- OSX (Note: some optional dependencies are not compatible, such as tenseal and openmined.psi)

Installation Methods
====================

.. _virtual_environment_setup:

Virtual Environment Setup
-------------------------

It is highly recommended to install NVIDIA FLARE in a virtual environment if you are not using :ref:`containerized_deployment`.
This guide briefly describes how to create a virtual environment with venv.

Virtual Environments and Packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Python's official document explains the main idea about virtual environments.
The module used to create and manage virtual environments is called `venv <https://docs.python.org/3/library/venv.html>`_.
You can find more information there. We only describe a few necessary steps for a virtual environment for NVIDIA FLARE.

Depending on your OS and the Python distribution, you may need to install the Python's venv package separately. For example, in Ubuntu
20.04, you need to run the following commands to continue creating a virtual environment with venv.

.. code-block:: shell

   $ sudo apt update
   $ sudo apt-get install python3-venv

Once venv is installed, you can use it to create a virtual environment with:

.. code-block:: shell

    $ python3 -m venv nvflare-env

This will create the ``nvflare-env`` directory in current working directory if it doesn't exist,
and also create directories inside it containing a copy of the Python interpreter,
the standard library, and various supporting files.

Activate the virtualenv by running the following command:

.. code-block:: shell

    $ source nvflare-env/bin/activate

You may find that the pip and setuptools versions in the venv need updating:

.. code-block:: shell

  (nvflare-env) $ python3 -m pip install -U pip
  (nvflare-env) $ python3 -m pip install -U setuptools

Install Stable Release
----------------------

Stable releases are available on `NVIDIA FLARE PyPI <https://pypi.org/project/nvflare>`_:

.. code-block:: shell

  $ python3 -m pip install nvflare

Optional Dependencies
^^^^^^^^^^^^^^^^^^^^^

NVFlare provides several optional dependency groups that you can install based on your needs:

* **HE** - Homomorphic Encryption support:

  .. code-block:: shell

     $ pip install nvflare[HE]

  .. note::

     ``nvflare[HE]`` installs TenSEAL on Python 3.11 through 3.13.

* **PSI** - Private Set Intersection support:

  .. code-block:: shell

     $ pip install nvflare[PSI]

  .. note::

     ``nvflare[PSI]`` installs ``openmined.psi`` on Python 3.11 through 3.13.

* **PT** - PyTorch support:

  .. code-block:: shell

     $ pip install nvflare[PT]

* **SKLEARN** - Scikit-learn support:

  .. code-block:: shell

     $ pip install nvflare[SKLEARN]

* **TRACKING** - MLflow, Weights & Biases, and TensorBoard support:

  .. code-block:: shell

     $ pip install nvflare[TRACKING]

* **MONITORING** - Datadog monitoring support:

  .. code-block:: shell

     $ pip install nvflare[MONITORING]

* **DASHBOARD** - Dashboard web interface:

  .. code-block:: shell

     $ python3 -m pip install "nvflare[dashboard]"

You can also install multiple optional dependencies at once:

.. code-block:: shell

  $ pip install nvflare[PT,SKLEARN,TRACKING]  # Install PyTorch, Scikit-learn, and tracking support

For development, you can install all dependencies (except HE and PSI on macOS):

.. code-block:: shell

  # On Linux
  $ pip install nvflare[dev]

  # On macOS
  $ pip install nvflare[dev_mac]

.. _install_from_source:

Install from Source
-------------------

To try the development version from ``main``, activate a fresh virtual
environment and run the following command. Pip uses Git to create a temporary
checkout. The development branch can change between installations.

.. code-block:: bash

   python -m pip install "git+https://github.com/NVIDIA/NVFlare.git@main"

For the :ref:`Quick Start <quickstart>`, continue with
``nvflare examples get hello-pt``. The downloader selects the same source
revision as your installation.

To edit NVFlare itself, use an editable checkout in a separate environment.

.. code-block:: bash

   git clone https://github.com/NVIDIA/NVFlare.git
   cd NVFlare
   python -m pip install -e .

You can also install with optional dependencies from source:

.. code-block:: shell

  $ pip install -e ".[dev]"  # Install all development dependencies
  $ pip install -e ".[PT,SKLEARN]"  # Install specific optional dependencies

Note on branches:

* The `main <https://github.com/NVIDIA/NVFlare/tree/main>`_ branch is the default (unstable) development branch
* The 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7 etc. branches are the branches for each major release and there are tags based on these with a third digit for minor patches

To switch to a specific branch:

.. code-block:: shell

  $ git switch 2.7  # Replace with desired version

Building Wheels
---------------

You can build wheel packages for NVFlare using the following steps:

1. Install build dependencies:

.. code-block:: shell

  $ python -m pip install build

2. Build the wheel:

.. code-block:: shell

  $ python -m build --wheel

This creates ``dist/nvflare-<version>-py3-none-any.whl``. Release builds,
local development wheels, and editable installs all use the distribution name
``nvflare``. Versioneer derives the version and source revision from the
checkout.
This applies to the main package built by the repository-root ``setup.py``.
The separate ``nvflight/setup.py`` packaging also uses one distribution name,
``nvflare-light``, for release and development builds.
This does not introduce a nightly publishing service. For unreleased features,
install from source or build a local wheel.

Install the wheel you built with pip, for example (replace the filename with
the actual wheel path):

.. code-block:: shell

  $ python -m pip install "dist/nvflare-<version>-py3-none-any.whl"

To add optional dependencies to a local wheel installation, use that same wheel
with the desired extras. This avoids asking an index for a local build that
has never been published:

.. code-block:: shell

  $ python -m pip install "dist/nvflare-<version>-py3-none-any.whl[PT]"

For an editable install, run ``python -m pip install -e ".[PT]"`` from the
same checkout instead. Keep the checkout unchanged when using
``nvflare examples get`` so the catalog can select its matching revision.

Migrating an existing nvflare-nightly installation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Older source builds used the distribution name ``nvflare-nightly``. That name
is retired for new builds; public nightly publishing is not being resumed.
Pip treats the two names as separate distributions even though both install
``nvflare`` modules, so installing the new package does not remove the old one.

Use a new virtual environment, or remove both distributions before reinstalling
the desired wheel or source checkout. Removing both first also repairs an
environment where the distributions shared files:

.. code-block:: shell

  $ python -m pip uninstall nvflare-nightly nvflare
  $ python -m pip install -e ".[PT]"  # Run from the desired NVFlare checkout

Build scripts should look for ``nvflare-*.whl`` rather than
``nvflare_nightly-*.whl``. Dependencies on ``nvflare-nightly`` must be changed
to ``nvflare`` with an appropriate version constraint. A development version
still needs to satisfy that constraint; using one name does not make an
incompatible version acceptable to pip.

Migrating an existing nvflare-light-nightly installation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

NVFlight builds use ``nvflare-light`` with the version supplied through
``NVFL_VERSION``.
Older development builds used ``nvflare-light-nightly``; pip treats that name
as a separate distribution even though both install the same Python modules.

Use a new virtual environment, or remove both NVFlight distributions before
reinstalling the desired local wheel (replace the filename with its actual path):

.. code-block:: shell

  $ python -m pip uninstall nvflare-light-nightly nvflare-light
  $ python -m pip install "/path/to/nvflare_light-<version>-py3-none-any.whl"

Update build scripts expecting ``nvflare_light_nightly-*.whl`` to use
``nvflare_light-*.whl``, and dependencies on ``nvflare-light-nightly`` to
``nvflare-light`` with an appropriate version constraint. Development versions
must still satisfy that constraint.

NVFlight is a separate lightweight distribution, not an alternative name for
the full NVFlare package. Keep it in a separate environment from ``nvflare``
because both provide ``nvflare`` Python modules.

Running the Build with a Specific Python Version
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Run the build module with the desired Python interpreter:

.. code-block:: shell

  $ python3.14 -m pip install build
  $ python3.14 -m build --wheel

.. note::
   With the default build configuration, the wheel is tagged ``py3-none-any``.
   The build does not use ``PYTHON`` or ``PLATFORM`` environment variables to
   select the interpreter or platform tag.

Next Steps
==========
After completing the installation:

1. Follow the :ref:`quickstart` guide to run your first federated learning example
2. Learn more about different ways to use NVFlare in the :ref:`getting_started` guide
3. Explore more examples in the :ref:`example_applications` section
4. When ready for production, see :ref:`deployment_overview` for deployment guidance
