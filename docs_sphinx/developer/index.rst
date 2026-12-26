Developer's guide
=================

This section is intended as a guide to how Brian functions internally for
people developing Brian itself, or extensions to Brian. It may also be of some
interest to others wishing to better understand how Brian works internally.

If you use `VS code <https://code.visualstudio.com/>`_ as your development
environment, it will offer to automatically build a Brian development
`Docker <https://www.docker.com/>`_ container when you open the repository,
with all the required dependencies installed and configured. Further
`documentation <https://github.com/brian-team/brian2/blob/master/.devcontainer/README.md>`_
for this approach can be found in the ``.devcontainer`` directory.


Setting up a development environment
------------------------------------

The recommended way to install Brian for development is an editable install
into a dedicated Python environment, e.g. a virtual environment created with
`venv`_ or `conda`_. From the root of the repository, run::

    pip install -e ".[test]"

With conda, for example::

    conda create -n brian2-dev python=3.13
    conda activate brian2-dev
    pip install -e ".[test]"

An editable install makes changes to the source code take effect immediately,
without reinstalling Brian. The ``test`` extra installs ``pytest`` and the
other packages required to run the test suite (see :doc:`guidelines/testing`).
Use ``pip install -e ".[test,docs]"`` to also install the dependencies needed
for building the documentation. Alternatively, you can use the VS Code
development container described above, which provides a preconfigured
environment.

.. _venv: https://docs.python.org/3/library/venv.html
.. _conda: https://docs.conda.io/

.. toctree::
   :maxdepth: 2

   guidelines/index
   units
   equations_namespaces
   variables_indices
   preferences
   functions
   codegen
   standalone
   openmp
   devices
   GSL
