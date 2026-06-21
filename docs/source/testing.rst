Testing and Validation
======================

Unit tests
----------

Run tests in the training virtual environment, which includes dataset
dependencies::

   source ~/venvs/tunix/bin/activate
   python -m pytest -q

The fast tests cover number extraction and normalisation, reward-adjacent
answer handling, aggregate evaluation metrics, and deterministic bootstrap
confidence intervals. MetaMath tests additionally exercise filtering and
dataset formatting and may require dataset access.

Documentation checks
--------------------

Use the separate documentation environment::

   conda activate tpu-docs
   make -C docs clean html
   make -C docs linkcheck

The normal HTML build checks all local cross-references with warnings promoted
to errors. ``linkcheck`` also validates external links and therefore requires
network access.

Pre-submission verification
---------------------------

Before publishing a revision:

#. run the unit and integration tests;
#. build the documentation from a clean directory;
#. regenerate figures from committed TensorBoard events;
#. inspect ``git status`` for credentials, caches, and accidental outputs;
#. verify that commands in the README match the Sphinx documentation;
#. open the report and representative evaluation JSON files.
