Results and Figures
===================

Committed artifacts
-------------------

``results/eval_results_final/`` contains final evaluation JSON files.
``results/tensorboard_final/`` contains the event streams used for analysis,
and ``results/plots/tensorboard_final/`` contains rendered publication figures.
The project report is available at ``report/report.pdf``.

Treat these committed files as submission artifacts. Generate exploratory
outputs under separate paths so the evidence supporting the report is not
silently overwritten.

Regenerating figures
--------------------

Figure generation belongs to the lightweight ``tpu-docs`` environment::

   conda activate tpu-docs
   python tools/plot_tensorboard_metrics.py

The default input and output directories are the committed TensorBoard and plot
directories. Use ``--help`` to inspect overrides before plotting another event
set::

   python tools/plot_tensorboard_metrics.py --help

The plotting utility keeps reward scales and experiment annotations aligned
with the training profiles while remaining independent of the TPU stack.

Building documentation
----------------------

The same environment renders this site::

   make -C docs clean html

Sphinx treats warnings as errors, so stale references and malformed API pages
fail the build rather than producing a superficially successful site.

