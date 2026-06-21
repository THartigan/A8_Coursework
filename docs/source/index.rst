GRPO Fine-Tuning Gemma 3
========================

.. rst-class:: lead

Reproducible training and evaluation of ``google/gemma-3-1b-it`` on GSM8K
using Tunix GRPO and LoRA adapters on Google TPU hardware.

The project combines a group-relative policy optimisation pipeline, structured
reasoning and answer rewards, controlled experiment profiles, bootstrap
evaluation, and committed artifacts supporting the accompanying report.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Getting Started
      :link: getting_started
      :link-type: doc

      Create the isolated training and documentation environments.

   .. grid-item-card:: Training Workflow
      :link: training
      :link-type: doc

      Prepare credentials, inspect profiles, train, monitor, and resume runs.

   .. grid-item-card:: Evaluation
      :link: evaluation
      :link-type: doc

      Evaluate adapters and the base model with reproducible decoding.

   .. grid-item-card:: Results and Figures
      :link: results
      :link-type: doc

      Understand committed artifacts and regenerate publication figures.

Quick start
-----------

Create the TPU training virtual environment and the independent local
documentation environment from the repository root::

   ./bootstrap.sh
   conda env create -f environment-docs.yml

Build this site without loading the TPU training stack::

   conda activate tpu-docs
   make -C docs html

.. toctree::
   :maxdepth: 2
   :caption: Contents

   getting_started
   architecture
   training
   evaluation
   results
   testing
   api/index
