Getting Started
===============

Why separate environments?
--------------------------

Training and documentation have different constraints. Training uses a Python
virtual environment containing the full JAX, Tunix, model, dataset, and TPU
stack. Documentation and plotting use Conda with Sphinx, TensorBoard event
readers, and Matplotlib. This prevents docs tooling from changing a validated
accelerator environment.

Prerequisites
-------------

- Conda or Miniforge
- Git and ``make``
- Python 3.12-compatible platform
- One Google Cloud V6e-1 TPU-enabled VM from the CT6E machine series for
  reproducing the reported training runs; documentation and figure builds do
  not require a TPU

Training environment
--------------------

The training environment is TPU-specific and is not expected to install on a
normal workstation. On the TPU VM, run the repository bootstrap script. It
creates or updates ``~/venvs/tunix`` and installs the pinned requirements and
upstream accelerator libraries in the required order::

   ./bootstrap.sh
   source ~/venvs/tunix/bin/activate

Confirm that JAX sees the expected accelerator::

   python -c "import jax; print(jax.default_backend(), jax.devices())"

The result must report ``tpu`` before starting a costly run. Do not install the
documentation toolchain into this virtual environment.

Documentation and figures environment
-------------------------------------

Create the independent lightweight environment::

   conda env create -f environment-docs.yml
   conda activate tpu-docs

Build the HTML documentation::

   make -C docs html

The site is written to ``docs/_build/html/index.html``. Regenerate the figures
from the committed TensorBoard events with the same environment::

   python tools/plot_tensorboard_metrics.py

Updating environments
---------------------

The bootstrap script updates the training virtual environment idempotently.
Update the documentation environment directly when its YAML changes::

   ./bootstrap.sh
   conda env update -f environment-docs.yml --prune

Do not install documentation packages into ``~/venvs/tunix`` merely to build
the site; activate ``tpu-docs`` instead.

Credentials and local state
---------------------------

Training may require ``WANDB_API_KEY``, ``HF_TOKEN``, ``KAGGLE_USERNAME``, and
``KAGGLE_KEY``. Export them in the shell or place them in an ignored ``.env``
file. Never commit credentials, downloaded datasets, checkpoints, W&B caches,
or local log files.
