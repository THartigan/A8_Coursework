Training
========

Hardware
--------

All reported training runs were performed on one Google Cloud V6e-1
TPU-enabled VM from the CT6E machine series. The five-hour compute budget stated
for each experiment therefore refers to five hours on this single-VM
configuration.

Pre-flight checks
-----------------

Activate ``~/venvs/tunix``, set credentials, and verify that JAX reports TPU
devices::

   source ~/venvs/tunix/bin/activate

Run long jobs inside ``tmux`` so they survive SSH disconnections.

Experiment profiles
-------------------

The manifest at ``configs/experiments.json`` captures the configurations used
for the controlled comparisons. Inspect it through the launcher rather than
manually interpreting environment overrides::

   python scripts/run_experiment.py list
   python scripts/run_experiment.py show baseline --experiment-name baseline-5h

``show`` prints the resolved environment and command without launching a run.
Start a selected profile with::

   python scripts/run_experiment.py run baseline --experiment-name baseline-5h

The launcher writes provenance metadata before invoking training. Use a unique,
descriptive experiment name because checkpoint and metric directories are keyed
by it.

Custom training
---------------

Run the training entry point directly when a named profile is not appropriate::

   python scripts/train.py --source kaggle --experiment-name my-run

The principal defaults and environment overrides live in ``scripts/config.py``.
Important controls include the data source, reward profile, seed, learning rate,
generation count, generation length, KL coefficient, wall-time limit, and
checkpoint cadence.

Monitoring and checkpoints
--------------------------

TensorBoard events are written beneath ``TENSORBOARD_DIR`` and metrics are also
sent to the configured W&B project. Checkpoints are stored beneath ``CKPT_DIR``;
Tunix places actor checkpoints under the experiment's ``actor`` directory.

To inspect local events::

   tensorboard --logdir /home/thomas/tensorboard/grpo --port 6006 --host 127.0.0.1

Forward port 6006 over SSH and open ``http://localhost:6006`` locally.

Resuming safely
---------------

Use the same experiment name and checkpoint location. To continue the same W&B
run, provide its ID consistently::

   WANDB_RUN_ID=<run-id> python scripts/train.py \
     --source kaggle \
     --experiment-name my-run \
     --wandb-run-id <run-id>

Confirm the resolved paths and run identity before resuming; mixing names can
associate checkpoints and telemetry from different configurations.
