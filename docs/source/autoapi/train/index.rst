train
=====

.. py:module:: train

.. autoapi-nested-parse::

   GRPO training entry point.

   Run under tmux:
       tmux new -s tunix
       source ~/venvs/tunix/bin/activate
       cd ~/tpu-2026/scripts
       python train.py
       # detach: Ctrl-b d   # reattach: tmux attach -t tunix

   Resuming a wandb run: set WANDB_RUN_ID in env (or pass --wandb-run-id).
   Resuming from checkpoint: just point CKPT_DIR at the existing directory.
   Tunix's RLCluster uses Orbax and will pick up the latest step in CKPT_DIR.



Classes
-------

.. autoapisummary::

   train.WallTimeLimitedIterable
   train.EvalMetricsCheckpointHook


Functions
---------

.. autoapisummary::

   train.experiment_path
   train.login_services
   train.set_global_seed
   train.maybe_init_wandb
   train.build_optimizer
   train.build_cluster_config
   train.main


Module Contents
---------------

.. py:class:: WallTimeLimitedIterable(dataset, max_hours)

   Stop yielding training batches once the wall-time budget is exhausted.


   .. py:attribute:: dataset


   .. py:attribute:: max_hours


   .. py:attribute:: deadline
      :value: None



   .. py:attribute:: _reported
      :value: False



   .. py:method:: __len__()

      Return the number of items exposed by the iterable.



   .. py:method:: __iter__()

      Yield items according to the iterable policy.



.. py:class:: EvalMetricsCheckpointHook(save_best = True)

   Log eval-only metrics and optionally save the best check_answer checkpoint.


   .. py:attribute:: save_best
      :value: True



   .. py:attribute:: best
      :value: None



   .. py:attribute:: best_step
      :value: None



   .. py:attribute:: _loaded_existing_best
      :value: False



   .. py:method:: on_train_start(train_ctx)

      Load existing best-checkpoint state when training starts.



   .. py:method:: on_train_end(train_ctx)

      Complete the hook interface without end-of-training work.



   .. py:method:: on_train_step_start(train_ctx)

      Complete the hook interface without train-step setup work.



   .. py:method:: on_train_step_end(train_ctx, train_step, train_loss)

      Complete the hook interface without train-step teardown work.



   .. py:method:: on_eval_step_start(train_ctx)

      Complete the hook interface without evaluation setup work.



   .. py:method:: _replace_dir(tmp_dir, dst_dir)

      Atomically replace a destination with a prepared directory.



   .. py:method:: _best_metadata_path(best_dir)

      Return the metadata path for a best checkpoint.



   .. py:method:: _load_existing_best(best_dir)

      Restore the best evaluation score from metadata or logs.



   .. py:method:: _recover_existing_best_from_logs(best_dir)

      Recover best-checkpoint state from prior suite logs.



   .. py:method:: _write_best_metadata(best_dir, score, step, saved)

      Persist metadata for the best evaluation checkpoint.



   .. py:method:: _save_best_checkpoint(train_ctx, best_dir, step)

      Save and atomically publish a best-evaluation checkpoint.



   .. py:method:: on_eval_step_end(train_ctx, eval_loss)

      Log evaluation metrics and save a newly best checkpoint.



.. py:function:: experiment_path(root, experiment_name)

   Resolve and validate an experiment-specific artifact path.


.. py:function:: login_services()

   Load credentials and authenticate optional external services.


.. py:function:: set_global_seed(seed)

   Seed Python and NumPy for reproducible training.


.. py:function:: maybe_init_wandb(run_id, experiment_name)

   Init wandb. If run_id is given we resume; otherwise a fresh run is created.


.. py:function:: build_optimizer()

   Construct the scheduled AdamW optimizer and gradient clipping.


.. py:function:: build_cluster_config(mesh, optimizer, eos_tokens, ckpt_dir, tensorboard_dir)

   Construct Tunix rollout, training, logging, and checkpoint settings.


.. py:function:: main()

   Run the command-line entry point.


