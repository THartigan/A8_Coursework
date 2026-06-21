run_all_experiments
===================

.. py:module:: run_all_experiments

.. autoapi-nested-parse::

   Run all reproducible 5-hour experiment profiles and evaluate them.

   Run this inside tmux. The full default suite is five 5-hour training jobs plus
   one full evaluation per job.



Attributes
----------

.. autoapisummary::

   run_all_experiments.DEFAULT_SUITE_ROOT
   run_all_experiments.DEFAULT_CKPT_ROOT
   run_all_experiments.DEFAULT_PROFILES


Functions
---------

.. autoapisummary::

   run_all_experiments.utc_timestamp
   run_all_experiments.write_json
   run_all_experiments.run_and_log
   run_all_experiments.experiment_name
   run_all_experiments.build_train_command
   run_all_experiments.build_eval_command
   run_all_experiments.build_parser
   run_all_experiments.main


Module Contents
---------------

.. py:data:: DEFAULT_SUITE_ROOT

.. py:data:: DEFAULT_CKPT_ROOT

.. py:data:: DEFAULT_PROFILES
   :value: ['baseline', 'improvement-1', 'improvement-2', 'metamath-gsm8k-level', 'metamath-gsm8k-math-level']


.. py:function:: utc_timestamp()

   Return the current UTC time as a filesystem-safe timestamp.


.. py:function:: write_json(path, payload)

   Write a JSON payload, creating its parent directory as needed.


.. py:function:: run_and_log(command, log_path, dry_run = False)

   Run a command while streaming and recording its combined output.


.. py:function:: experiment_name(profile, suffix)

   Combine a profile name and suite suffix into an experiment name.


.. py:function:: build_train_command(args, profile, name)

   Construct and return the train command.


.. py:function:: build_eval_command(args, name, target, seed)

   Construct and return the eval command.


.. py:function:: build_parser()

   Construct and return the parser.


.. py:function:: main()

   Run the command-line entry point.


