run_experiment
==============

.. py:module:: run_experiment

.. autoapi-nested-parse::

   Launch reproducible training profiles and log how they were started.



Attributes
----------

.. autoapisummary::

   run_experiment.REPO_ROOT
   run_experiment.MANIFEST_PATH
   run_experiment.DEFAULT_LOG_DIR


Functions
---------

.. autoapisummary::

   run_experiment._run_git
   run_experiment.load_manifest
   run_experiment.profile_env
   run_experiment.build_command
   run_experiment.shell_preview
   run_experiment.default_experiment_name
   run_experiment.write_launch_log
   run_experiment.cmd_list
   run_experiment.cmd_show
   run_experiment.cmd_run
   run_experiment.build_parser
   run_experiment.main


Module Contents
---------------

.. py:data:: REPO_ROOT

.. py:data:: MANIFEST_PATH

.. py:data:: DEFAULT_LOG_DIR

.. py:function:: _run_git(args)

   Run a read-only Git query and return its stripped output.


.. py:function:: load_manifest(path = MANIFEST_PATH)

   Load experiment profiles from the JSON manifest.


.. py:function:: profile_env(profile, experiment_name)

   Resolve environment variables for an experiment profile.


.. py:function:: build_command(profile, experiment_name, python)

   Construct the training command for an experiment profile.


.. py:function:: shell_preview(env, command)

   Render a command and environment as shell-safe text.


.. py:function:: default_experiment_name(profile_name)

   Create a timestamped default experiment name.


.. py:function:: write_launch_log(log_dir, profile_name, experiment_name, profile, env, command)

   Write reproducibility metadata for an experiment launch.


.. py:function:: cmd_list(args)

   Print the experiment profiles available in the selected manifest.


.. py:function:: cmd_show(args)

   Print the resolved configuration for one experiment profile.


.. py:function:: cmd_run(args)

   Record launch provenance and run one experiment profile.


.. py:function:: build_parser()

   Construct and return the parser.


.. py:function:: main()

   Run the command-line entry point.


