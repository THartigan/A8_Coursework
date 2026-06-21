plot_tensorboard_metrics
========================

.. py:module:: plot_tensorboard_metrics

.. autoapi-nested-parse::

   Plot evaluation metrics for every TensorBoard run by step and train time.



Attributes
----------

.. autoapisummary::

   plot_tensorboard_metrics.REPO_ROOT
   plot_tensorboard_metrics.PLOT_DEPS
   plot_tensorboard_metrics.EVAL_METRICS
   plot_tensorboard_metrics.TRAIN_METRICS
   plot_tensorboard_metrics.DISPLAY_NAMES
   plot_tensorboard_metrics.RUN_COLORS
   plot_tensorboard_metrics.FORMAT_REWARD_FULL_STEPS
   plot_tensorboard_metrics.FORMAT_REWARD_DECAY_STEPS
   plot_tensorboard_metrics.FORMAT_REWARD_FINAL_SCALE


Classes
-------

.. autoapisummary::

   plot_tensorboard_metrics.Metric


Functions
---------

.. autoapisummary::

   plot_tensorboard_metrics.parse_args
   plot_tensorboard_metrics.experiment_for_run
   plot_tensorboard_metrics.display_name
   plot_tensorboard_metrics.max_possible_reward
   plot_tensorboard_metrics.format_reward_scale
   plot_tensorboard_metrics.component_configuration
   plot_tensorboard_metrics.normalized_component_attainment
   plot_tensorboard_metrics.scalar_events
   plot_tensorboard_metrics.timing_context
   plot_tensorboard_metrics.active_hours
   plot_tensorboard_metrics.centered_step_average
   plot_tensorboard_metrics.plot_metric
   plot_tensorboard_metrics.plot_combined_reward_and_kl
   plot_tensorboard_metrics.plot_baseline_reward_and_kl
   plot_tensorboard_metrics.plot_kl_vs_accuracy_diagnostic
   plot_tensorboard_metrics.plot_publication_pair
   plot_tensorboard_metrics.main


Module Contents
---------------

.. py:data:: REPO_ROOT

.. py:data:: PLOT_DEPS

.. py:class:: Metric

   .. py:attribute:: filename
      :type:  str


   .. py:attribute:: title
      :type:  str


   .. py:attribute:: ylabel
      :type:  str


   .. py:attribute:: tags
      :type:  tuple[str, Ellipsis]


   .. py:attribute:: normalize_reward
      :type:  bool
      :value: False



.. py:data:: EVAL_METRICS

.. py:data:: TRAIN_METRICS

.. py:data:: DISPLAY_NAMES

.. py:data:: RUN_COLORS

.. py:data:: FORMAT_REWARD_FULL_STEPS
   :value: 1000


.. py:data:: FORMAT_REWARD_DECAY_STEPS
   :value: 500


.. py:data:: FORMAT_REWARD_FINAL_SCALE
   :value: 0.25


.. py:function:: parse_args()

   Parse command-line options for event input and figure output.


.. py:function:: experiment_for_run(run_name, experiments)

   Map a TensorBoard run name to its experiment configuration.


.. py:function:: display_name(run_name)

   Return a publication-friendly label for a run.


.. py:function:: max_possible_reward(profile, step)

   Return the maximum attainable reward at a given step.


.. py:function:: format_reward_scale(profile, step)

   Return the scheduled format-reward multiplier for a training step.


.. py:function:: component_configuration(profile)

   Return active reward components and bounds for an experiment.


.. py:function:: normalized_component_attainment(run)

   Range-normalise reward components and average their attainment.


.. py:function:: scalar_events(accumulator, tags)

   Load scalar events from a TensorBoard run directory.


.. py:function:: timing_context(accumulator)

   Derive wall-clock timing metadata for a TensorBoard run.


.. py:function:: active_hours(wall_time, start_time, pauses)

   Convert wall times into cumulative active training hours.


.. py:function:: centered_step_average(steps, values, window_steps)

   Average values within a centered window measured in GRPO steps.


.. py:function:: plot_metric(metric, axis, runs, output_dir, split, train_smoothing_window)

   Create and save the metric plot.


.. py:function:: plot_combined_reward_and_kl(runs, output_dir, axis, smoothing_window)

   Create and save the combined reward and kl plot.


.. py:function:: plot_baseline_reward_and_kl(runs, output_dir, smoothing_window)

   Create and save the baseline reward and kl plot.


.. py:function:: plot_kl_vs_accuracy_diagnostic(runs, output_dir, smoothing_window)

   Create and save the kl vs accuracy diagnostic plot.


.. py:function:: plot_publication_pair(runs, output_dir, smoothing_window)

   Create and save the publication pair plot.


.. py:function:: main()

   Run the command-line entry point.


