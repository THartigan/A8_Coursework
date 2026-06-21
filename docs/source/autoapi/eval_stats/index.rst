eval_stats
==========

.. py:module:: eval_stats

.. autoapi-nested-parse::

   Statistical summaries for saved evaluation outcomes.



Attributes
----------

.. autoapisummary::

   eval_stats.METRIC_KEYS


Functions
---------

.. autoapisummary::

   eval_stats.percent
   eval_stats.summarize_per_question
   eval_stats.bootstrap_ci
   eval_stats.bootstrap_confidence_intervals


Module Contents
---------------

.. py:data:: METRIC_KEYS

.. py:function:: percent(count, total)

   Convert a count and total to a percentage.


.. py:function:: summarize_per_question(per_question)

   Aggregate correctness metrics from per-question evaluation records.


.. py:function:: bootstrap_ci(values, num_samples = 10000, confidence = 0.95, seed = 0)

   Estimate a percentile bootstrap confidence interval for binary outcomes.


.. py:function:: bootstrap_confidence_intervals(per_question, num_samples = 10000, confidence = 0.95, seed = 0)

   Compute bootstrap intervals for every reported evaluation metric.


