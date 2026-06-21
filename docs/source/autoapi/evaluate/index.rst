evaluate
========

.. py:module:: evaluate

.. autoapi-nested-parse::

   Standalone evaluation of a (LoRA) policy on the GSM8K test set.

   Reports three numbers:
     * accuracy           — exact numeric match
     * partial_accuracy   — answer within 10% of ground truth
     * format_accuracy    — fraction of completions whose template parses
     * bootstrap CIs      — uncertainty over evaluated questions

   Run as:
       python evaluate.py

   By default this restores the step configured by DEFAULT_EVAL_STEP in config.py.



Attributes
----------

.. autoapisummary::

   evaluate.DEFAULT_CKPT_ROOT
   evaluate.EVAL_RESULTS_DIR


Functions
---------

.. autoapisummary::

   evaluate.generate
   evaluate.evaluate
   evaluate.restore_lora
   evaluate.checkpoint_root
   evaluate.save_eval_result
   evaluate._metric_with_ci
   evaluate.main


Module Contents
---------------

.. py:data:: DEFAULT_CKPT_ROOT

.. py:data:: EVAL_RESULTS_DIR
   :value: '/home/thomas/eval_results'


.. py:function:: generate(question, sampler, eos_tokens, temperature=0.7, top_k=50, top_p=0.95, seed=None)

   Generate a model completion for a tokenized prompt.


.. py:function:: evaluate(dataset, sampler, eos_tokens, temperature=0.7, top_k=50, top_p=0.95, num_passes=1, seed = SEED)

   Evaluate the model over the selected test dataset.


.. py:function:: restore_lora(lora_model, ckpt_root, step)

   Restore LoRA parameters from a selected actor checkpoint.


.. py:function:: checkpoint_root(ckpt_dir, experiment_name)

   Resolve the actor checkpoint directory for an evaluation run.


.. py:function:: save_eval_result(args, ckpt_root, restored_step, result)

   Persist evaluation results and provenance as JSON.


.. py:function:: _metric_with_ci(result, metric)

   Format a metric estimate with its confidence interval.


.. py:function:: main()

   Run the command-line entry point.


