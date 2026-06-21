rewards
=======

.. py:module:: rewards

.. autoapi-nested-parse::

   Reward functions for GRPO on GSM8K.

   Reward shaping rationale
   ------------------------
   Pure correctness reward is very sparse: the model must produce a parseable
   number AND get it right. Early in training it does neither, so the gradient
   signal is near-zero. We add cheap shaping rewards that are non-zero almost
   immediately:

     1. match_format_exactly        — full template match  (large, sparse)
     2. match_format_approximately  — count of expected tags (dense, easy)
     3. check_answer                — exact / close / wrong numeric match
     4. check_numbers               — fallback that just extracts a number
     5. discourage_short_outputs    — small guardrail against degenerate collapse
     6. discourage_long_outputs     — small guardrail against runaway completions

   The total per-rollout reward is the sum across all six. GRPO then normalises
   this within the group of G rollouts to compute the advantage. This is the
   "group-relative" part of GRPO: no value network is learned; advantages come
   from comparing siblings drawn from the same prompt.



Attributes
----------

.. autoapisummary::

   rewards.FORMAT_REWARD_FULL_STEPS
   rewards.FORMAT_REWARD_DECAY_STEPS
   rewards.FORMAT_REWARD_FINAL_SCALE
   rewards.ANSWER_EXACT_REWARD
   rewards.ANSWER_STRIPPED_REWARD
   rewards.ANSWER_WITHIN_10_PERCENT_REWARD
   rewards.ANSWER_WITHIN_20_PERCENT_REWARD
   rewards.ANSWER_WRONG_NUMERIC_PENALTY
   rewards.ANSWER_UNPARSEABLE_PENALTY
   rewards.NUMBER_EXACT_REWARD
   rewards.LONG_OUTPUT_START_TOKENS
   rewards.LONG_OUTPUT_STRONG_TOKENS
   rewards.LONG_OUTPUT_PENALTY
   rewards.LONG_OUTPUT_STRONG_PENALTY
   rewards.SHORT_OUTPUT_IMPROVEMENT_2_STRONG_TOKENS
   rewards.SHORT_OUTPUT_IMPROVEMENT_2_MILD_TOKENS
   rewards.SHORT_OUTPUT_IMPROVEMENT_2_STRONG_PENALTY
   rewards.SHORT_OUTPUT_IMPROVEMENT_2_MILD_PENALTY
   rewards._LATEST_TRAIN_STEP
   rewards._LATEST_EVAL_CHECK_ANSWER_VALUES
   rewards.match_format
   rewards.match_numbers
   rewards.legacy_match_numbers
   rewards.REWARD_PROFILES
   rewards.REWARD_FNS


Functions
---------

.. autoapisummary::

   rewards._reward_step
   rewards._format_reward_scale
   rewards.format_reward_scale_at_step
   rewards._estimated_tokens
   rewards._record_eval_check_answer
   rewards.match_format_exactly
   rewards.match_format_approximately
   rewards.match_format_exactly_unscaled
   rewards.match_format_approximately_baseline
   rewards.match_format_approximately_nonnegative
   rewards.discourage_short_outputs
   rewards.discourage_short_outputs_improvement_2
   rewards.discourage_long_outputs
   rewards.check_answer
   rewards.check_answer_legacy
   rewards.latest_eval_check_answer
   rewards.max_possible_reward
   rewards.check_numbers
   rewards.check_numbers_legacy
   rewards.reward_fns_for_profile


Module Contents
---------------

.. py:data:: FORMAT_REWARD_FULL_STEPS
   :value: 1000


.. py:data:: FORMAT_REWARD_DECAY_STEPS
   :value: 500


.. py:data:: FORMAT_REWARD_FINAL_SCALE
   :value: 0.25


.. py:data:: ANSWER_EXACT_REWARD
   :value: 5.0


.. py:data:: ANSWER_STRIPPED_REWARD
   :value: 2.5


.. py:data:: ANSWER_WITHIN_10_PERCENT_REWARD
   :value: 0.5


.. py:data:: ANSWER_WITHIN_20_PERCENT_REWARD
   :value: 0.25


.. py:data:: ANSWER_WRONG_NUMERIC_PENALTY
   :value: -1.0


.. py:data:: ANSWER_UNPARSEABLE_PENALTY
   :value: -0.5


.. py:data:: NUMBER_EXACT_REWARD
   :value: 2.0


.. py:data:: LONG_OUTPUT_START_TOKENS

.. py:data:: LONG_OUTPUT_STRONG_TOKENS

.. py:data:: LONG_OUTPUT_PENALTY
   :value: -0.25


.. py:data:: LONG_OUTPUT_STRONG_PENALTY
   :value: -0.5


.. py:data:: SHORT_OUTPUT_IMPROVEMENT_2_STRONG_TOKENS
   :value: 100


.. py:data:: SHORT_OUTPUT_IMPROVEMENT_2_MILD_TOKENS
   :value: 150


.. py:data:: SHORT_OUTPUT_IMPROVEMENT_2_STRONG_PENALTY
   :value: -1.0


.. py:data:: SHORT_OUTPUT_IMPROVEMENT_2_MILD_PENALTY
   :value: -0.25


.. py:data:: _LATEST_TRAIN_STEP
   :value: 0


.. py:data:: _LATEST_EVAL_CHECK_ANSWER_VALUES
   :value: []


.. py:data:: match_format

.. py:data:: match_numbers

.. py:data:: legacy_match_numbers

.. py:function:: _reward_step(kwargs)

   Infer the current train step from GRPO trajectory ids.


.. py:function:: _format_reward_scale(kwargs)

   Return the current format-reward multiplier.


.. py:function:: format_reward_scale_at_step(step)

   Return the scheduled format-reward multiplier at a training step.


.. py:function:: _estimated_tokens(text)

   Estimate token count from words and characters.


.. py:function:: _record_eval_check_answer(scores, kwargs)

   Accumulate answer scores produced during evaluation.


.. py:function:: match_format_exactly(prompts, completions, **kwargs)

   +3 if the whole template parses, 0 otherwise.


.. py:function:: match_format_approximately(prompts, completions, **kwargs)

   Up to +2.5 for having each of the five expected tags exactly once.


.. py:function:: match_format_exactly_unscaled(prompts, completions, **kwargs)

   Historical +3 exact-format reward with no decay.


.. py:function:: match_format_approximately_baseline(prompts, completions, **kwargs)

   Original baseline format shaping, including negative tag penalties.


.. py:function:: match_format_approximately_nonnegative(prompts, completions, **kwargs)

   Improvement-1 format shaping: reward valid tags without penalties.


.. py:function:: discourage_short_outputs(prompts, completions, **kwargs)

   Small penalty for empty or collapsed completions.


.. py:function:: discourage_short_outputs_improvement_2(prompts, completions, **kwargs)

   Improvement-2 token-length penalty for under-developed completions.


.. py:function:: discourage_long_outputs(prompts, completions, **kwargs)

   Small penalty for completions that run close to the token cap.


.. py:function:: check_answer(prompts, completions, answer, **kwargs)

   Reward correctness of the bracketed answer with partial credit.


.. py:function:: check_answer_legacy(prompts, completions, answer, **kwargs)

   Historical answer reward used by the baseline reward profile.


.. py:function:: latest_eval_check_answer()

   Return the most recent eval check_answer mean seen by the reward fn.


.. py:function:: max_possible_reward(profile = None, step = None)

   Return the maximum per-completion reward for the selected reward profile.


.. py:function:: check_numbers(prompts, completions, answer, **kwargs)

   Fallback: extract any number after <answer> and compare numerically.


.. py:function:: check_numbers_legacy(prompts, completions, answer, **kwargs)

   Historical numeric fallback used by the baseline reward profile.


.. py:data:: REWARD_PROFILES

.. py:function:: reward_fns_for_profile(profile)

   Return the ordered reward functions for a named profile.


.. py:data:: REWARD_FNS

