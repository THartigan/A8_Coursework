answer_parsing
==============

.. py:module:: answer_parsing

.. autoapi-nested-parse::

   Shared answer parsing helpers for rewards, datasets, and evaluation.



Attributes
----------

.. autoapisummary::

   answer_parsing.NUMBER_PATTERN


Functions
---------

.. autoapisummary::

   answer_parsing.extract_number
   answer_parsing._normalise_latex_fraction
   answer_parsing.normalise_number
   answer_parsing.numeric_ratio
   answer_parsing.extract_dataset_answer


Module Contents
---------------

.. py:data:: NUMBER_PATTERN

.. py:function:: extract_number(text)

   Return the first supported numeric expression found in text.


.. py:function:: _normalise_latex_fraction(text)

   Convert a simple LaTeX fraction to a decimal value.


.. py:function:: normalise_number(text)

   Parse the first supported number into a canonical decimal value.


.. py:function:: numeric_ratio(guess, true)

   Return the absolute ratio between two parseable numeric values.


.. py:function:: extract_dataset_answer(text, legacy_gsm8k = False)

   Extract a dataset target answer from GSM8K or MetaMath-style solutions.


