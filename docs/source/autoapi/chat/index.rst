chat
====

.. py:module:: chat

.. autoapi-nested-parse::

   Interactive chat REPL for the GRPO LoRA-tuned Gemma3 model.

   Loads the base model + LoRA adapter weights from an Orbax checkpoint, then
   generates one completion per prompt.

   Usage:
       python chat.py                               # latest preset, step 3364, GSM8K template on
       python chat.py --step 3000                   # roll back one checkpoint
       python chat.py --preset greedy
       python chat.py --no-template                 # plain prompting, skip GSM8K wrapping
       python chat.py --no-restore                  # base model only, no LoRA adapter

   Interactive commands inside the REPL:
       /preset greedy|standard|liberal     switch sampling preset
       /temp 0.5                           override temperature
       /raw                                toggle GSM8K template wrapping
       /step 3000                          hot-swap to a different checkpoint
       /quit  (or empty line, Ctrl-D)      exit



Attributes
----------

.. autoapisummary::

   chat.DEFAULT_CKPT_ROOT
   chat.DEFAULT_STEP


Functions
---------

.. autoapisummary::

   chat.restore_lora
   chat.make_sampler
   chat.generate
   chat.main


Module Contents
---------------

.. py:data:: DEFAULT_CKPT_ROOT

.. py:data:: DEFAULT_STEP
   :value: 3364


.. py:function:: restore_lora(lora_model, ckpt_root, step)

   Restore LoRA parameters from a selected actor checkpoint.


.. py:function:: make_sampler(lora, tokenizer, cfg, max_tokens)

   Construct a sampler for the requested decoding preset.


.. py:function:: generate(sampler, eos_tokens, prompt, sampling, max_tokens)

   Generate a model completion for a tokenized prompt.


.. py:function:: main()

   Run the command-line entry point.


