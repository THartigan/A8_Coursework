model
=====

.. py:module:: model

.. autoapi-nested-parse::

   Load Gemma-3 base model + LoRA adapter + tokenizer.

   Two models are involved in GRPO:

     * reference  — the frozen base model. Used to compute KL(policy || reference)
                    so the policy doesn't drift away from sensible language.
     * actor      — the same base model wrapped with LoRA adapters. Only the
                    adapter weights are trainable. Smaller, cheaper, and keeps
                    KL naturally bounded.



Functions
---------

.. autoapisummary::

   model.download_weights
   model.model_config_for
   model.build_mesh
   model.load_base_model
   model.get_lora_model
   model.load_tokenizer


Module Contents
---------------

.. py:function:: download_weights()

   Snapshot the HF repo locally and read the EOS token IDs.


.. py:function:: model_config_for(model_id)

   Return the Gemma configuration matching a model variant.


.. py:function:: build_mesh()

   Construct the JAX device mesh used for model sharding.


.. py:function:: load_base_model(local_path, mesh)

   Load the frozen base model (this is also the GRPO reference model).


.. py:function:: get_lora_model(base_model, mesh)

   Wrap the base model with LoRA adapters on attention + MLP projections.


.. py:function:: load_tokenizer(eos_tokens)

   Load the Gemma tokenizer and its end-of-sequence tokens.


