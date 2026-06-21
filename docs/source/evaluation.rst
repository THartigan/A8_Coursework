Evaluation
==========

Checkpoint evaluation
---------------------

Activate ``~/venvs/tunix`` because evaluation loads the Gemma and Tunix stack::

   source ~/venvs/tunix/bin/activate

Evaluate a named adapter checkpoint with deterministic greedy decoding::

   python scripts/evaluate.py \
     --experiment-name my-run \
     --step 3364 \
     --preset greedy \
     --source kaggle

Pass ``--step 0`` to select the latest checkpoint. For rigorous comparisons,
prefer an explicit step and keep the dataset source, decoding preset, and seed
fixed across models.

Base-model baseline
-------------------

Evaluate the original model without restoring LoRA parameters::

   python scripts/evaluate.py --baseline --preset greedy --source kaggle

Metrics
-------

``accuracy``
   Exact equality after shared numeric normalisation.

``partial_accuracy``
   A prediction within ten percent of the reference value.

``format_accuracy``
   A completion matching the required reasoning and answer tags.

Evaluation JSON includes aggregate counts, per-question outcomes, generation
settings, and bootstrap confidence intervals. The shared parser supports
commas, decimals, fractions, percentages, currency notation, and simple LaTeX
fractions.

Interactive inspection
----------------------

Use the chat entry point for qualitative diagnosis, not headline metrics::

   python scripts/chat.py \
     --ckpt-dir /home/thomas/ckpts/my-run/actor \
     --step 3364 \
     --preset greedy

``--no-template`` removes the GSM8K wrapper and ``--no-restore`` skips adapter
restoration.
