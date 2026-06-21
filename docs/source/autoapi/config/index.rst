config
======

.. py:module:: config

.. autoapi-nested-parse::

   Single source of truth for hyperparameters and paths.

   Everything in this file is a knob you might tune. Other scripts import from here
   so a change in one place propagates everywhere.



Attributes
----------

.. autoapisummary::

   config.MODEL_ID
   config.GEMMA_TOKENIZER_PATH
   config.TRAIN_DATA_DIR
   config.TEST_DATA_DIR
   config.TRAIN_FRACTION
   config.SEED
   config.DATA_SOURCE
   config.EVAL_DATA_SOURCE
   config.REWARD_PROFILE
   config.CURRICULUM_STRATEGY
   config.SHUFFLE_TRAIN_DATA
   config.RANK
   config.ALPHA
   config.NUM_TPUS
   config.MESH_COUNTS
   config.MESH
   config.MAX_PROMPT_LENGTH
   config.TOTAL_GENERATION_STEPS
   config.ROLLOUT_KV_CACHE_SIZE
   config.TEMPERATURE
   config.TOP_P
   config.TOP_K
   config.NUM_GENERATIONS
   config.NUM_ITERATIONS
   config.BETA
   config.EPSILON
   config.TRAIN_MICRO_BATCH_SIZE
   config.NUM_BATCHES
   config.NUM_EVAL_BATCHES
   config.EVAL_EVERY_N_STEPS
   config.NUM_EPOCHS
   config.REPEAT_TRAIN_DATA
   config.FULL_EPOCH_STEPS
   config.TRAINING_STEP_CAP
   config.LR_SCHEDULE_STEPS
   config.MAX_WALL_TIME_HOURS
   config.B1
   config.B2
   config.LEARNING_RATE
   config.WEIGHT_DECAY
   config.WARMUP_STEPS
   config.MAX_GRAD_NORM
   config.INTERMEDIATE_CKPT_DIR
   config.CKPT_DIR
   config.TENSORBOARD_DIR
   config.SAVE_INTERVAL_STEPS
   config.MAX_TO_KEEP
   config.EXPERIMENT_NAME
   config.DEFAULT_EVAL_STEP
   config.GENERATION_CONFIGS
   config.WANDB_PROJECT
   config.WANDB_ENTITY
   config.WANDB_RUN_ID


Functions
---------

.. autoapisummary::

   config._env_bool
   config._env_int_or_none
   config._env_float_or_none


Module Contents
---------------

.. py:function:: _env_bool(name, default)

   Read the configured bool environment value.


.. py:function:: _env_int_or_none(name, default)

   Read the configured int or none environment value.


.. py:function:: _env_float_or_none(name, default)

   Read the configured float or none environment value.


.. py:data:: MODEL_ID
   :value: 'google/gemma-3-1b-it'


.. py:data:: GEMMA_TOKENIZER_PATH
   :value: 'gs://gemma-data/tokenizers/tokenizer_gemma3.model'


.. py:data:: TRAIN_DATA_DIR
   :value: './data/train'


.. py:data:: TEST_DATA_DIR
   :value: './data/test'


.. py:data:: TRAIN_FRACTION
   :value: 0.9


.. py:data:: SEED

.. py:data:: DATA_SOURCE

.. py:data:: EVAL_DATA_SOURCE

.. py:data:: REWARD_PROFILE

.. py:data:: CURRICULUM_STRATEGY

.. py:data:: SHUFFLE_TRAIN_DATA
   :value: True


.. py:data:: RANK
   :value: 64


.. py:data:: ALPHA
   :value: 64.0


.. py:data:: NUM_TPUS

.. py:data:: MESH_COUNTS
   :value: (1, 4)


.. py:data:: MESH

.. py:data:: MAX_PROMPT_LENGTH

.. py:data:: TOTAL_GENERATION_STEPS

.. py:data:: ROLLOUT_KV_CACHE_SIZE
   :value: None


.. py:data:: TEMPERATURE

.. py:data:: TOP_P

.. py:data:: TOP_K

.. py:data:: NUM_GENERATIONS

.. py:data:: NUM_ITERATIONS

.. py:data:: BETA

.. py:data:: EPSILON

.. py:data:: TRAIN_MICRO_BATCH_SIZE

.. py:data:: NUM_BATCHES
   :value: None


.. py:data:: NUM_EVAL_BATCHES
   :value: 50


.. py:data:: EVAL_EVERY_N_STEPS

.. py:data:: NUM_EPOCHS

.. py:data:: REPEAT_TRAIN_DATA
   :value: False


.. py:data:: FULL_EPOCH_STEPS
   :value: None


.. py:data:: TRAINING_STEP_CAP

.. py:data:: LR_SCHEDULE_STEPS

.. py:data:: MAX_WALL_TIME_HOURS

.. py:data:: B1

.. py:data:: B2

.. py:data:: LEARNING_RATE

.. py:data:: WEIGHT_DECAY

.. py:data:: WARMUP_STEPS
   :value: 0


.. py:data:: MAX_GRAD_NORM
   :value: 0.1


.. py:data:: INTERMEDIATE_CKPT_DIR
   :value: '/home/thomas/intermediate_ckpt/'


.. py:data:: CKPT_DIR
   :value: '/home/thomas/ckpts/'


.. py:data:: TENSORBOARD_DIR
   :value: '/home/thomas/tensorboard/grpo'


.. py:data:: SAVE_INTERVAL_STEPS

.. py:data:: MAX_TO_KEEP

.. py:data:: EXPERIMENT_NAME

.. py:data:: DEFAULT_EVAL_STEP

.. py:data:: GENERATION_CONFIGS

.. py:data:: WANDB_PROJECT

.. py:data:: WANDB_ENTITY

.. py:data:: WANDB_RUN_ID

