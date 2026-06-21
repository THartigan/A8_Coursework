Workflow and Architecture
=========================

Repository organisation
-----------------------

``scripts/``
   Executable training, evaluation, interactive inference, shared model/data
   code, reward functions, and experiment orchestration.

``configs/``
   Named experiment profiles and their environment overrides.

``tools/``
   Offline TensorBoard analysis and publication-figure generation.

``tests/``
   Fast parsing/statistics tests and dataset integration tests.

``results/``
   Final JSON evaluations, TensorBoard event files, and publication plots.

``report/``
   The submitted project report.

System flow
-----------

Training begins by selecting a profile from ``configs/experiments.json`` or by
passing explicit options to ``scripts/train.py``. Dataset examples are converted
to the common prompt template, the Gemma policy produces a group of candidate
completions, and the reward functions score formatting, numeric correctness,
and undesirable lengths. Tunix uses group-relative advantages to update only
the LoRA parameters. Checkpoints, TensorBoard scalars, and W&B metrics are
written throughout the run.

Evaluation restores a chosen adapter checkpoint, applies a named decoding
preset, records outcomes per question, and reports exact, partial, and format
accuracy with bootstrap confidence intervals.

Reproducibility controls
------------------------

- the default random seed is ``33``;
- experiment settings are recorded as named JSON profiles;
- launch metadata records the command, environment, Git state, host, and time;
- checkpoint and evaluation targets are explicit;
- final JSON and TensorBoard artifacts are committed;
- figure generation consumes those committed artifacts offline.
