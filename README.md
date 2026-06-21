# GRPO Fine-Tuning Gemma 3 on GSM8K

Code and experiment artifacts for fine-tuning `google/gemma-3-1b-it` on
GSM8K with Tunix GRPO and LoRA adapters. The policy is rewarded for numeric
correctness and for producing
`<reasoning>...</reasoning><answer>...</answer>` responses.

All reported training runs used one Google Cloud V6e-1 TPU-enabled VM from the
CT6E machine series.

The accompanying report is available at [report/report.pdf](report/report.pdf).
Full project documentation is built from [docs/source](docs/source).

## Repository structure

| Path | Contents |
| --- | --- |
| `scripts/` | Training, evaluation, chat, and experiment entry points |
| `configs/experiments.json` | Reproducible experiment profiles |
| `tests/` | Unit and dataset-integration tests |
| `tools/` | Offline TensorBoard analysis and publication-figure generation |
| `docs/` | Sphinx documentation source and build tooling |
| `results/eval_results_final/` | Final per-run evaluation outputs |
| `results/plots/tensorboard_final/` | Publication figures and plotting output |
| `results/tensorboard_final/` | TensorBoard event data used for analysis |
| `report/report.pdf` | Project report |

Runtime defaults are defined in `scripts/config.py`, including checkpoint and
TensorBoard locations, data sources, generation presets, and reward settings.

## Environments

Training uses a TPU-specific Python virtual environment; documentation and
figure generation use a separate Conda environment. This keeps Sphinx and
offline plotting tools out of the validated TPU/JAX stack.

On the TPU VM, run the bootstrap script. It creates ``~/venvs/tunix``, installs
the pinned requirements and upstream JAX/Tunix stack, and registers a Jupyter
kernel:

```bash
./bootstrap.sh
source ~/venvs/tunix/bin/activate
```

Create the documentation and figure environment on any supported machine:

```bash
conda env create -f environment-docs.yml
conda activate tpu-docs
```

The training virtual environment is not expected to install on a normal
workstation. Keep documentation and committed-figure reproduction in
``tpu-docs``.

Set credentials through environment variables or a local `.env` file:

```text
WANDB_API_KEY=...
HF_TOKEN=...
KAGGLE_USERNAME=...
KAGGLE_KEY=...
```

Verify the accelerator before starting a run:

```bash
python -c "import jax; print(jax.default_backend(), jax.devices())"
```

## Reproducing experiments

List the recorded profiles:

```bash
python scripts/run_experiment.py list
```

Preview or launch one profile:

```bash
python scripts/run_experiment.py show baseline --experiment-name baseline-5h
python scripts/run_experiment.py run baseline --experiment-name baseline-5h
```

Direct training remains available for custom runs:

```bash
python scripts/train.py --source kaggle --experiment-name my-run
```

Named runs write checkpoints below the configured checkpoint root and
TensorBoard events below the configured TensorBoard root. Use `tmux` for runs
that must survive an SSH disconnect; `scripts/run_tmux.sh` provides the existing
launcher.

## Evaluation

Evaluate a trained adapter:

```bash
python scripts/evaluate.py \
  --experiment-name my-run \
  --step 3364 \
  --preset greedy \
  --source kaggle
```

Evaluate the unmodified base model:

```bash
python scripts/evaluate.py --baseline --preset greedy --source kaggle
```

Passing `--step 0` selects the latest checkpoint. Evaluation reports exact
numeric accuracy, accuracy within 10%, and response-format accuracy.

## Interactive use

```bash
python scripts/chat.py \
  --ckpt-dir /home/shared/ckpts/my-run/actor \
  --step 3364 \
  --preset greedy
```

Use `--no-template` to omit the GSM8K prompt wrapper or `--no-restore` to use
the base model without restoring an adapter.

## Tests

```bash
source ~/venvs/tunix/bin/activate
python -m pytest -q
```

The MetaMath integration test requires the dependencies in `requirements.txt`
and network/dataset access. The remaining unit tests run without TPU hardware.

## Results and figures

The committed result files are immutable submission artifacts. To regenerate
the figures from the committed TensorBoard events:

```bash
conda activate tpu-docs
python tools/plot_tensorboard_metrics.py
```

## Documentation

The Sphinx site uses the same Furo-based presentation as the accompanying
coursework projects and includes setup, architecture, training, evaluation,
results, testing, and API reference pages.

```bash
conda activate tpu-docs
make -C docs html
```

Open `docs/_build/html/index.html`. To validate external links as well:

```bash
make -C docs linkcheck
```

Generated checkpoints, local W&B state, credentials, datasets, and logs are
excluded through `.gitignore`.

## LLM Usage Declaration

GPT 5.5 Codex was used iteratively in a prompt-check-improve manner to improve plot aesthetics, generate docs, write tests, re-format docstrings, and re-structure the respository.
