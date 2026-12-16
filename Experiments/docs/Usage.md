# Experiment matrix

Use `python -m Experiments.run` from the project root. The older `Real_data`,
`Synthetic_data_*` modules remain available for reproducing earlier CLINC150 runs.
For development pilots, see [Pilot.md](Pilot.md). For protocol freezing, reliable
batch recovery, aggregation, validation-only selection, and held-out evaluation,
see [Final_experiment.md](Final_experiment.md). No more pilots are required to
exercise that workflow; its tests use tiny fixtures.

## File layout

```text
Experiments/
  run.py, common.py       # Matrix runner and shared dataset utilities
  preflight.py            # Read-only data/config/tokenizer audits
  pilot.py                # Read-only vocabulary/convergence summaries
  batch.py, provenance.py # Persistent work graph, hashes, source/environment archives
  protocol.py             # Explicit final-protocol approval and freezing
  results.py, evaluate.py # Aggregation, validation selection, held-out evaluation
  Real_data.py, Synthetic_data_*.py  # Earlier experiment entry points
  audit_data.py           # Dataset auditing
  configs/                # Matrices and draft final protocol
  docs/                   # Usage guide and experiment report
  finetuning/
    specs/                # Current generation spec and versioned snapshots
    docs/                 # Pilot, acceptance criteria, review notes
    results/              # Machine-readable trial summaries
```

Python module entry points are unchanged. Generation scripts resolve their
fine-tuning inputs from these folders relative to the project root.

## CUDA requirement

Training, continuation, validation, and saved-model inference require a
CUDA-capable GPU and CUDA-enabled PyTorch. There is no CPU fallback. Requesting
a CPU device raises an error, and unavailable CUDA fails before experiment data
loading. Omit `device` to use the current CUDA device or set it to `cuda:0`, etc.

Tokenization, pandas, and file I/O still execute on the CPU. Encoded training and
validation tensors and model computation use CUDA; reported inference scores
are copied back to CPU for consumption. `--dry-run` remains usable without CUDA.

Run all tests with `python -m unittest discover -s Tests`. Training/inference
tests use CUDA and are skipped if it is unavailable; pure utility tests and
CUDA-policy error checks still run. No full datasets are trained by the tests.

## Preview and run

```bash
# Preview the default matrix without loading data or training.
python -m Experiments.run --dry-run

# Audit selected available inputs and tokenizers, without model training.
python -m Experiments.run --preflight-only --datasets AG-News SST-2 --versions real fake

# Run one condition (automatically audits the entire selected matrix first).
python -m Experiments.run --datasets SST-2 --versions real --tokenizers word --classifiers mean-pooling

# Run both tokenizers and classifiers on the real datasets (12 conditions per seed).
python -m Experiments.run --versions real

# Use your own matrix.
python -m Experiments.run --config Experiments/configs/my_matrix.json
```

`Experiments/configs/matrix.json` defines the Cartesian product:

- datasets: `CLINC150`, `AG-News`, `SST-2`
- versions: `real`, `fake`, `fake-replay-control`, `fake-finetuned`
- tokenizers: `word`, `subword-bpe`
- classifiers: `mean-pooling`, `transformer-encoder`
- hyperparameters: each key contains a list of values to cross

For example, `"seed": [42, 43]` and `"learning_rate": [0.01, 0.001]`
yield four hyperparameter combinations and **192 conditions**. Put fixed training
settings in `defaults`. Nested dictionaries, such as `tokenizer_params` or
`architecture_params`, can be grid values too; each dictionary is one complete
setting, not a recursively expanded grid. Use `classifier_params` for settings
that should apply only to a particular classifier.

For fixed tokenizer-specific settings, use tokenizer names in
`defaults.tokenizer_params`:

```json
{
  "defaults": {
    "tokenizer_params": [
      {"subword-bpe": {"vocabulary_limit": 2000}},
      {"word": {"vocabulary_limit": 500}}
    ]
  }
}
```

A single object keyed by tokenizer name works too. Each condition gets only its
selected tokenizer's settings, so this does not add conditions. Omitted
tokenizers use the built-in matrix defaults. A flat object still sets shared
settings, and `hyperparameters.tokenizer_params` still sweeps complete parameter
objects that replace the defaults.

Use `defaults.classifier_params` for fixed classifier-specific values and
`hyperparameters.classifier_params` for classifier-specific sweeps. Both accept
an object keyed by classifier or an array of such objects:

```json
{
  "defaults": {
    "classifier_params": {
      "mean-pooling": {"embedding_dim": 64, "sequence_length": 320},
      "transformer-encoder": {"embedding_dim": 128, "sequence_length": 512, "number_of_heads": 4}
    }
  },
  "hyperparameters": {
    "classifier_params": {
      "transformer-encoder": {"number_of_heads": [4, 8]}
    }
  }
}
```

Only transformer conditions sweep the head count in this example. Heads are
transformer-only, and the embedding dimension must be divisible by the head
count. Classifier defaults override shared defaults; shared grid values then
override defaults, and classifier grid values take precedence over shared grid
values for the same setting, rather than crossing with them.

## Preflight checks and reports

Every normal invocation audits **all selected conditions before any training**.
Use `--preflight-only` to stop after the audit, or `--dry-run` to list combinations
without reading data or fitting tokenizers. Preflight fits tokenizers on training
text only, on the CPU; it does not allocate encoded GPU datasets or instantiate
classifiers. BPE audits can take a few minutes on the larger datasets. CUDA is
still checked before the audit, except for `--dry-run`.

Checks cover:

- Nonempty schemas/text, missing values, integer labels, imported ClassLabel
  mappings, per-class counts, and synthetic distributions matching real training.
- Casefold/whitespace-normalized duplicates, conflicting duplicate labels, and
  train/validation overlaps. Synthetic/supplement overlaps with real training
  data are rejected; replay/supplement overlaps are also rejected.
- Numeric/tokenizer/classifier settings, supported parameter names, transformer
  dimensions/sequence capacity, seeds, and matched continuation budgets.
- Actual token counts for training, validation, and all supplement source rows,
  using the same fitted/frozen tokenizer as that initial condition. Overlength
  rows fail rather than being silently truncated. Continuation never fits a new
  tokenizer on the supplement.
- Unknown-token rates for each split. The default warning threshold is 20% of
  encoded tokens; these warnings are diagnostic, not automatic vocabulary tuning.

Policy defaults are explicit in `Experiments/configs/matrix.json`:

```json
"preflight": {
  "overlap_policy": "error",
  "real_overlap_policy": "warn",
  "real_duplicates_policy": "warn",
  "unknown_token_warning_threshold": 0.2
}
```

Native real-data duplicates are reported but retained by default, preserving the
benchmark splits. Use `real_duplicates_policy: "error"` to reject them too.
Synthetic and supplement duplicates always fail.

**The configured research policy retains the original benchmark splits.**
CLINC150's three native train/validation overlaps (including two conflicting
labels) are treated as existing dataset noise: `real_overlap_policy: "warn"`
records them without blocking training. No source rows are removed or rewritten.
Report this small overlap as a dataset limitation; retaining it does not make
those examples independent. Synthetic/supplement validation overlaps remain
errors under `overlap_policy: "error"`, and copies of real training text always
fail. In custom configurations, omitted `real_overlap_policy` inherits
`overlap_policy`, so relaxing native-overlap handling requires an explicit choice.

Successful and failed audits save JSON under `Runs/preflight/<timestamp>.json`.
Set an explicit destination with `--preflight-report path/to/audit.json` (that
report destination is replaced if it already exists). Reports contain effective
condition settings, class counts, overlap counts, token diagnostics, warnings,
errors, and SHA-256 fingerprints of source files and effective split rows in
order. They contain no validation utterances and never load the test split.

Each saved training config links to the preflight report, hashes that report,
and includes input fingerprints plus hashes of its actual training frame
(including the sampled replay mixture) and validation frame. Sources and effective frames are rechecked
before training, so an input change requires a fresh audit. Tokenizer audits are
cached across classifier/seed combinations inside preflight; actual training
still fits its own tokenizer. A missing required input stops preflight before
reading any datasets; select only available conditions when auditing a subset.

## Data and versions

- `real`: real training data, real validation data.
- `fake`: initial synthetic training, evaluated on real validation data.
- `fake-replay-control`: continue from the initial synthetic checkpoint using
  only the original synthetic data.
- `fake-finetuned`: continue from that SAME initial checkpoint using synthetic
  replay plus a sampled synthetic supplement.

Within a matrix batch, matching synthetic conditions share one initial
checkpoint (same dataset, tokenizer, classifier, seed, and initial settings).
The control and treatment each independently reload that checkpoint, preserving
its tokenizer and label mapping. Neither branch starts from the other's result.
If only continuation conditions are selected, the runner creates their initial
checkpoint automatically. The control does not require a supplement file.

By default, synthetic training uses
`Data/<dataset>/synthetic_train_with_definition/data.parquet`. CLINC150's
supplement uses `finetuning_candidates_v6/data.parquet`; AG-News and SST-2 use
`finetuning_supplement_v1/data.parquet` under their respective dataset folders.
These are **inputs**, not automatically generated by the training runner.
Preflight rejects missing or unfinished generation outputs. Provenance, coverage,
and the verified local SST-2 scoring route are documented in
[Data_readiness.md](Data_readiness.md). You can override paths per dataset:

```json
{
  "data": {
    "AG-News": {
      "synthetic": "Data/AG-News/synthetic_train_with_definition/data.parquet",
      "supplement": "Data/AG-News/my_supplement/data.parquet"
    }
  }
}
```

Paths are project-root-relative or absolute. Synthetic files can use `label` or
`intent`; original class IDs are preserved. Synthetic training must have unique,
nonblank text and exactly match real training class counts. Partial generation
outputs will be rejected. Supplements use the existing replay validation rules;
generator-assigned labels are not independently verified.

AG-News uses the generation pipeline's fixed grouped training/validation split,
not its test set. SST-2 uses its supplied validation split. CLINC150 keeps its
existing train/validation splits. No test split is loaded.

## Epoch histories

New runs save `history.json` with online training loss, validation loss,
accuracy, macro F1, actual update counts, and timing for every full or partial
epoch. Validation uses frozen encoded inputs, eval mode, and no gradients.
Training mode is restored before continuing. These diagnostics do not implement
early stopping or change optimizer-step budgets. Final `model.pt` and
`metrics.json` remain paired with the final weights; a zero-epoch run has an
empty history and still receives final validation metrics.

## Matched continuation budget

Both continuation branches use the same seed, reset SGD optimizer, reduced
learning rate, batch size (one), and exact number of optimizer updates.

By default, the budget is `finetuning.epochs * mixture_size`, where mixture size
is the original row count plus the supplement sample count computed using
`finetuning.supplement_fraction`. This retains the previous treatment budget,
while giving the replay-only control the SAME number of updates. The control
may therefore traverse its smaller dataset more times and stop mid-epoch.

To set an explicit budget instead, add `max_updates` to `finetuning`:

```json
"finetuning": {
  "max_updates": 10000,
  "learning_rate_factor": 0.1,
  "supplement_fraction": 0.2
}
```

`max_updates` overrides the epoch-derived continuation budget, not the initial
training duration. Saved configs record the exact `training_updates`, requested
`max_updates`, passes started (`epochs`), full passes (`completed_epochs`), and
`parent_checkpoint`. Compare control versus treatment to estimate the benefit
of including the supplement under a fixed update budget; the initial `fake`
run remains the before-continuation baseline.

The legacy `Synthetic_data_finetuned` entry point retains its earlier two-stage
procedure without the matched control. Use the matrix runner for this comparison.

Matrix runs are now saved under `Runs/batches/<batch>/runs/<condition-id>/`.
Dataset, version, seed, tokenizer, classifier, hyperparameters, source paths,
fine-tuning parent, phase, code/environment, and generation provenance are
recorded in configs. `manifest.json` tracks pending/running/completed/failed
stages. Runs execute sequentially and stop on the first failure. Repeat the
same `--batch-dir` to reuse verified completed work and restart failed stages;
a changed grid/input/code/runtime requires a new batch. Periodic in-run recovery
restores optimizer/RNG state and the exact shuffle cursor without extending the
budget. Ctrl+C once requests a safe pause; use the original command with
`--resume` to continue. See [Pause_resume.md](Pause_resume.md) for external pause
requests and `--checkpoint-every`. Default invocations use a new timestamped batch.
Without a frozen `--protocol`, runs are development-only, not final results.
The default matrix is **3 datasets × 4 versions × 2 tokenizers × 2 classifiers
= 48 conditions** per hyperparameter combination. With initial-checkpoint reuse,
these produce 48 unique training runs: 12 real, 12 initial synthetic, 12 replay
controls, and 12 supplement treatments. The in-memory cache and persistent
manifest both reuse synthetic parents. No existing standalone pilot is silently
promoted or imported into a final batch.
