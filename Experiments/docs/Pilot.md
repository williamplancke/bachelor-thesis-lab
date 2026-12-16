# Vocabulary and convergence pilot

This is exploratory development using TRAIN and validation only. It does not
perform final test evaluation or establish statistically reliable performance
from a single seed. The full `matrix.json` remains unchanged.

## 1. Compare vocabulary coverage without training

```bash
python -m Experiments.run --config Experiments/configs/pilot_vocabulary.json --preflight-only --preflight-report Runs/preflight/pilot_vocabulary.json
python -m Experiments.pilot preflight Runs/preflight/pilot_vocabulary.json --output Runs/preflight/pilot_vocabulary_summary.csv
```

This audits **18 conditions**: three datasets, real/synthetic training, and word
vocabulary limits **2,000 / 5,000 / 10,000**. The classifier axis is restricted to
mean pooling because it does not affect tokenizer diagnostics. Each tokenizer
fits its entire condition's training corpus, never validation. No classifier is
constructed or trained by these commands. Model operations remain CUDA-only;
tokenization and report generation use CPU.

Inspect training and validation unknown-token percentages, requested versus
actual vocabulary sizes, and maximum token counts. A cap can exceed the number
of unique training words, so the actual vocabulary may be smaller. Prefer a
reasonable coverage/cost trade-off, not simply the largest vocabulary. Unknown
rates alone are not evidence of classifier quality.

The pilot uses sequence length **320**, above the previously audited maximum of
276 WORD tokens in training. All pilot vocabulary settings use the same length;
preflight still rejects any newly oversized training or validation input. This
is not an appropriate BPE sequence-length recommendation.

## 2. Train a small shortlist explicitly

`pilot_training.json` provides a **provisional** shortlist: AG-News real and
synthetic data, mean pooling, vocabularies **5,000 / 10,000**, five epochs, seed
42. Review the coverage report before editing this shortlist. AG-News is chosen
because its 500-word coverage was particularly poor.

```bash
# Preview four runs first.
python -m Experiments.run --config Experiments/configs/pilot_training.json --dry-run

# This command actually starts CUDA training, with automatic preflight first.
python -m Experiments.run --config Experiments/configs/pilot_training.json
```

These runs use the full training/validation partitions, not a sampled toy
subset: approximately **2.16 million optimizer updates** across four runs.
They are much smaller than the full spectrum, but not instantaneous. To start
with only real data, append `--versions real`. You can override `--datasets` or
`--classifiers` with the existing matrix filters, but keep comparisons controlled.
Fine-tuning and its missing AG-News/SST-2 supplements are not part of this pilot.

## 3. Inspect convergence histories

All newly trained runs save `history.json`, a list with one record per full or
partial training epoch:

- `training_loss`: average online training cross-entropy over actual updates.
- `validation_loss`, `validation_accuracy`, `validation_macro_f1`: evaluated
  after that epoch's updates, with dropout disabled and no gradients.
- `epoch_updates`, cumulative `training_updates`, `epoch_complete`.
- `training_seconds`, `validation_seconds` (excluding tokenizer fitting/encoding).

History is published with the other artifacts after successful training. The
separate in-run checkpoints preserve unfinished histories and optimizer/RNG state;
see [Pause_resume.md](Pause_resume.md). Training mode is restored after each
validation pass; matched continuation budgets are unchanged. Validation costs an
additional forward pass over the real validation split after every epoch.

```bash
python -m Experiments.pilot runs Runs/<first-run> Runs/<second-run> --output Runs/pilot_convergence.csv
```

The summary reports best observed validation macro F1/epoch separately from
final metrics, plus losses, update counts, actual vocabulary size, and timing.
The earliest epoch wins ties. **`model.pt` and `metrics.json` always describe the
FINAL weights**, not the best history row. There is no automatic early stopping
or best-checkpoint selection. Existing older runs without histories can still
be summarized, but have no best-epoch or timing information.

Five epochs only show early convergence behavior. If validation metrics are
still improving, extend the pilot before choosing a final training duration.
If training loss improves while validation loss worsens, investigate overfitting.
Compare real and synthetic conditions at consistent budgets; do not silently
pick a different stopping rule for whichever condition looks better. After the
mean-pooling screen, confirm settings on the transformer before committing to
the full matrix. Final comparisons still need multiple seeds and an independent
evaluation protocol.
