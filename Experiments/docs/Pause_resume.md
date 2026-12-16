# Safe pause and in-run resumption

The matrix runner now saves **full training-state checkpoints**, not just the
final model. Both initial training and the two continuation branches support
in-run recovery. No complete training experiments are required to test it; tiny
CUDA tests compare uninterrupted/resumed weights, optimizer state, and histories.

## Start a batch

```bash
python -m Experiments.run --config Experiments/configs/matrix.json --protocol Runs/protocols/final-study --batch-dir Runs/batches/final-study
```

A periodic checkpoint is saved after every **10,000 optimizer updates** and every
full/partial epoch. Initialization is saved before the first update too. Set a
different positive interval with `--checkpoint-every 5000`, for example. It is an
operational setting, not a new hyperparameter or a change to the update budget.

Checkpoints are stored at:

```text
Runs/batches/final-study/checkpoints/<condition-id>/latest.pt
```

Only the latest state is retained. It is replaced atomically on the same
filesystem after flushing the complete write. A partial write cannot replace the
previous checkpoint. CRC checks, bindings, cursor validation, and manifest hashes
reject corrupt, altered, or rolled-back state. A newer valid publication can be
recovered if the process died before the manifest update.

## Request a pause

From the running terminal, press **Ctrl+C once**. The signal handler requests a
pause; it does not interrupt an optimizer step or serialize a half-updated model.
The worker saves state after a completed update, records `paused` in the manifest,
releases the batch lock, and exits normally with a checkpoint message.

Alternatively, from another terminal:

```bash
# Stop safely within the current run, after a completed update.
python -m Experiments.run --batch-dir Runs/batches/final-study --request-pause update

# Finish the current run and pause before the next stage.
python -m Experiments.run --batch-dir Runs/batches/final-study --request-pause run
```

These coordination commands do not start training, read the matrix, or require
CUDA. They write `PAUSE.json`; the active worker polls it. A pause requested during
validation waits for that pass to finish, saving its history once. Tokenizer
fitting/encoding may also finish before the first training-safe pause point.

Pressing **Ctrl+C a second time** forces an immediate abort. Killing the process,
closing the terminal, or a power failure may bypass the handler entirely. In
those cases only the last complete periodic/epoch checkpoint is guaranteed usable;
work after that point can be lost and replayed. A damaged disk/checkpoint fails
closed rather than silently restarting from scratch.

## Resume

Repeat the original command and add `--resume`:

```bash
python -m Experiments.run --config Experiments/configs/matrix.json --protocol Runs/protocols/final-study --batch-dir Runs/batches/final-study --resume
```

`--resume` acknowledges/clears the pause request **only after obtaining the batch
lock**. Running without it while `PAUSE.json` remains simply reports that the
batch is paused. After an abrupt failure without a pause flag, repeating the
original command also automatically loads any valid in-run checkpoint.

A hard kill may leave `.lock`; inspect the old process and remove the stale lock
only when no worker is using the batch. Do not remove checkpoints to bypass
validation errors. Changed inputs, code, runtime, model settings, parent artifacts,
or budgets require a new batch/protocol as before. Finish implementation/config
changes BEFORE freezing the final protocol. This feature cannot invent optimizer
states for runs created before in-run checkpoints existed.

## What is restored

- Model parameters/buffers and the complete SGD optimizer state/parameter groups.
- Frozen tokenizer, original labels, and input fingerprints.
- Python, NumPy, Torch CPU, and all visible CUDA RNG states.
- Epoch, actual shuffled row permutation, next row position, and cumulative updates.
- Partial epoch loss sum, completed histories/validation results, and active timing.

The dataset is re-encoded with the saved tokenizer; vocabulary is NOT refitted.
RNG restoration happens AFTER construction/re-encoding, so setup cannot advance
the resumed dropout stream. Partial epochs and a `max_updates` budget finish only
their remaining updates. Validation/history is not duplicated at epoch boundaries.
The final artifacts always describe final weights, not the last pause point.
Checkpoint files are removed only after final run publication succeeds; a crash
in that publication window is recovered by the existing batch manifest logic.

The configured budget is a **total per stage**, not an additional amount after
resuming. Extending epochs is a new experiment/explicit continuation, not resume.
The saved config records `resumed_from_updates`, and the manifest records resume
events/checkpoint progress. Timing excludes downtime and checkpoint-write overhead;
weights/metrics/loss histories, not wall-clock timings, are the equivalence checks.
State restoration does not promise bitwise identity across different GPU/runtime
implementations or inherently nondeterministic kernels. Same-runtime tiny tests
exercise transformer dropout, nonempty momentum state, both tokenizers, warm-start
continuation, and failures mid-update.

`checkpoint=` in the Python trainer remains a DIFFERENT feature: a deliberate
fine-tuning parent starts a new stage with fresh SGD. Its own `checkpoint_dir`
then restores that stage's optimizer/cursor if paused. Standalone callers can opt
in using `Training.train.main(..., checkpoint_dir=..., checkpoint_every=10000)`;
reusing that directory with the original inputs/settings automatically resumes it.
The command-line matrix runner enables checkpointing by default.

Intermediate checkpoints and pause/lock controls under the default
`Runs/batches/` tree are ignored by Git; custom in-repository locations may need
additional ignore rules. Model computation remains CUDA-only; CPU tensors in the recovery file are storage copies,
not a CPU-training fallback.
