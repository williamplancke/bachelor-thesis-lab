# Final experiment workflow

This workflow separates development, validation selection, and held-out testing.
No command in this document launches a pilot. Tiny fixtures cover the software;
actual training/evaluation requires explicit commands and CUDA.

## 1. Review the protocol and freeze the grid

`Experiments/configs/protocol.json` is a **draft**, not a claim that the final
study has already been approved. Its implemented rules are:

- Research scope: real versus definition-guided synthetic data, and supplement
  versus replay-only continued training at matched updates. No claim that this
  isolates the value of definitions or generator size.
- At least three training seeds, initially `[42, 43, 44]`. They measure training
  variation on the same generated corpus, not independent generator variation.
- Final saved weights are compared at the configured fixed budgets. History
  maxima are diagnostics, not alternative saved checkpoints.
- Within each dataset/classifier/tokenizer, choose ONE common initial setting
  using mean validation macro F1 across **real and fake, equally weighted, over
  all declared seeds**. Apply that same setting to all four versions. The
  continuation branches do not influence this selection. Ties use ascending
  canonical settings JSON, not a favorable seed or held-out result.
- Macro F1 and accuracy are available for all three local held-out datasets.
  SST-2's public labeled release is exactly aligned to the imported test text;
  the results are local held-out scores, not official GLUE server submissions.

Before approval, edit the intended matrix and seed axis. The current general
`matrix.json` still has its earlier one-seed defaults; freezing will reject it
until it agrees with the protocol. Set the intended hyperparameter search now,
not after looking at test results. Select grids/constraints that preflight can
validate. Do not select different settings or durations opportunistically for
whichever training condition looks better. Supply missing supplements first.

```bash
python -m Experiments.protocol --config Experiments/configs/matrix.json --protocol Experiments/configs/protocol.json --output Runs/protocols/final-study --approve
```

This requires an explicit approval flag, a complete matched design, passing
preflight, and accessible declared test sources. It **does not train models or
evaluate test predictions**. It checks label availability (labels only) and
hashes the test files to pin the future sources. The new directory contains:

- `protocol.json`: sealed protocol, resolved matrix, input hashes, preflight,
  test/export policy, code and environment provenance.
- `source.zip`: actual code/config snapshot, including uncommitted source.
- `environment.lock.txt`: exact installed package versions.

The snapshot directory must be new. Source/config changes after freezing block
final execution. Finish code changes first; the source archive, not just a Git
commit, is the reproducible reference. CUDA/Python/package/GPU runtime identity
is checked for final execution. Do not edit the sealed snapshot to bypass checks.

## 2. Run or restart the final batch

```bash
python -m Experiments.run --config Experiments/configs/matrix.json --protocol Runs/protocols/final-study --batch-dir Runs/batches/final-study
```

No test data is read during training or model selection. Every condition has a
stable content-derived ID, with short directory names suitable for Windows.
`manifest.json` tracks pending/running/completed/failed stages, settings, parents,
artifact hashes, and errors. Synthetic parents are planned once, even when only
continuation versions request them.

To restart, run the **same command and batch directory**. Completed stages are
reused only after verifying their identity, checkpoint ZIP integrity, and every
saved artifact hash. A crash between atomic run publication and manifest update
can recover the completed run. Invalid/modified artifacts fail rather than being
overwritten. Changed settings, inputs (including generation sidecars), source,
or runtime require a new batch, not silent reuse.

Both **stage-level and in-run recovery** are supported. The trainer saves model,
optimizer, RNG, tokenizer, shuffle cursor, update count, and history every 10,000
updates and each epoch. An interrupted stage resumes the latest valid point,
not its initialization. Press Ctrl+C once for a safe pause; repeat the original
command with `--resume` to acknowledge it. External `--request-pause update` and
`--request-pause run` commands are also available. See [Pause_resume.md](Pause_resume.md).
Run one process per batch directory. After a hard process kill, inspect the
process and remove a stale `.lock` only when no worker is using it. Hidden
`.pending-*` directories are never completed runs. There is no CPU fallback.

Without `--protocol`, runs are marked **development**. Earlier pilots are not
retroactively promoted to final results. The legacy experiment wrappers also
remain development entry points. A normal invocation gets a new batch directory
by default; use `--batch-dir` explicitly for predictable recovery.

## 3. Aggregate validation results, then select without test access

```bash
python -m Experiments.results --batch Runs/batches/final-study/manifest.json --output Runs/reports/final-validation.json
python -m Experiments.evaluate select --batch Runs/batches/final-study/manifest.json --protocol Runs/protocols/final-study --output Runs/reports/final-selection.json
```

Selection requires the entire frozen matrix to be completed and replicated;
failed/missing settings cannot quietly disappear from the search. It reads only
saved validation metrics and uses the frozen common-setting rule. The selection
file pins the models/artifacts. Existing output selections are not overwritten.

Aggregation writes JSON plus CSVs containing per-seed scores, group means/sample
standard deviations, per-seed paired differences, and aggregate paired
statistics. Differences are **fake minus real**, and **supplement continuation
minus replay-only control**, in proportions (multiply by 100 for percentage
points). It checks matching update budgets and continuation parents/LR/reset
policy, and reports unmatched pairs. One seed has no sample SD, rather than a
misleading zero. These summaries do not claim statistical significance.

Duplicate setting/seed runs fail by default. `--duplicates deduplicate-identical`
allows explicitly recorded removal only when model bytes and metrics agree;
conflicting duplicates still fail. Validation and test summaries are separate.
For new development batches, pass `--phase development`; older standalone pilots
can still be summarized using `Experiments.pilot runs`, but are not accepted as
final-batch evidence.

## 4. Evaluate the selected saved models on held-out data

```bash
python -m Experiments.evaluate test --selection Runs/reports/final-selection.json --dataset AG-News --output Runs/evaluation/ag-news
python -m Experiments.results --evaluation Runs/evaluation/ag-news/evaluation.json --output Runs/reports/ag-news-test.json
```

Use the analogous command for CLINC150. Models and frozen tokenizers are loaded
without retraining or fitting vocabulary. Original class IDs must match. Test
loss, accuracy, macro F1, per-class scores, and confusion matrices are written
under the NEW output directory, never over a run's validation `metrics.json`.
Files pin the protocol, selection, model hashes, and test-source hashes.

Test access is registered in the protocol directory. Once a dataset is bound to
a selection, a different selection cannot reuse it under that protocol; completed
evaluation is not rerun. Failed evaluation can retry the same selection in a new
output directory. A stale evaluation lock needs the same manual process check as
a batch lock. This prevents accidental workflow leakage, not intentional manual
inspection of files. Do not tune against held-out results outside this workflow.

## 5. SST-2: verified public labels for local scoring

The original imported test file still has `-1` labels and is unchanged. The draft
now uses `Data/SST-2/evaluation/test_labeled.parquet`, built from PrincetonML's
public SIF SST-2 labeled release at a pinned Git revision. All **872** development
sentences/labels agree with the existing validation set, and all **1,821** test
sentences match unambiguously under case/whitespace normalization. Matching is
by text, never row position or model prediction; original text/order/IDs are
preserved. Source URLs/checksums and alignment evidence are recorded in
`Data/SST-2/evaluation/provenance.json` and pinned by protocol freeze/evaluation.

Preparation has already been completed. To reproduce it into a NEW destination:

```bash
python -m Scripts.DataPreparation.sst2_test --download --prepare --output Data/SST-2/evaluation_rebuilt
```

This produces no model predictions or scores. Do not feed these labels or test
text to training, supplement generation, or configuration selection. No model
has been evaluated on the newly prepared labels as part of this setup. Local
held-out macro F1/accuracy are available without an external account or submission
quota, but must not be presented as official GLUE leaderboard scores.

```bash
python -m Experiments.evaluate test --selection Runs/reports/final-selection.json --dataset SST-2 --output Runs/evaluation/sst2-test
python -m Experiments.results --evaluation Runs/evaluation/sst2-test/evaluation.json --output Runs/reports/sst2-test.json
```

### Optional official submission route

Submission mode remains supported if explicitly chosen in the draft before
freezing: use the original hidden-label test path, mode `submission`, text column
`sentence`, and ID column `idx`. It writes one official-format `SST-2.tsv`
(`index`, `prediction`) per selected model, with hashes but no local metrics.

```bash
python -m Experiments.evaluate test --selection Runs/reports/final-selection.json --dataset SST-2 --output Runs/evaluation/sst2-submissions
```

**If choosing this optional route, confirm benchmark access and submission limits.** Full
seed-level comparisons require scores for every selected condition, not just the
best seed. The code does not upload data, obtain hidden labels, or create a test
set from validation already used during development. If submission limits make
the study infeasible, declare a genuine independently labeled external test
source and its original class mapping/provenance BEFORE freezing instead. Set
its mode to `labeled`, text/label columns, and path. Missing/negative labels are
rejected. Changing test sources later requires a newly documented protocol,
not pretending earlier held-out feedback never happened.

Official accuracy results can be imported with evidence. A manually transcribed
file has this shape (include every exported condition exactly once):

```json
{
  "source": "Official benchmark report / submission identifiers",
  "evidence_file": "official_report.json",
  "scores": [{"condition_id": "<exported-id>", "accuracy": 0.9}]
}
```

```bash
python -m Experiments.evaluate import-scores --evaluation Runs/evaluation/sst2-submissions/evaluation.json --scores path/to/scores.json --output Runs/evaluation/sst2-scores
python -m Experiments.results --evaluation Runs/evaluation/sst2-scores/evaluation.json --output Runs/reports/sst2-test.json
```

The evidence file is archived and hashed. This is explicitly marked external
manual import, not independently verified benchmark authentication. Macro F1
remains unavailable, reported with zero observations/null statistics, never an
invented number. Predictions and training artifacts must still match exports.

## Reproducibility and boundaries

`requirements.txt` records tested top-level versions. Install the appropriate
CUDA-enabled Torch build using the official installation instructions; the exact
build, CUDA/cuDNN, Python, GPU, all package versions, Git commit/status, and source
hashes are captured per batch/protocol and linked in runs. No installation or
environment changes are performed automatically.

Generation sidecars are hashed and model/prompt/source metadata are recorded.
Legacy generated files with no sidecar are explicitly marked provenance-unknown,
not assigned guessed generation settings. Existing input rows are never changed.

The AG-News/SST-2 supplements and public-label SST-2 scoring route are prepared;
see `Experiments/docs/Data_readiness.md` for provenance and limitations. The
remaining operator decision is approval of the actual final grid/protocol. All
infrastructure can be tested using tiny fixtures; no further full training pilots
are needed to develop it.
