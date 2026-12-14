# Supplement and SST-2 scoring readiness

No final classifier training or held-out model evaluation is part of this setup.
The main hyperparameter grid is unchanged; only data/scoring paths are configured.
The completed sources passed all **48 default preflight conditions**, with zero
blocking errors. Audit: `Runs/preflight/completed_data_readiness.json`.

## AG-News and SST-2 supplements

The class-balanced sources are:

| Dataset | Rows | Per class | Output |
|---|---:|---:|---|
| AG-News | 200 | 50 across four classes | `Data/AG-News/finetuning_supplement_v1/data.parquet` |
| SST-2 | 200 | 100 across two classes | `Data/SST-2/finetuning_supplement_v1/data.parquet` |

`Experiments/configs/matrix.json` points to these files, and the runner uses them
as the default supplements for those datasets. CLINC150's existing 204-row
`finetuning_candidates_v6` source is not modified.

Specifications live under `Experiments/finetuning/specs/`:
`ag_news_supplement.json` and `sst2_supplement.json`. They use fixed contrastive
class boundaries and diverse coverage/style slots, not adaptive validation-error
mining. No real examples, validation text, test text, or reconstructed SST-2 labels
are supplied to the generator. Real TRAIN and the original synthetic foundation
are used only for mechanical overlap exclusions. AG-News's real training partition
is the same grouped holdout construction used by existing experiments.

Generation uses local Qwen3.5:9B with thinking disabled, explicit seeds and model
digest, and full GPU residency checks. There are bounded retries and explicit
resume checks for unchanged model/spec/source/runner identity. Each directory
contains the actual Parquet, a generation config with source hashes, raw accepted
candidates with label cues for inspection, and the full request/response JSONL log.
Label cues and other metadata are never classifier inputs.

```bash
# Plans only, no inference.
python -m Scripts.DataGeneration.supplements --dataset AG-News
python -m Scripts.DataGeneration.supplements --dataset SST-2

# Actual generation; existing outputs require matching --resume, never overwrite.
python -m Scripts.DataGeneration.supplements --dataset AG-News --generate
python -m Scripts.DataGeneration.supplements --dataset SST-2 --generate
```

Completed sources are explicitly `completed_unreviewed`: mechanical uniqueness,
length/schema/class checks do not prove semantic label correctness. There is no
independent semantic annotation claim. Preflight rejects in-progress/failed
sources and verifies completed-data hashes. Native train/validation overlaps are
reported according to the existing warning-only real-data policy; generated
validation overlaps still fail. Held-out text is not an adaptive generation filter.

The supplement is a **small source sampled with replacement**, not a new full
training dataset. At the existing 20% mixture setting, AG-News draws approximately
27,000 supplement rows per pass from 200 unique examples, and SST-2 approximately
16,837 from 200. This is substantial oversampling and must be reported. The
matched replay-only control retains the same optimizer-update budget. Balanced
SST-2 supplementation also changes class exposure slightly; any improvement is
the effect of the supplement mixture, not proof of an isolated semantic mechanism.
CLINC150's earlier targeted-intent strategy is different and should not be
presented as an identical generation ablation across tasks.

## Verified local SST-2 scoring route

The imported `Data/SST-2/test-00000-of-00001.parquet` remains unchanged with `-1`
labels. Local labels are reconstructed from the public academic SST-2 release
in PrincetonML/SIF, pinned at commit:

`84b5b4c1c1ca20b6af19fc78cae005a1818ec571`

Sources:

- `https://raw.githubusercontent.com/PrincetonML/SIF/84b5b4c1c1ca20b6af19fc78cae005a1818ec571/data/sentiment-dev`
- `https://raw.githubusercontent.com/PrincetonML/SIF/84b5b4c1c1ca20b6af19fc78cae005a1818ec571/data/sentiment-test`

Downloaded source bytes and revision metadata are retained under
`Data/SST-2/source/`. File SHA-256 values are pinned in the preparation script.
The Stanford-hosted original archive was unreachable during setup; the exact
public mirror and its revision are disclosed rather than attributed to a
successful Stanford download. Cite Stanford Sentiment Treebank (Socher et al.,
2013) and disclose this SIF distribution (Arora, Liang, and Ma, 2017) in the thesis.

`Scripts/DataPreparation/sst2_test.py` verifies:

- All **872** development sentences match, with **zero label disagreements**
  against the existing validation set, confirming the 0=negative / 1=positive
  mapping.
- All **1,821** imported test sentences match unambiguously by exact
  casefold/whitespace-normalized text keys. There is no fuzzy matching or reliance
  on source row order, and ambiguous/missing matches fail.
- Original test sentence strings, order, and benchmark IDs remain unchanged.
- Only labels are attached to a NEW artifact; original files are never rewritten.

Prepared artifacts:

- `Data/SST-2/evaluation/test_labeled.parquet`
- `Data/SST-2/evaluation/provenance.json`

```bash
# Reproduce into a NEW destination, with checksum-verified downloads if needed.
python -m Scripts.DataPreparation.sst2_test --download --prepare --output Data/SST-2/evaluation_rebuilt
```

The draft protocol now uses **labeled local evaluation** for SST-2 and pins this
provenance alongside the test artifact. Macro F1 and accuracy can both be computed
on all selected models locally, with no external submission account or quota.
Results must be called local held-out SST-2 scores, **not official GLUE server
scores**. The optional official submission/export workflow remains available.

Acquiring/alignment-checking these labels did not evaluate any model. They remain
out of training, vocabulary fitting, generation, preflight model selection, and
hyperparameter decisions. The final evaluator alone consumes them after protocol
freezing and validation-only model selection.
