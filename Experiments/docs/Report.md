# Thesis notes: synthetic training data for text classification

## Research design

Two questions: How does definition-guided synthetic training compare with real training? Does a synthetic supplement improve continued training over replay alone at a matched update budget?

- **Tasks:** CLINC150 intent classification (150 intents plus out-of-scope; 15,250 training rows), AG-News topic classification (4 classes; 107,999 training rows), and SST-2 sentiment classification (2 classes; 67,349 training rows).
- **Data:** Each synthetic foundation matched the real training set's size and per-class counts. Label definitions were derived from real training examples; the foundation generator received the definitions, not the original examples. Preflight found no normalized text overlaps between synthetic training data and real training or validation.
- **Comparisons:** Mean pooling and a transformer encoder, each with word and subword-BPE tokenization, ran under four training conditions with seeds 42–44 (144 runs). Tokenizers were fitted on their own training corpus and frozen for validation. Both continuation branches started from the same synthetic checkpoint and received the same number of updates; the treatment drew about 20% of its training mixture with replacement from a 200–204-row supplement.

## Validation results

Each range covers the four classifier/tokenizer combinations after averaging over three seeds. Differences are percentage points (pp), computed within matched configurations.

| Dataset | Real macro F1 (%) | Synthetic macro F1 (%) | Synthetic − real (pp) | Supplement − replay (pp) |
|---|---:|---:|---:|---:|
| CLINC150 | 77.75–80.56 | 28.69–31.60 | −50.16 to −48.97 | −2.20 to −0.35 |
| AG-News | 84.48–87.27 | 39.79–50.25 | −45.96 to −34.23 | +1.36 to +3.32 |
| SST-2 | 73.96–76.07 | 53.13–55.63 | −22.13 to −18.33 | +1.60 to +8.76 |

Synthetic training lagged real training in every configuration. The supplement improved mean validation macro F1 on AG-News and SST-2, but not on CLINC150. On CLINC150, generated requests averaged **18.57 words vs. 8.32** for real training requests: matching class counts did not match the length distribution.

## Limits on interpretation

These are **validation scores**, not held-out test results. Seeds measure training variation on fixed corpora. The final study does not isolate the effect of label definitions, generator choice, or supplement quality. CLINC150's supplement targeted 11 intents using validation feedback; the other supplements covered all classes. Generated labels were not independently verified. CLINC150's original splits retain three train–validation overlaps (two with conflicting labels) and two train–test overlaps; these were not introduced by synthetic generation.

Sources: [frozen batch and run metrics](../../Runs/batches/final-study/manifest.json), [CLINC150 audit](../../Data/CLINC150/audit/audit.json), and supplement design notes for [CLINC150](../finetuning/docs/finetuning_review.md) and [AG-News/SST-2](Data_readiness.md).
