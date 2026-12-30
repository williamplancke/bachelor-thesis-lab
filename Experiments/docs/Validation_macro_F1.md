# Validation macro F1 by configuration

Each cell is the mean validation macro F1 (%) over seeds 42, 43, and 44. Only seeds are averaged: the 12 rows and four training-condition columns cover all 48 configurations (144 runs) in [`results.csv`](../../results.csv). These are scores on the real validation splits, not held-out test scores.

| Dataset | Classifier | Tokenizer | Real | Synthetic | Replay only | Replay + supplement |
|---|---|---|---:|---:|---:|---:|
| CLINC150 | Mean pooling | Word | 79.02 | 29.01 | 29.05 | 28.24 |
| CLINC150 | Mean pooling | BPE | 77.75 | 28.69 | 28.79 | 28.44 |
| CLINC150 | Transformer encoder | Word | 80.56 | 31.60 | 31.70 | 29.50 |
| CLINC150 | Transformer encoder | BPE | 80.11 | 29.95 | 29.90 | 29.41 |
| AG-News | Mean pooling | Word | 84.48 | 50.25 | 50.40 | 51.77 |
| AG-News | Mean pooling | BPE | 87.27 | 49.06 | 49.23 | 50.94 |
| AG-News | Transformer encoder | Word | 84.66 | 42.53 | 43.18 | 45.75 |
| AG-News | Transformer encoder | BPE | 85.75 | 39.79 | 41.34 | 44.66 |
| SST-2 | Mean pooling | Word | 73.96 | 53.49 | 52.89 | 59.88 |
| SST-2 | Mean pooling | BPE | 76.07 | 53.93 | 54.37 | 63.13 |
| SST-2 | Transformer encoder | Word | 73.96 | 55.63 | 55.92 | 57.52 |
| SST-2 | Transformer encoder | BPE | 74.44 | 53.13 | 52.92 | 56.52 |
