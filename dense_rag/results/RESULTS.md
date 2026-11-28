# Results index

Every number in the paper comes from one of the `results.json` files in `runs/` (renamed after the run they came from).
ROUGE is the per-example F averaged and scaled to 0-100, on whitespace tokens, no stemmer. "Test" is the augmented test set (`test_augmented`).

| run file | k | seed | encoder | retrieved | threshold | window | epochs | val R-L | test R-1 | test R-2 | test R-L | used in |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AHS_base_s42_first | k=0 | 42 | - | - | - | 512 | 5 | 50.60 | 51.81 | 36.79 | 51.48 | Table 4/6, seed 42 baseline |
| AHS_e5_s42_first | k=3 | 42 | multilingual-e5-base | summary | 0.9 | 512 | 5 | 51.44 | 52.71 | 37.55 | 52.33 | Table 4/6, seed 42 Dense-RAG; Table 7 final |
| AHS_base_s1 | k=0 | 1 | - | - | - | 512 | 5 | 51.30 | 50.99 | 36.18 | 50.59 | Table 4/6, seed 1 baseline |
| AHS_base_s2 | k=0 | 2 | - | - | - | 512 | 5 | 51.00 | 51.32 | 36.62 | 51.03 | Table 4/6, seed 2 baseline (file out_dir said AHS_base_s1; it is seed 2) |
| AHS_e5_s1 | k=3 | 1 | multilingual-e5-base | summary | 0.9 | 512 | 5 | 51.84 | 51.51 | 36.63 | 51.17 | Table 4/6, seed 1 Dense-RAG |
| AHS_e5_s2 | k=3 | 2 | multilingual-e5-base | summary | 0.9 | 512 | 5 | 51.76 | 52.63 | 37.92 | 52.32 | Table 4/6, seed 2 Dense-RAG |
| AHS_base_s42_repeat | k=0 | 42 | - | - | - | 512 | 5 | 50.60 | 51.92 | 36.79 | 51.58 | Table 9 and bootstrap (repeat of seed 42 baseline) |
| AHS_e5_s42_repeat | k=3 | 42 | multilingual-e5-base | summary | 0.9 | 512 | 5 | 51.36 | 52.64 | 37.51 | 52.26 | Table 9 and bootstrap (repeat of seed 42 Dense-RAG) |
| AHS_first_recipe_articles | k=0 | 42 | - | - | - | 512 | 3 | 49.75 | 51.52 | 36.22 | 51.17 | Table 7 (first recipe: baseline and neighbor articles, MiniLM) |
| AHS_first_recipe_articles | k=3 | 42 | paraphrase-multilingual-MiniLM-L12-v2 | article | 0.0 | 512 | 3 | 49.74 | 51.02 | 35.81 | 50.72 | Table 7 (first recipe: baseline and neighbor articles, MiniLM) |
| AHS_first_recipe_headlines | k=3 | 42 | paraphrase-multilingual-MiniLM-L12-v2 | summary | 0.0 | 512 | 3 | 50.13 | 51.32 | 35.80 | 51.03 | Table 7 (MiniLM, neighbor headlines, first recipe) |
| AHS_minilm_headlines_t08 | k=3 | 42 | paraphrase-multilingual-MiniLM-L12-v2 | summary | 0.8 | 512 | 5 | 50.84 | 52.07 | 36.81 | 51.73 | Table 7 (MiniLM, headlines, threshold 0.8) |
| AHS_minilm_pair | k=3 | 42 | paraphrase-multilingual-MiniLM-L12-v2 | pair | 0.8 | 512 | 5 | 50.51 | 51.79 | 36.57 | 51.42 | Table 7 (headline + article snippet) |
| AHS_e5_t08 | k=3 | 42 | multilingual-e5-base | summary | 0.8 | 512 | 5 | 51.04 | 52.70 | 37.64 | 52.35 | Table 7 (e5, threshold 0.8) |
| AHS_e5_t09_rerun | k=3 | 42 | multilingual-e5-base | summary | 0.9 | 512 | 5 | 51.40 | 52.80 | 37.70 | 52.43 | Table 7 note (repeat of e5 threshold 0.9; about 0.1 noise) |
| AHS_e5_dropout03 | k=3 | 42 | multilingual-e5-base | summary | 0.9 | 512 | 5 | 51.20 | 52.59 | 37.35 | 52.25 | Table 7 (retrieval dropout 0.3) |
| WikiHow_first_run_s42 | k=0 | 42 | - | - | - | 512 | 3 | 20.22 | 23.18 | 9.17 | 20.12 | Section 4.3 and Table 3 context (first run: baseline k=0 and neighbor articles k=3, old recipe) |
| WikiHow_first_run_s42 | k=3 | 42 | paraphrase-multilingual-MiniLM-L12-v2 | article | 0.0 | 512 | 3 | 17.89 | 20.53 | 7.79 | 17.81 | Section 4.3 and Table 3 context (first run: baseline k=0 and neighbor articles k=3, old recipe) |
| WikiHow_base_s42 | k=0 | 42 | - | - | - | 512 | 5 | 19.69 | 23.11 | 9.14 | 20.15 | Table 5, Table 8 (baseline, window 512) |
| WikiHow_base_s1 | k=0 | 1 | - | - | - | 512 | 5 | 19.81 | 23.06 | 9.03 | 20.01 | Table 5 baseline seed 1 |
| WikiHow_base_s2 | k=0 | 2 | - | - | - | 512 | 5 | 19.92 | 23.16 | 9.11 | 20.12 | Table 5 baseline seed 2 |
| WikiHow_e5_s42 | k=3 | 42 | multilingual-e5-base | summary | 0.9 | 512 | 5 | 19.58 | 22.74 | 9.25 | 19.87 | Table 5, Table 8 (AHS configuration; file out_dir said wikihow_e5_s2 but seed is 42) |
| WikiHow_e5_s1 | k=3 | 1 | multilingual-e5-base | summary | 0.9 | 512 | 5 | 19.67 | 22.73 | 9.21 | 19.83 | Table 5 Dense-RAG seed 1 |
| WikiHow_A_s42 | k=3 | 42 | multilingual-e5-base | summary | 0.94 | 512 | 5 | 19.75 | 22.97 | 9.28 | 20.06 | Table 8 (threshold 0.94, encoder 512) |
| WikiHow_B_s42 | k=3 | 42 | multilingual-e5-base | summary | 0.94 | 768 | 5 | 20.19 | 23.63 | 9.57 | 20.64 | Table 8 (A + window 768) |
| WikiHow_base768_s42 | k=0 | 42 | - | - | - | 768 | 5 | 20.21 | 23.49 | 9.19 | 20.41 | Table 8 (baseline, window 768) |

## Known gaps

* WikiHow Dense-RAG seed 2 (AHS configuration): the results file was not saved; its scores (test 22.77 / 9.22 / 19.99, validation 22.74 / 9.20 / 19.93) were copied from the training log.
* `WikiHow_first_run_s42` used the older recipe (3 epochs, no label smoothing, no warmup) and neighbor articles. Early AHS runs (first recipe) are marked in Table 7 of the paper.
* Runs on the same seed differ by about 0.1 ROUGE (GPU non-determinism): compare `AHS_e5_s42_first`, `AHS_e5_s42_repeat` and `AHS_e5_t09_rerun`.
* Table 6 seed 42 uses the first pair (`*_first`). Table 9 and the bootstrap use the repeat pair, whose predictions are in `predictions/AHS_seed42_repeat/`.
