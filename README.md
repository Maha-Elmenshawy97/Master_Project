# Dense-RAG for Arabic summarization (AraBART)

Code for the paper "Dense Retrieval-Augmented Generation for Arabic Summarization: A Hybrid Approach Using AraBART".
Fine-tunes AraBART with and without retrieved training-set summaries/articles appended to the input, on Arabic WikiHow and AHS.

## Files
| file | purpose |
|---|---|
| `dense_rag.py` | split, retrieve, fine-tune, evaluate (one run = one seed, one setting). Writes `runs/<out>/results.json`, `split_indices.json`, `pred_*.jsonl`, `model_k{k}/` |
| `run_wikihow_exps.py` | the three exploratory WikiHow runs (A, B, BASE768) one after another |
| `paired_bootstrap.py` | paired bootstrap CI of RAG minus baseline on the same test predictions |
| `by_similarity.py` | gain by similarity of the best retrieved neighbour (needs `sim1` in the RAG predictions) |
| `rag_infer.py` | use a trained model afterwards: re-evaluate on the test split or summarize new texts |

Install: `pip install -r requirements.txt` (results were produced with torch 2.11, transformers 5.20.2, 2 GPUs, effective batch 32).

## Results in this repository
`results/runs/*.json` are the `results.json` files of every run reported in the paper, and `results/RESULTS.md` maps each paper table to its run files and lists known gaps (one WikiHow results file was not saved). `results/predictions/AHS_seed42_repeat/` holds the test predictions used for the paired bootstrap, the similarity analysis and the AHS examples of Appendix A; `results/predictions/WikiHow768_seed42_repeat/` holds the WikiHow 768-token pair used for Table 9b and the WikiHow examples.
Model weights (about 1.5 GB each) are not stored here: [AUTHOR TO ADD: Hugging Face Hub or Zenodo link].

## Data
* AHS: Kaggle `fadyelkbeer/headlines`, file `summary.csv`; the paper uses the first 30,000 rows (`--first_n 30000`).
* WikiHow: Kaggle `fadyelkbeer/arabic-text-summarization-30-000` (`wikiHow.csv`) or the HF dataset `Abdelkareem/wikihow-arabic-summarization`.
Pass `--dataset <csv or HF id> --text_col <article column> --summary_col <summary column>` (check your file header).

## Reproduce the reported runs (seeds 42, 1, 2)
Common recipe: `--label_smoothing 0.1 --warmup_ratio 0.05 --load_best --epochs 5`

AHS, baseline (no retrieval):
`python dense_rag.py --dataset summary.csv --first_n 30000 --max_target 32 --max_gen 32 --ks 0 --seed 42 --label_smoothing 0.1 --warmup_ratio 0.05 --load_best --epochs 5 --out runs/AHS_base_s42`

AHS, Dense-RAG (final configuration):
`python dense_rag.py --dataset summary.csv --first_n 30000 --max_target 32 --max_gen 32 --ks 3 --seed 42 --retrieve_what summary --sim_threshold 0.9 --encoder_name intfloat/multilingual-e5-base --encoder_prefix "query: " --encoder_max_len 256 --label_smoothing 0.1 --warmup_ratio 0.05 --load_best --epochs 5 --out runs/AHS_e5_s42`

WikiHow: same two commands without `--first_n/--max_target/--max_gen` (defaults 128/128).
Repeat with `--seed 1` and `--seed 2`; use a different `--out` for every run (a reused folder is overwritten).
The seed also changes the 70/15/15 split, so compare baseline and Dense-RAG only within the same seed.
Runs on the same seed differ by about 0.1 ROUGE because of GPU non-determinism.

## Analysis on saved predictions
```
python paired_bootstrap.py runs/AHS_base_s42/pred_test_k0_aug.jsonl runs/AHS_e5_s42/pred_test_k3_aug.jsonl
python by_similarity.py   runs/AHS_base_s42/pred_test_k0_aug.jsonl runs/AHS_e5_s42/pred_test_k3_aug.jsonl
```
Both files must come from the same seed. ROUGE uses whitespace tokens and no stemmer (the default `rouge_score` tokenizer drops Arabic letters).

## Using a trained model
1. Get the model out of Kaggle: Save Version, then download `runs/<out>/model_k3` from the notebook Output tab (or create a Kaggle Dataset from it, or `model.push_to_hub("name/repo", private=True)` with a token in Kaggle Secrets). The folder holds weights only; the tokenizer is `Jezia/AraBART-finetuned-wiki-ar`.
2. Dense-RAG also needs its retrieval index, which is rebuilt from the training CSV with the same `--seed` and `--first_n`. `rag_infer.py` does this (see the examples at the top of that file). A baseline model needs no index (`--k 0`).
