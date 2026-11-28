# -*- coding: utf-8 -*-
"""Use a trained Dense-RAG (or baseline) AraBART model after training.

The saved model folder (runs/<out>/model_k3) holds only the weights. For Dense-RAG the retrieval index is
NOT saved: this script rebuilds it from the training split (same CSV, same --seed, same --first_n as the run).

Examples
  # 1) re-evaluate on the test split of the run (prints ROUGE, writes predictions)
  python rag_infer.py --model_dir runs/AHS_e5_t09/model_k3 --dataset summary.csv --text_col text --summary_col summary \
      --first_n 30000 --seed 42 --mode test --k 3 --retrieve_what summary --sim_threshold 0.9 \
      --encoder_name intfloat/multilingual-e5-base --encoder_prefix "query: " --encoder_max_len 256 --out preds_test.jsonl

  # 2) summarize new texts (one per line in a file, or --text "...")
  python rag_infer.py --model_dir runs/AHS_e5_t09/model_k3 --dataset summary.csv --first_n 30000 --seed 42 --mode text \
      --text_file new_texts.txt --k 3 --retrieve_what summary --sim_threshold 0.9 \
      --encoder_name intfloat/multilingual-e5-base --encoder_prefix "query: " --encoder_max_len 256

  # 3) baseline model (no retrieval, no index needed): add --k 0
Column names: AHS CSV has the article in the column given by --text_col (check your file header).
Use the same --train_max_input/--infer_max_input (--max_input) and --max_gen as in training/evaluation."""
import argparse, json, sys

try:
    import dense_rag as D
except ImportError:                       # file kept under its old name
    import dense_rag_wikihow as D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--tok_name", default="Jezia/AraBART-finetuned-wiki-ar", help="tokenizer (the model folder has none)")
    ap.add_argument("--dataset", required=True, help="CSV/JSON used for training (for the retrieval corpus)")
    ap.add_argument("--text_col", default="text")
    ap.add_argument("--summary_col", default="summary")
    ap.add_argument("--first_n", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42, help="must equal the training seed (it defines the split)")
    ap.add_argument("--mode", choices=["test", "text"], default="test")
    ap.add_argument("--text", default=None)
    ap.add_argument("--text_file", default=None)
    ap.add_argument("--k", type=int, default=3, help="0 = baseline, no retrieval")
    ap.add_argument("--retrieve_what", default="summary", choices=["article", "summary", "pair"])
    ap.add_argument("--sim_threshold", type=float, default=0.9)
    ap.add_argument("--encoder_name", default="intfloat/multilingual-e5-base")
    ap.add_argument("--encoder_prefix", default="query: ")
    ap.add_argument("--encoder_max_len", type=int, default=256)
    ap.add_argument("--src_share", type=float, default=0.5)
    ap.add_argument("--snippet_tokens", type=int, default=48)
    ap.add_argument("--max_input", type=int, default=512)
    ap.add_argument("--max_gen", type=int, default=128, help="32 for AHS, 128 for WikiHow")
    ap.add_argument("--num_beams", type=int, default=4)
    ap.add_argument("--gen_batch", type=int, default=16)
    ap.add_argument("--out", default=None, help="write predictions (JSONL)")
    args, _ = ap.parse_known_args()

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = D.CFG()
    cfg.dataset_name, cfg.text_col, cfg.summary_col = args.dataset, args.text_col, args.summary_col
    cfg.first_n, cfg.seed, cfg.max_samples = args.first_n, args.seed, 0
    cfg.encoder_name, cfg.encoder_prefix, cfg.encoder_max_len = args.encoder_name, args.encoder_prefix, args.encoder_max_len
    cfg.subset_indices = None

    texts, sums = D.load_data(cfg)
    i_tr, _i_va, i_te = D.split_indices(len(texts), cfg.seed)
    tr_src, tr_ref = [texts[i] for i in i_tr], [sums[i] for i in i_tr]

    tok = AutoTokenizer.from_pretrained(args.tok_name)
    probe = tok("ا", add_special_tokens=False)["input_ids"]
    full = tok("ا")["input_ids"]
    pos = next(i for i in range(len(full) - len(probe) + 1) if full[i:i + len(probe)] == probe)
    sp_pre, sp_suf = full[:pos], full[pos + len(probe):]
    n_special = len(sp_pre) + len(sp_suf)
    sep_ids = tok("\n", add_special_tokens=False)["input_ids"][:1] or [tok.sep_token_id]
    budget = args.max_input - n_special

    # queries
    if args.mode == "test":
        queries = [texts[i] for i in i_te]
        refs = [sums[i] for i in i_te]
    else:
        queries = [args.text] if args.text else [l.strip() for l in open(args.text_file, encoding="utf-8") if l.strip()]
        refs = None

    nbrs = sims = None
    if args.k > 0:
        emb, _ = D.encode_all(cfg, {"train": tr_src, "query": queries}, device)
        nbrs, sims = D.search(emb["query"], emb["train"], args.k, False)
        del emb
    tr_ids = tok(tr_src, add_special_tokens=False)["input_ids"]
    tr_ref_ids = tok(tr_ref, add_special_tokens=False)["input_ids"]
    q_ids = tok(queries, add_special_tokens=False)["input_ids"]

    def passage(m):
        if args.retrieve_what == "summary":
            return tr_ref_ids[m]
        if args.retrieve_what == "pair":
            return tr_ref_ids[m] + list(sep_ids) + tr_ids[m][:args.snippet_tokens]
        return tr_ids[m]

    inputs, used = [], []
    for j, ids in enumerate(q_ids):
        if args.k == 0:
            body, nb = ids[:budget], []
        else:
            nb = [m for m, sv in zip(nbrs[j], sims[j]) if sv >= args.sim_threshold]
            body = D.compose_body(ids, [passage(m) for m in nb], budget, sep_ids, args.src_share)
        inputs.append(sp_pre + body + sp_suf)
        used.append(nb)

    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_dir).to(device)
    if device == "cuda":
        model.half()
    model.eval()
    order = sorted(range(len(inputs)), key=lambda i: len(inputs[i]))
    preds = [None] * len(inputs)
    for s in range(0, len(order), args.gen_batch):
        ix = order[s:s + args.gen_batch]
        batch = tok.pad({"input_ids": [inputs[i] for i in ix]}, return_tensors="pt").to(device)
        with torch.no_grad():
            gen = model.generate(**batch, num_beams=args.num_beams, max_length=args.max_gen, early_stopping=True)
        for i, t in zip(ix, tok.batch_decode(gen, skip_special_tokens=True)):
            preds[i] = t.strip()

    if refs is not None:
        r = D.score_texts(preds, refs)
        print("ROUGE-1/2/L = %.2f / %.2f / %.2f  (n=%d)" % (r["rouge1"], r["rouge2"], r["rougeL"], r["n"]))
    else:
        for q, p, nb in zip(queries, preds, used):
            print("TEXT   :", q[:200].replace("\n", " "))
            print("SUMMARY:", p)
            for m in nb:
                print("  retrieved:", (tr_ref[m] if args.retrieve_what != "article" else tr_src[m][:80]).replace("\n", " "))
            print()
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for i, p in enumerate(preds):
                rec = {"pred": p}
                if refs is not None:
                    rec["ref"] = refs[i]
                if sims is not None:
                    rec["sim1"] = float(sims[i][0])
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print("saved ->", args.out)


if __name__ == "__main__":
    main()
