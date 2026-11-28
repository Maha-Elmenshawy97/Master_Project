#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dense-RAG for Arabic summarization (AraBART) - Arabic WikiHow
=============================================================
Single-file, re-runnable pipeline: split -> retrieve -> fine-tune -> evaluate.

Quick start
-----------
  pip install torch transformers datasets sentence-transformers sentencepiece
  SMOKE=1 python dense_rag_wikihow.py --smoke        # ~minutes, checks everything works
  python dense_rag_wikihow.py                        # fixed pipeline, k in {0 (baseline), 3}
  python dense_rag_wikihow.py --ks 0,1,3,5           # k study (validation-based selection)
  python dense_rag_wikihow.py --legacy               # approximates the ORIGINAL pipeline

IMPORTANT: re-running cannot reproduce the published numbers digit-for-digit
(different split permutation / bug fixes / GPU non-determinism). The script
records everything needed to make a run reproducible and auditable:
config, library versions, split indices, length statistics, near-duplicate
statistics, per-k validation/test scores, predictions (JSONL).

What is fixed compared with the original code
---------------------------------------------
 1. Labels are padded with -100 (dynamic padding), not with the pad id.
 2. Retrieved passages get their own token budget (source is not allowed to
    push them out of the 512-token window)           -> --augment per_part
 3. A training article is not retrieved as its own neighbour (exclude_self).
 4. Model selection / monitoring uses the VALIDATION set, not the test set.
 5. The RAG model is evaluated both on augmented test inputs (what it was
    trained on) and on raw test inputs.
 6. ROUGE is computed with a whitespace tokenizer and no stemmer
    (the default rouge_score tokenizer deletes Arabic letters).
 7. Results are stratified by source length (< / >= input budget).
 8. Optional preprocessing (Section 3.2 of the paper) is an explicit switch.
"""
import argparse
import collections
import gc
import inspect
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass, asdict

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------


@dataclass
class CFG:
    model_name: str = "Jezia/AraBART-finetuned-wiki-ar"
    dataset_name: str = "Abdelkareem/wikihow-arabic-summarization"
    text_col: str = "text"
    summary_col: str = "summary"
    encoder_name: str = "paraphrase-multilingual-MiniLM-L12-v2"

    seed: int = 42
    max_samples: int = 0            # 0 = all rows
    first_n: int = 0                # 0 = all rows; N = use only the first N rows (original order)
    out_dir: str = "runs/wikihow"

    # lengths
    train_max_input: int = 512
    train_max_target: int = 128
    infer_max_input: int = 512      # legacy: 1000
    infer_max_gen: int = 128        # legacy: 150

    # optimisation
    batch_size: int = 8
    grad_accum: int = 2
    lr: float = 3e-5
    epochs: int = 3
    weight_decay: float = 0.0
    optim: str = "adafactor"
    num_beams: int = 4
    gen_batch: int = 16

    # experiment
    ks: tuple = (0, 3)              # 0 = baseline (no retrieval); trained & validated
    test_ks: tuple = (0, 3)         # which of them are evaluated on the test set
    augment_mode: str = "per_part"  # "per_part" | "concat_truncate" (original)
    src_share: float = 0.5          # min share of the window kept for the source
    exclude_self: bool = True
    apply_preprocessing: bool = False
    legacy_char_cap: int = 4000     # only for concat_truncate
    retrieve_what: str = "article"  # "article" (full neighbour text) | "summary" (neighbour summaries only)
    length_penalty: float = 1.0     # >1 favours longer outputs (beam search)
    min_gen: int = 0                # min new tokens at inference (0 = off)
    no_repeat_ngram: int = 0        # 0 = off
    encoder_max_len: int = 0        # 0 = encoder default (128 for MiniLM); e.g. 256 to see more of the article
    encoder_prefix: str = ""        # e.g. "query: " for multilingual-e5
    retrieval_dropout: float = 0.0  # TRAIN only: drop each retrieved passage with this prob (robustness)
    snippet_tokens: int = 48        # for retrieve_what="pair": article tokens shown next to the neighbour's summary
    sim_threshold: float = 0.0      # keep only neighbours with cosine >= this (0 = keep all top-k)
    label_smoothing: float = 0.0    # e.g. 0.1
    warmup_ratio: float = 0.0       # e.g. 0.05
    load_best: bool = False         # keep the epoch with the lowest VALIDATION loss
    save_model: bool = True         # --no_save_model to save disk (sweeps)


# ----------------------------------------------------------------------------
# Pure helpers (no heavy dependencies -> unit-testable)
# ----------------------------------------------------------------------------

_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"
_NON_ARABIC = re.compile(r"[^ء-ي\s]")
_REPEAT = re.compile(r"(.)\1{2,}")


def preprocess(text):
    """Arabic normalisation (paper Sec. 3.2): diacritics/tatweel removal,
    alef/yaa unification, removal of non-Arabic characters and digits,
    collapsing letter repetitions and whitespace."""
    text = _DIACRITICS.sub("", text).replace(_TATWEEL, "")
    text = re.sub("[آأإ]", "ا", text)
    text = text.replace("ى", "ي")
    text = _NON_ARABIC.sub(" ", text)
    text = _REPEAT.sub(r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def tok_ws(text):
    return text.split()


def _ngrams(tokens, n):
    return collections.Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def _prf(overlap, n_pred, n_ref):
    if n_pred == 0 or n_ref == 0 or overlap == 0:
        return 0.0, 0.0, 0.0
    p, r = overlap / n_pred, overlap / n_ref
    return p, r, 2 * p * r / (p + r)


def rouge_n(pred, ref, n):
    """Equivalent to rouge_score (no stemming) on whitespace tokens.
    Returns (precision, recall, f, overlap, n_pred, n_ref)."""
    a, b = _ngrams(pred, n), _ngrams(ref, n)
    ov = sum((a & b).values())
    p, r, f = _prf(ov, sum(a.values()), sum(b.values()))
    return p, r, f, ov, sum(a.values()), sum(b.values())


def lcs_len(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def rouge_l(pred, ref):
    ov = lcs_len(pred, ref)
    return _prf(ov, len(pred), len(ref))[2]


def score_texts(preds, refs):
    """Mean per-example ROUGE-1/2/L F (x100) + corpus-level unigram TP/FP/FN."""
    n = max(1, len(preds))
    s1 = s2 = sl = 0.0
    tp = fp = fn = 0
    for p, r in zip(preds, refs):
        pt, rt = tok_ws(p), tok_ws(r)
        _, _, f1, ov, npd, nrf = rouge_n(pt, rt, 1)
        s1 += f1
        s2 += rouge_n(pt, rt, 2)[2]
        sl += rouge_l(pt, rt)
        tp += ov
        fp += npd - ov
        fn += nrf - ov
    return {"rouge1": 100 * s1 / n, "rouge2": 100 * s2 / n, "rougeL": 100 * sl / n,
            "unigram_TP": tp, "unigram_FP": fp, "unigram_FN": fn, "n": len(preds)}


def compose_body(src_ids, ret_ids_list, budget, sep_ids, src_share=0.5):
    """Fit source + retrieved passages into `budget` tokens (no special tokens).
    The source keeps at least `src_share` of the free window (or all of it if
    shorter); each retrieved passage gets an equal share of the rest; unused
    retrieved budget is given back to the source."""
    if not ret_ids_list:
        return list(src_ids[:budget])
    kk = len(ret_ids_list)
    avail = budget - len(sep_ids) * kk
    if avail <= 0:
        return list(src_ids[:budget])
    src_b = min(len(src_ids), int(avail * src_share))
    per = (avail - src_b) // kk
    used = sum(min(len(r), per) for r in ret_ids_list)
    src_b = min(len(src_ids), src_b + (avail - src_b - used))
    out = list(src_ids[:src_b])
    for r in ret_ids_list:
        out += list(sep_ids) + list(r[:per])
    return out[:budget]


def split_indices(n, seed, tr=0.70, va=0.15):
    rng = random.Random(seed)
    perm = list(range(n))
    rng.shuffle(perm)
    n_tr, n_va = int(tr * n), int(va * n)
    return perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]


def self_check():
    s = "هذا نص عربي"
    sc = score_texts([s], [s])
    assert abs(sc["rouge1"] - 100) < 1e-9 and abs(sc["rougeL"] - 100) < 1e-9, sc
    assert preprocess("أحمدــ 123 abc مرحباااا") == \
        "احمد مرحبا"


# ----------------------------------------------------------------------------
# Heavy parts
# ----------------------------------------------------------------------------

def set_seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_data(cfg):
    from datasets import load_dataset, concatenate_datasets
    name = cfg.dataset_name
    if os.path.exists(name):
        kind = {"csv": "csv", "json": "json", "jsonl": "json"}[name.rsplit(".", 1)[-1].lower()]
        ds = load_dataset(kind, data_files=name)
    else:
        ds = load_dataset(name)
    if hasattr(ds, "keys"):
        ds = concatenate_datasets([ds[k] for k in ds.keys()])
    texts, sums = [], []
    raw_t, raw_s = ds[cfg.text_col], ds[cfg.summary_col]
    fn = getattr(cfg, "first_n", None)
    if fn:
        raw_t, raw_s = raw_t[:fn], raw_s[:fn]
    print(f"rows read: {len(raw_t)}")
    for t, s in zip(raw_t, raw_s):
        if isinstance(t, str) and isinstance(s, str) and t.strip() and s.strip():
            texts.append(t.strip())
            sums.append(s.strip())
    sub = getattr(cfg, "subset_indices", None)
    if sub:  # exact sample from the paper: row ids in the ORIGINAL dataset order
        ids = json.load(open(sub))
        texts = [texts[i] for i in ids]
        sums = [sums[i] for i in ids]
    elif cfg.max_samples and cfg.max_samples < len(texts):
        keep = random.Random(cfg.seed).sample(range(len(texts)), cfg.max_samples)
        texts = [texts[i] for i in keep]
        sums = [sums[i] for i in keep]
    return texts, sums


def encode_all(cfg, texts_by_split, device):
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(cfg.encoder_name, device=device)
    if cfg.encoder_max_len > 0:
        enc.max_seq_length = cfg.encoder_max_len
    max_len = enc.max_seq_length
    out = {}
    for name, texts in texts_by_split.items():
        out[name] = enc.encode([cfg.encoder_prefix + t for t in texts], batch_size=64, convert_to_tensor=True,
                               normalize_embeddings=True, show_progress_bar=True)
    del enc
    gc.collect()
    return out, max_len


def search(Q, C, k, mask_self, chunk=1024):
    """Top-k cosine neighbours of Q in C (embeddings are L2-normalised)."""
    import torch
    idx, sims = [], []
    for s in range(0, Q.shape[0], chunk):
        sim = Q[s:s + chunk] @ C.T
        if mask_self:
            r = torch.arange(sim.shape[0], device=sim.device)
            sim[r, r + s] = float("-inf")
        v, i = sim.topk(k, dim=1)
        idx.append(i.cpu())
        sims.append(v.cpu())
    return torch.cat(idx).tolist(), torch.cat(sims).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--legacy", action="store_true")
    ap.add_argument("--ks", type=str, default=None, help="e.g. 0,3 or 0,1,3,5")
    ap.add_argument("--test_ks", type=str, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--preprocess", action="store_true")
    ap.add_argument("--no_test", action="store_true", help="skip test-set evaluation (for tuning on validation)")
    # --- other datasets (e.g. AHS) ---
    ap.add_argument("--dataset", type=str, default=None, help="HF dataset id, or path to .csv/.json/.jsonl")
    ap.add_argument("--text_col", type=str, default=None)
    ap.add_argument("--summary_col", type=str, default=None)
    ap.add_argument("--max_samples", type=int, default=None, help="e.g. 30000 for AHS")
    ap.add_argument("--first_n", type=int, default=None,
                    help="use the first N rows of the dataset (original order), e.g. 30000 for AHS")
    ap.add_argument("--subset_indices", type=str, default=None,
                    help="JSON list of row ids = the exact sample used in the paper (overrides --max_samples)")
    ap.add_argument("--max_target", type=int, default=None, help="train target length (headlines: 32-64)")
    ap.add_argument("--max_gen", type=int, default=None, help="generation max length at inference")
    ap.add_argument("--train_max_input", type=int, default=None)
    ap.add_argument("--infer_max_input", type=int, default=None)
    ap.add_argument("--src_share", type=float, default=None, help="min share of window kept for the source (0-1)")
    ap.add_argument("--retrieve_what", type=str, default=None, choices=["article", "summary", "pair"])
    ap.add_argument("--length_penalty", type=float, default=None)
    ap.add_argument("--min_gen", type=int, default=None)
    ap.add_argument("--no_repeat_ngram", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--grad_accum", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--encoder_name", type=str, default=None,
                    help="e.g. intfloat/multilingual-e5-base (use --encoder_prefix 'query: '), sentence-transformers/LaBSE")
    ap.add_argument("--encoder_max_len", type=int, default=None)
    ap.add_argument("--encoder_prefix", type=str, default=None)
    ap.add_argument("--retrieval_dropout", type=float, default=None)
    ap.add_argument("--snippet_tokens", type=int, default=None)
    ap.add_argument("--sim_threshold", type=float, default=None)
    ap.add_argument("--label_smoothing", type=float, default=None)
    ap.add_argument("--warmup_ratio", type=float, default=None)
    ap.add_argument("--load_best", action="store_true")
    ap.add_argument("--val_only", action="store_true", help="skip the test set (use for model selection)")
    ap.add_argument("--no_save_model", action="store_true")
    ap.add_argument("--sweep", action="store_true",
                    help="select the RAG setting on VALIDATION, then evaluate on test with several seeds")
    ap.add_argument("--sweep_seeds", type=str, default="42,1,2")
    ap.add_argument("--lr", type=float, default=None)
    args, _unknown = ap.parse_known_args()  # ignores Colab/Jupyter "-f kernel.json"

    if args.sweep:
        return sweep(sys.argv[1:], args)

    cfg = CFG()
    if args.smoke or os.environ.get("SMOKE") == "1":
        cfg.max_samples, cfg.epochs, cfg.num_beams = 400, 1, 2
        cfg.out_dir = "runs/smoke"
    if args.legacy:
        cfg.augment_mode, cfg.exclude_self = "concat_truncate", False
        cfg.infer_max_input, cfg.infer_max_gen = 1000, 150
        cfg.out_dir = "runs/legacy"
    if args.ks:
        cfg.ks = tuple(int(x) for x in args.ks.split(","))
        cfg.test_ks = cfg.ks if not args.test_ks else cfg.test_ks
    if args.test_ks:
        cfg.test_ks = tuple(int(x) for x in args.test_ks.split(","))
    if args.no_test:
        cfg.test_ks = ()
    if args.seed is not None:
        cfg.seed = args.seed
    if args.out:
        cfg.out_dir = args.out
    if args.preprocess:
        cfg.apply_preprocessing = True
    if args.dataset:
        cfg.dataset_name = args.dataset
    if args.text_col:
        cfg.text_col = args.text_col
    if args.summary_col:
        cfg.summary_col = args.summary_col
    if args.max_samples is not None:
        cfg.max_samples = args.max_samples
    if args.max_target:
        cfg.train_max_target = args.max_target
    if args.max_gen:
        cfg.infer_max_gen = args.max_gen
    for a in ("train_max_input", "infer_max_input", "src_share", "retrieve_what", "length_penalty",
              "min_gen", "no_repeat_ngram", "encoder_name", "encoder_max_len", "encoder_prefix",
              "retrieval_dropout", "snippet_tokens", "sim_threshold", "label_smoothing", "warmup_ratio", "batch_size", "grad_accum", "epochs", "lr"):
        if getattr(args, a) is not None:
            setattr(cfg, a, getattr(args, a))
    if args.load_best:
        cfg.load_best = True
    if args.val_only:
        cfg.test_ks = ()
    if args.no_save_model:
        cfg.save_model = False
    cfg.subset_indices = args.subset_indices
    if args.first_n is not None:
        cfg.first_n = args.first_n
    os.makedirs(cfg.out_dir, exist_ok=True)

    self_check()

    import numpy as np
    import torch
    import transformers
    from datasets import Dataset
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_gpu = torch.cuda.device_count()
    print(f"device={device} n_gpu={n_gpu}")
    set_seed(cfg.seed)

    # ---- data & split --------------------------------------------------
    texts, sums = load_data(cfg)
    if cfg.apply_preprocessing:
        texts = [preprocess(t) for t in texts]
        sums = [preprocess(s) for s in sums]
    n = len(texts)
    i_tr, i_va, i_te = split_indices(n, cfg.seed)
    json.dump({"train": i_tr, "val": i_va, "test": i_te},
              open(os.path.join(cfg.out_dir, "split_indices.json"), "w"))
    S = {}
    for name, ix in (("train", i_tr), ("val", i_va), ("test", i_te)):
        S[name] = {"src": [texts[i] for i in ix], "ref": [sums[i] for i in ix]}
    print({k: len(v["src"]) for k, v in S.items()})

    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    # newer transformers versions dropped build_inputs_with_special_tokens for some
    # tokenizers (e.g. BarthezTokenizer): infer prefix/suffix specials empirically.
    probe = tok("\u0627", add_special_tokens=False)["input_ids"]
    full = tok("\u0627")["input_ids"]
    pos = next(i for i in range(len(full) - len(probe) + 1) if full[i:i + len(probe)] == probe)
    sp_pre, sp_suf = full[:pos], full[pos + len(probe):]
    n_special = len(sp_pre) + len(sp_suf)
    print("special tokens prefix/suffix:", sp_pre, sp_suf)
    sep_ids = tok("\n", add_special_tokens=False)["input_ids"][:1] or [tok.sep_token_id]
    for name in S:
        S[name]["ids"] = tok(S[name]["src"], add_special_tokens=False)["input_ids"]
        S[name]["ref_ids"] = tok(S[name]["ref"], add_special_tokens=False)["input_ids"]
        S[name]["lab"] = tok(text_target=S[name]["ref"], max_length=cfg.train_max_target,
                             truncation=True)["input_ids"]

    # ---- length statistics (Table 2) --------------------------------------
    def stats(xs):
        a = np.array(xs)
        return {"mean": float(a.mean()), "median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
                "max": int(a.max())}
    budget_tr = cfg.train_max_input - n_special
    budget_inf = cfg.infer_max_input - n_special
    length_stats = {
        "source_tokens": stats([len(x) for x in S["train"]["ids"]]),
        "summary_tokens": stats([len(x) for x in S["train"]["lab"]]),
        "frac_train_sources_over_budget": float(np.mean([len(x) > budget_tr for x in S["train"]["ids"]])),
        "source_words": stats([len(t.split()) for t in S["train"]["src"]]),
        "summary_words": stats([len(t.split()) for t in S["train"]["ref"]]),
    }
    print("lengths:", json.dumps(length_stats, indent=1))

    # ---- retrieval ----------------------------------------------------------
    kmax = max(cfg.ks)
    nbrs, sims, dup = {}, {}, {}
    enc_max_len = None
    if kmax > 0:
        emb, enc_max_len = encode_all(cfg, {k: v["src"] for k, v in S.items()}, device)
        for name in ("train", "val", "test"):
            mask = cfg.exclude_self and name == "train"
            nbrs[name], sims[name] = search(emb[name], emb["train"], kmax, mask)
        _, top1 = search(emb["test"], emb["train"], 1, False)
        t1 = np.array([x[0] for x in top1])
        dup = {"test_top1_sim_mean": float(t1.mean()), "test_top1_ge_0.95": float((t1 >= 0.95).mean()),
               "test_top1_ge_0.99": float((t1 >= 0.99).mean())}
        del emb
        gc.collect()
        torch.cuda.empty_cache()
        print("near-duplicates:", dup, "| encoder max_seq_length:", enc_max_len)

    def build(split, k, max_len):
        """token-id inputs (with special tokens) for a split."""
        budget = max_len - n_special
        out = []
        rng = random.Random(cfg.seed + 7)

        def passage(m):
            if cfg.retrieve_what == "summary":
                return S["train"]["ref_ids"][m]
            if cfg.retrieve_what == "pair":      # neighbour headline + start of its article
                return S["train"]["ref_ids"][m] + list(sep_ids) + S["train"]["ids"][m][:cfg.snippet_tokens]
            return S["train"]["ids"][m]
        for j, ids in enumerate(S[split]["ids"]):
            if k == 0:
                body = ids[:budget]
            else:
                nb = [m for m, sv in zip(nbrs[split][j][:k], sims[split][j][:k]) if sv >= cfg.sim_threshold]
                if cfg.augment_mode == "concat_truncate":
                    txt = "\n\n".join([S[split]["src"][j]] + [S["train"]["src"][m] for m in nb])
                    body = tok(txt[:cfg.legacy_char_cap], add_special_tokens=False)["input_ids"][:budget]
                else:
                    if split == "train" and cfg.retrieval_dropout > 0:
                        nb = [m for m in nb if rng.random() >= cfg.retrieval_dropout]
                    body = compose_body(ids, [passage(m) for m in nb], budget, sep_ids, cfg.src_share)
            out.append(sp_pre + body + sp_suf)
        return out

    # ---- generation ------------------------------------------------------
    def generate(model, inputs):
        model.eval()
        model.config.use_cache = True
        order = sorted(range(len(inputs)), key=lambda i: len(inputs[i]))
        preds = [None] * len(inputs)
        for s in range(0, len(order), cfg.gen_batch):
            ix = order[s:s + cfg.gen_batch]
            batch = tok.pad({"input_ids": [inputs[i] for i in ix]}, return_tensors="pt").to(model.device)
            with torch.no_grad(), torch.autocast(device_type="cuda", enabled=(device == "cuda")):
                kw_gen = dict(num_beams=cfg.num_beams, max_length=cfg.infer_max_gen, early_stopping=True,
                              length_penalty=cfg.length_penalty)
                if cfg.min_gen > 0:
                    kw_gen["min_new_tokens"] = cfg.min_gen
                if cfg.no_repeat_ngram > 0:
                    kw_gen["no_repeat_ngram_size"] = cfg.no_repeat_ngram
                gen = model.generate(**batch, **kw_gen)
            for i, t in zip(ix, tok.batch_decode(gen, skip_special_tokens=True)):
                preds[i] = t.strip()
        return preds

    def evaluate(model, split, k, aug_inputs, tag, save=True):
        preds = generate(model, aug_inputs)
        refs = S[split]["ref"]
        res = score_texts(preds, refs)
        long_ix = [i for i, x in enumerate(S[split]["ids"]) if len(x) >= budget_inf]
        short_ix = [i for i, x in enumerate(S[split]["ids"]) if len(x) < budget_inf]
        for nm, ix in (("short_src", short_ix), ("long_src", long_ix)):
            r = score_texts([preds[i] for i in ix], [refs[i] for i in ix]) if ix else {}
            res[nm] = {a: r.get(a) for a in ("n", "rouge1", "rouge2", "rougeL")}
        if save:
            with open(os.path.join(cfg.out_dir, f"pred_{split}_{tag}.jsonl"), "w", encoding="utf-8") as f:
                for i, (p, r) in enumerate(zip(preds, refs)):
                    rec = {"pred": p, "ref": r}
                    if k > 0 and split in sims:           # similarity of the best retrieved neighbour
                        rec["sim1"] = float(sims[split][i][0])
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{tag}] R1={res['rouge1']:.2f} R2={res['rouge2']:.2f} RL={res['rougeL']:.2f}")
        return res

    # ---- experiments --------------------------------------------------------
    results = {
        "config": asdict(cfg),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "split_sizes": {k: len(v["src"]) for k, v in S.items()},
        "length_stats": length_stats, "encoder_max_seq_length": enc_max_len, "near_duplicates": dup,
        "n_gpu": n_gpu, "effective_batch": cfg.batch_size * cfg.grad_accum * max(1, n_gpu),
        "runs": {},
    }

    def dump():
        json.dump(results, open(os.path.join(cfg.out_dir, "results.json"), "w"), indent=2, ensure_ascii=False)

    for k in cfg.ks:
        t0 = time.time()
        print(f"\n===== k={k} ({'baseline' if k == 0 else 'Dense-RAG'}) =====")
        set_seed(cfg.seed)
        model = AutoModelForSeq2SeqLM.from_pretrained(cfg.model_name)
        model.config.use_cache = False

        def mk(split, max_len):
            return Dataset.from_dict({"input_ids": build(split, k, max_len),
                                      "labels": S[split]["lab"]})
        tr_ds = mk("train", cfg.train_max_input)
        va_ds = mk("val", cfg.train_max_input)
        collator = DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100)

        kw = dict(output_dir=os.path.join(cfg.out_dir, f"ckpt_k{k}"),
                  per_device_train_batch_size=cfg.batch_size, per_device_eval_batch_size=cfg.batch_size,
                  gradient_accumulation_steps=cfg.grad_accum, learning_rate=cfg.lr,
                  num_train_epochs=cfg.epochs, weight_decay=cfg.weight_decay, optim=cfg.optim,
                  fp16=(device == "cuda"), gradient_checkpointing=True, save_strategy="no",
                  logging_steps=100, report_to="none", seed=cfg.seed,
                  label_smoothing_factor=cfg.label_smoothing)
        params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
        kw["eval_strategy" if "eval_strategy" in params else "evaluation_strategy"] = "epoch"
        if cfg.warmup_ratio > 0 and "warmup_ratio" in params:
            kw["warmup_ratio"] = cfg.warmup_ratio
        if cfg.load_best:       # best epoch by VALIDATION loss (never the test set)
            kw.update(save_strategy="epoch", save_total_limit=1, load_best_model_at_end=True,
                      metric_for_best_model="eval_loss", greater_is_better=False)
        targs = Seq2SeqTrainingArguments(**kw)
        tk = "processing_class" if "processing_class" in inspect.signature(Seq2SeqTrainer.__init__).parameters \
            else "tokenizer"
        trainer = Seq2SeqTrainer(model=model, args=targs, train_dataset=tr_ds, eval_dataset=va_ds,
                                 data_collator=collator, **{tk: tok})
        trainer.train()
        if cfg.save_model:
            model.save_pretrained(os.path.join(cfg.out_dir, f"model_k{k}"))

        rec = {"train_minutes": (time.time() - t0) / 60}
        va_in = build("val", k, cfg.infer_max_input)
        rec["val"] = evaluate(model, "val", k, va_in, f"val_k{k}")
        if k in cfg.test_ks:
            rec["test_augmented"] = evaluate(model, "test", k, build("test", k, cfg.infer_max_input),
                                             f"test_k{k}_aug")
            if k > 0:
                rec["test_raw"] = evaluate(model, "test", 0, build("test", 0, cfg.infer_max_input),
                                           f"test_k{k}_raw")
        results["runs"][f"k={k}"] = rec
        dump()
        del trainer, model, tr_ds, va_ds
        gc.collect()
        torch.cuda.empty_cache()

    # best k by validation ROUGE-L
    best = max(results["runs"], key=lambda r: results["runs"][r]["val"]["rougeL"])
    results["best_k_by_val_rougeL"] = best
    dump()
    print("\nbest k on validation (ROUGE-L):", best)
    print("results ->", os.path.join(cfg.out_dir, "results.json"))


# ----------------------------------------------------------------------------
# Sweep: model selection on VALIDATION, then test with several seeds
# ----------------------------------------------------------------------------

SWEEP_CANDIDATES = {
    "sum_k1": ["--ks", "1", "--retrieve_what", "summary"],
    "sum_k3": ["--ks", "3", "--retrieve_what", "summary"],
    "sum_k5": ["--ks", "5", "--retrieve_what", "summary"],
    "art_k3": ["--ks", "3", "--retrieve_what", "article"],
}


def _strip_args(argv, with_value, flags):
    out, i = [], 0
    while i < len(argv):
        if argv[i] in flags:
            i += 1
        elif argv[i] in with_value:
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def sweep(argv, args):
    """Stage 1: baseline + every candidate, VALIDATION only (test never touched).
    Stage 2: baseline and the best candidate with several seeds on the test set."""
    import statistics as st
    root = os.path.join(args.out or "runs/sweep", "")
    base = _strip_args(argv, {"--out", "--sweep_seeds", "--ks", "--test_ks", "--seed",
                              "--retrieve_what", "-f"}, {"--sweep", "--val_only", "--no_save_model"})
    base += ["--no_save_model"]
    seeds = [int(x) for x in args.sweep_seeds.split(",")]

    def run(name, extra, seed, val_only):
        out = os.path.join(root, name)
        res = os.path.join(out, "results.json")
        if not os.path.exists(res):                  # resume: finished runs are skipped
            sys.argv = ["x"] + base + extra + ["--seed", str(seed), "--out", out] + (["--val_only"] if val_only else [])
            print(">>", " ".join(sys.argv[1:]), flush=True)
            main()
        return next(iter(json.load(open(res))["runs"].values()))

    val = {"baseline": run("stage1_baseline", ["--ks", "0"], seeds[0], True)["val"]["rougeL"]}
    for n, a in SWEEP_CANDIDATES.items():
        val[n] = run("stage1_" + n, a, seeds[0], True)["val"]["rougeL"]
    best = max(SWEEP_CANDIDATES, key=lambda n: val[n])
    print("\nvalidation ROUGE-L:", json.dumps(val, indent=1), "\nbest RAG candidate:", best)

    rows = {"baseline": [], best: []}
    for sd in seeds:
        rows["baseline"].append(run(f"stage2_baseline_s{sd}", ["--ks", "0"], sd, False)["test_augmented"])
        rows[best].append(run(f"stage2_{best}_s{sd}", SWEEP_CANDIDATES[best], sd, False)["test_augmented"])
    final = {"validation_rougeL": val, "best_candidate": best, "seeds": seeds, "test": {}}
    for name, lst in rows.items():
        final["test"][name] = {m: {"mean": st.mean(x[m] for x in lst),
                                   "std": st.pstdev(x[m] for x in lst) if len(lst) > 1 else 0.0}
                               for m in ("rouge1", "rouge2", "rougeL")}
    os.makedirs(root, exist_ok=True)
    json.dump(final, open(os.path.join(root, "final_summary.json"), "w"), indent=2)
    print("\nTEST (mean +- std over seeds %s)" % seeds)
    for name, d in final["test"].items():
        print("%-10s" % name, "  ".join("%s %.2f+-%.2f" % (m, v["mean"], v["std"]) for m, v in d.items()))
    return final


if __name__ == "__main__":
    main()
