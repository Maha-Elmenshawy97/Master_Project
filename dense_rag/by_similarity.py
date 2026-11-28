# -*- coding: utf-8 -*-
"""Where does RAG help? ROUGE-1/L of baseline vs RAG, split by similarity of the best retrieved neighbour.
usage: python by_similarity.py baseline_pred.jsonl rag_pred.jsonl      (rag file must contain "sim1")
Quantile bins are used so every bin has the same number of examples (works for any encoder)."""
import sys, json
from paired_bootstrap import per_example

base, rag = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(rag, encoding="utf-8")]
assert "sim1" in rows[0], "rag file has no sim1: re-run with the latest dense_rag_wikihow.py"
sim = [r["sim1"] for r in rows]
order = sorted(range(len(sim)), key=lambda i: sim[i]); n = len(order); nb = 5
for m in ("rouge1", "rougeL"):
    a, b = per_example(base, m), per_example(rag, m)
    print(m)
    for q in range(nb):
        ix = order[q*n//nb:(q+1)*n//nb]
        ma, mb = 100*sum(a[i] for i in ix)/len(ix), 100*sum(b[i] for i in ix)/len(ix)
        print("  sim %.3f-%.3f  n=%d  baseline %.2f   RAG %.2f   diff %+.2f" %
              (sim[ix[0]], sim[ix[-1]], len(ix), ma, mb, mb-ma))
