# -*- coding: utf-8 -*-
"""Is model B better than model A on the SAME test examples?  Paired bootstrap on saved predictions.
usage: python paired_bootstrap.py A.jsonl B.jsonl [n_boot=10000]
(A = baseline, B = RAG; both must come from the same split/seed so the rows are aligned)"""
import sys, json, re, random, collections

def toks(t): return t.split()   # same whitespace tokens as the paper's ROUGE
def ng(t, n): return collections.Counter(tuple(t[i:i+n]) for i in range(len(t)-n+1))
def f1(ov, p, r):
    if not ov or not p or not r: return 0.0
    a, b = ov/p, ov/r; return 2*a*b/(a+b)
def lcs(a, b):
    prev = [0]*(len(b)+1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j-1]+1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]
def per_example(path, metric):
    out = []
    for l in open(path, encoding="utf-8"):
        r = json.loads(l); p, g = toks(r["pred"]), toks(r["ref"])
        if metric == "rougeL": out.append(f1(lcs(p, g), len(p), len(g)))
        else:
            n = 1 if metric == "rouge1" else 2
            a, b = ng(p, n), ng(g, n); out.append(f1(sum((a & b).values()), sum(a.values()), sum(b.values())))
    return out

if __name__ == "__main__":
    A, B = sys.argv[1], sys.argv[2]; nb = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
    rng = random.Random(0)
    for m in ("rouge1", "rouge2", "rougeL"):
        a, b = per_example(A, m), per_example(B, m); assert len(a) == len(b)
        d = [y - x for x, y in zip(a, b)]; n = len(d)
        boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n * 100 for _ in range(nb))
        lo, hi = boots[int(0.025*nb)], boots[int(0.975*nb)]
        print("%-7s B-A = %+.2f   95%% CI [%+.2f, %+.2f]   %s" % (m, 100*sum(d)/n, lo, hi,
              "significant" if lo > 0 or hi < 0 else "NOT significant"))
