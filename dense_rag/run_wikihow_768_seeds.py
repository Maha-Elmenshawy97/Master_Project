"""WikiHow, 768-token window, seeds 1 and 2: baseline and Dense-RAG (B configuration).
Usage on Kaggle (cell):  !python run_wikihow_768_seeds.py            # all four runs
                         !python run_wikihow_768_seeds.py 1          # only seed 1
Each run takes about 165 minutes on 2 GPUs. A run is skipped if runs/<name>/results.json exists.
Each run saves a ~1.5 GB model: copy results.json and pred_*.jsonl, then delete model_k* folders if disk runs low."""
import os, subprocess, sys, json

SCRIPT = "dense_rag.py"   # use "dense_rag_wikihow.py" if that is the file name on your Kaggle session
DATA = "/kaggle/input/datasets/fadyelkbeer/arabic-text-summarization-30-000/wikiHow.csv"

def recipe(seed):
    return ["--label_smoothing", "0.1", "--warmup_ratio", "0.05", "--load_best", "--epochs", "5",
            "--train_max_input", "768", "--infer_max_input", "768", "--seed", str(seed)]
B = ["--ks", "3", "--retrieve_what", "summary", "--sim_threshold", "0.94",
     "--encoder_name", "intfloat/multilingual-e5-base", "--encoder_prefix", "query: ", "--encoder_max_len", "512"]

seeds = [int(a) for a in sys.argv[1:]] or [1, 2]
runs = []
for s in seeds:
    runs.append((f"wikihow_base768_s{s}", ["--ks", "0"] + recipe(s)))
    runs.append((f"wikihow_B_s{s}", B + recipe(s)))

for name, args in runs:
    if os.path.exists(f"runs/{name}/results.json"):
        print(f"[skip] {name} already done"); continue
    cmd = [sys.executable, SCRIPT, "--dataset", DATA, "--out", f"runs/{name}"] + args
    print("[run]", " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    print(f"[done] {name} exit={r.returncode}", flush=True)
    if r.returncode != 0:
        print("stopping: fix the error above, then rerun this file"); break

print("\nSummary (val RougeL / test_augmented R1 R2 RL):")
for name, _ in runs:
    p = f"runs/{name}/results.json"
    if os.path.exists(p):
        d = json.load(open(p))
        for k, r in d["runs"].items():
            t = r["test_augmented"]
            print(f"{name:22s} {k}  valRL={r['val']['rougeL']:.2f}  test {t['rouge1']:.2f} {t['rouge2']:.2f} {t['rougeL']:.2f}")
