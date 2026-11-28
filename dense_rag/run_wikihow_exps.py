"""Runs the WikiHow retrieval experiments one after another (seed 42).
Usage on Kaggle (cell):  !python run_wikihow_exps.py            # all three
                         !python run_wikihow_exps.py A          # only experiment A
Each run is skipped if runs/<name>/results.json already exists."""
import os, subprocess, sys

SCRIPT = "dense_rag.py"          # the main script, in the same folder
DATA = "/kaggle/input/datasets/fadyelkbeer/arabic-text-summarization-30-000/wikiHow.csv"  # change if your path differs

RECIPE = ["--label_smoothing", "0.1", "--warmup_ratio", "0.05", "--load_best", "--epochs", "5", "--seed", "42"]
E5 = ["--encoder_name", "intfloat/multilingual-e5-base", "--encoder_prefix", "query: ",
      "--retrieve_what", "summary"]
WIDE = ["--train_max_input", "768", "--infer_max_input", "768", "--batch_size", "4", "--grad_accum", "4"]

RUNS = {
    # A: retrieval change only (compare with wikihow_base_s42, window 512)
    "A": ("wikihow_A_s42", ["--ks", "3", "--sim_threshold", "0.94", "--encoder_max_len", "512"] + E5 + RECIPE),
    # B: A + wider window 768 (compare with BASE768)
    "B": ("wikihow_B_s42", ["--ks", "3", "--sim_threshold", "0.94", "--encoder_max_len", "512"] + E5 + WIDE + RECIPE),
    # BASE768: baseline with the same wide window
    "BASE768": ("wikihow_base768_s42", ["--ks", "0"] + WIDE + RECIPE),
}

want = sys.argv[1:] or ["A", "B", "BASE768"]
for key in want:
    name, args = RUNS[key]
    if os.path.exists(f"runs/{name}/results.json"):
        print(f"[skip] {name} already done"); continue
    cmd = [sys.executable, SCRIPT, "--dataset", DATA, "--out", f"runs/{name}"] + args
    print("[run]", " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    print(f"[done] {name} exit={r.returncode}", flush=True)
    if r.returncode != 0:
        print("stopping: fix the error above, then rerun this file"); break

print("\nSummary (val RougeL / test_augmented R1 R2 RL):")
import json
for key, (name, _) in RUNS.items():
    p = f"runs/{name}/results.json"
    if os.path.exists(p):
        d = json.load(open(p))
        for k, r in d["runs"].items():
            t = r["test_augmented"]
            print(f"{name:22s} {k}  valRL={r['val']['rougeL']:.2f}  test {t['rouge1']:.2f} {t['rouge2']:.2f} {t['rougeL']:.2f}")
