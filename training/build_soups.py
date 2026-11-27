"""Build model soups from the AWS-screen ranking: top-K non-RGB candidates -> checkpoints/final/soupK.pt, exported to candidates/soupK."""
import csv, subprocess, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
ranking = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results/aws_screen/RANKING.tsv")
rows = list(csv.DictReader(open(ranking), delimiter="\t"))
def ckpt(name):
    if name.startswith("f_"): return ROOT / "checkpoints/final" / (name[2:] + ".pt")
    return {"r11_1m": ROOT / "checkpoints/pool/r11_1m.pt"}.get(name)
pool = []
for r in rows:
    p = ckpt(r["candidate"])
    if p and p.exists() and not any(k.startswith("rgb.") for k in torch.load(p, map_location="cpu", weights_only=True)["policy"]):
        pool.append(p)
made = []
for k in (3, 5, 8):
    if len(pool) >= k:
        out = ROOT / f"checkpoints/final/soup{k}.pt"
        subprocess.run([sys.executable, str(ROOT / "training/soup.py"), str(out), *map(str, pool[:k])], check=True)
        subprocess.run([sys.executable, str(ROOT / "training/export.py"), str(out), str(ROOT / f"candidates/soup{k}"), "--temperature", "0.8"], check=True, capture_output=True)
        made.append(f"soup{k}")
print(",".join(made))
