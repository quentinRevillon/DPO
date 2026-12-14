# Usage: python check_judges.py   (runs on CPU, about 10 minutes)
# CPU check of the held-out judges: accuracy on 300 IMDb test reviews, and agreement with the
# training judge on short texts (prefix + ending), as they will be used.
import sys, json, numpy as np, torch
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else ".")
import dpo
from datasets import load_dataset
ds = load_dataset("stanfordnlp/imdb")["test"].shuffle(seed=0).select(range(300))
texts, labels = [t[:1500] for t in ds["text"]], np.array(ds["label"])
short = [" ".join(t.split()[:40]) for t in texts]  # ~ the length of an evaluated review
cpu = torch.device("cpu")
ref = dpo.Judge(dev=cpu, batch_size=32).scores(short) > 0
for name in [dpo.JUDGE] + dpo.HELDOUT_JUDGES:
    j = dpo.Judge(name, dev=cpu, batch_size=32)
    acc = ((j.scores(texts) > 0) == labels).mean()
    agree = ((j.scores(short) > 0) == ref).mean()
    print(f"{name}: pos={j.pos} neg={j.neg} accuracy(full reviews)={acc:.3f} agreement with siebert(short)={agree:.3f}")
