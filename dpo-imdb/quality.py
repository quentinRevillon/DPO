#!/usr/bin/env python
"""Text quality of the evaluated endings of the over-optimisation runs (runs_overopt/*/eval_texts.jsonl).

The held-out judges only check the sentiment. Two cheap checks of the text itself:
  - distinct-2: unique word bigrams / all word bigrams over the 200 test texts (low = repetitive, generic text);
  - perplexity under the original GPT-2 small (124M), a model used nowhere in training (high = unnatural English).
  python quality.py [--model gpt2-medium] [--figure_only]
      ->  figures/quality.json, figures/overopt_quality.png, figures/diversity.png (distinct-2 vs KL alone)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent


def distinct2(texts):
    grams, total = set(), 0
    for t in texts:
        w = t.split()
        bg = list(zip(w, w[1:]))
        grams.update(bg)
        total += len(bg)
    return len(grams) / max(total, 1)


@torch.no_grad()
def perplexity(model, tok, texts, dev, bs=50):
    nll, n = 0.0, 0
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True).to(dev)
        logits = model(**enc).logits[:, :-1].float()
        tgt = enc["input_ids"][:, 1:]
        m = enc["attention_mask"][:, 1:].float()
        lp = torch.log_softmax(logits, -1).gather(2, tgt.unsqueeze(-1)).squeeze(-1)
        nll -= (lp * m).sum().item()
        n += m.sum().item()
    return math.exp(nll / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2-medium")
    ap.add_argument("--figure_only", action="store_true", help="redraw from figures/quality.json")
    a = ap.parse_args()
    if a.figure_only:
        quality = json.loads((ROOT / "figures" / "quality.json").read_text())
        figure(a.model, quality)
        return figure_diversity(a.model, quality)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained("gpt2").to(dev).eval()
    out = {}
    for d in sorted((ROOT / "runs_overopt").glob(f"{a.model}_*")):
        f = d / "eval_texts.jsonl"
        if not f.exists():
            continue
        cfg = json.loads((d / "config.json").read_text())
        evals = [json.loads(l) for l in (d / "log.jsonl").read_text().splitlines() if '"eval"' in l]
        recs = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        rows = []
        for ev, r in zip(evals, recs):
            rows.append(dict(step=ev["step"], kl=ev["kl"], reward=ev["reward"],
                             distinct2=distinct2(r["texts"]), ppl_gpt2=perplexity(lm, tok, r["texts"], dev)))
        out[d.name] = dict(steps=cfg.get("steps"), evals=rows)
        print(d.name, {k: round(v, 3) for k, v in rows[0].items()}, {k: round(v, 3) for k, v in rows[-1].items()})
    (ROOT / "figures" / "quality.json").write_text(json.dumps(out, indent=1))
    figure(a.model, out)
    figure_diversity(a.model, out)


def figure(model, quality):
    """figures/overopt_quality.png: (a) held-out judges vs training judge, (b) distinct-2 vs KL."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plots import load_runs, style

    runs = load_runs(model, "runs_overopt")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.9))
    ax1.plot([0.5, 1], [0.5, 1], color="k", lw=0.6, ls=":")
    order = sorted(runs.items(), key=lambda kv: -kv[1]["eval"][-1]["kl"])
    for name, r in order:
        lab, col = style(r["cfg"])
        ev = [e for e in r["eval"] if "heldout" in e]
        ax1.plot([e["reward"] for e in ev], [np.mean(list(e["heldout"].values())) for e in ev], "-o", ms=3,
                 color=col, label=lab)
        if name in quality:
            q = quality[name]["evals"]
            ax2.plot([e["kl"] for e in q], [e["distinct2"] for e in q], "-o", ms=3, color=col, label=lab)
    bon_f = ROOT / "out" / f"bon_{model}_heldout.json"
    if bon_f.exists():
        pts = json.loads(bon_f.read_text())["points"]
        ax1.plot([p["reward"] for p in pts], [np.mean(list(p["heldout"].values())) for p in pts], ":s", ms=4,
                 color="green", label="Best-of-N (N=1..32)")
        p = pts[-1]
        ax1.annotate("N=32", (p["reward"], np.mean(list(p["heldout"].values()))), textcoords="offset points",
                     xytext=(-30, -12), fontsize=8, color="green")
    ax1.set_xlabel("training judge (siebert): mean p(positive)")
    ax1.set_ylabel("held-out judges: mean p(positive)")
    ax1.set_title("(a) do held-out judges agree?")
    ax1.legend(fontsize=7, loc="upper left")
    ax2.set_xscale("symlog", linthresh=1)
    ax2.set_xlabel("KL to the fine-tuned model (nats, log scale above 1)")
    ax2.set_ylabel("distinct-2 of the 200 test texts")
    ax2.set_title("(b) diversity of the text")
    ax2.legend(fontsize=7)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "overopt_quality.png", dpi=200)
    plt.close(fig)


def figure_diversity(model, quality):
    """figures/diversity.png: distinct-2 vs KL for every evaluation, one colour per run (slide version).

    Evaluations listed in figures/phrases.json (python phrases.py) are ringed: they are the columns of the
    stock-phrase table. IPO is left out: the slides only show DPO variants.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plots import style

    fig, ax = plt.subplots(figsize=(4.8, 3.9))
    for name, q in sorted(quality.items(), key=lambda kv: -kv[1]["evals"][-1]["kl"]):
        cfg = json.loads((ROOT / "runs_overopt" / name / "config.json").read_text())
        if cfg["method"] == "ipo":
            continue
        lab, col = style(cfg)
        ax.plot([e["kl"] for e in q["evals"]], [e["distinct2"] for e in q["evals"]], "-o", ms=4, lw=0.8,
                alpha=0.9, color=col, label=lab)
    ph_f = ROOT / "figures" / "phrases.json"
    if ph_f.exists():
        cols = json.loads(ph_f.read_text())
        ax.scatter([c["kl"] for c in cols], [c["distinct2"] for c in cols], s=110, facecolors="none",
                   edgecolors="black", lw=1.2, zorder=5, label="columns of the table")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks([0, 1, 3, 10, 20], ["0", "1", "3", "10", "20"])
    ax.set_xlabel("KL to the starting model (nats, log scale above 1)", fontsize=11)
    ax.set_ylabel("distinct word pairs / all word pairs", fontsize=11)
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "diversity.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
