#!/usr/bin/env python
"""Extra figures for the slides, from the same logs as plots.py.

  python slides_figs.py
Writes figures/exp1_paper.png (paper's methods only), figures/drift_dpo.png (DPO only)
figures/losses.png (DPO vs IPO) and figures/heldout.png.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plots import FIG, ROOT, load_runs, noise_tag, style

MODEL = "gpt2-medium"


def main():
    runs = load_runs(MODEL)
    clean = {k: r for k, r in runs.items() if noise_tag(r["cfg"]) == "clean"}
    bon = json.loads((ROOT / "out" / f"bon_{MODEL}.json").read_text())["points"]

    # Exp. 1 with the paper's methods only (IPO and DPO without weight come later in the talk)
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    seen = set()
    for name, r in sorted(clean.items()):
        if r["cfg"]["method"] in ("ipo", "dpo_unweighted"):
            continue
        lab, col = style(r["cfg"])
        ax.plot([e["kl"] for e in r["eval"]], [e["reward"] for e in r["eval"]], "-o", color=col, ms=3, lw=1,
                alpha=0.85, label=None if lab in seen else lab)
        seen.add(lab)
    ax.plot([p["kl"] for p in bon], [p["reward"] for p in bon], ":s", color="green", ms=4,
            label="Best-of-N, N=1..32 (no training)")
    ax.set_xlabel(r"distance from the fine-tuned model: KL($\pi_\theta \| \pi_{ref}$), nats")
    ax.set_ylabel("mean p(positive)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "exp1_paper.png", dpi=200)
    plt.close(fig)

    # DPO only: KL during the epoch, three betas (three seeds at beta = 0.1)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    seen = set()
    for name, r in sorted(clean.items(), key=lambda kv: kv[1]["cfg"]["beta"]):
        if r["cfg"]["method"] not in ("dpo", "dpo_unweighted"):
            continue
        lab, col = style(r["cfg"])
        if r["cfg"]["method"] == "dpo" and r["cfg"]["beta"] == 0.1:
            lab = "DPO β=0.1 (3 seeds)"
        ax.plot([e["step"] for e in r["eval"]], [e["kl"] for e in r["eval"]], "-o", ms=3, color=col,
                label=None if lab in seen else lab)
        seen.add(lab)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel("training step (747 steps = one pass over the 47,844 pairs)")
    ax.set_ylabel("KL to the fine-tuned model (nats, log above 1)")
    ax.grid(alpha=0.3)
    h, l = ax.get_legend_handles_labels()
    rank = {"DPO without weight": 0, "DPO β=0.05": 1, "DPO β=0.1 (3 seeds)": 2, "DPO β=1": 3}
    hl = sorted(zip(h, l), key=lambda x: rank.get(x[1], 9))
    ax.legend([x[0] for x in hl], [x[1] for x in hl], fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "drift_dpo.png", dpi=200)
    plt.close(fig)

    # Loss variants: DPO beta = 0.1 (seed 0), DPO without weight, IPO
    pick = [r for r in clean.values() if (r["cfg"]["method"] == "dpo" and r["cfg"]["beta"] == 0.1
                                         and r["cfg"]["seed"] == 0) or r["cfg"]["method"] == "ipo"]
    order = {"dpo": 0, "ipo": 2}
    pick.sort(key=lambda r: order[r["cfg"]["method"]])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for r in pick:
        lab, col = style(r["cfg"])
        ax1.plot([e["step"] for e in r["eval"]], [e["kl"] for e in r["eval"]], "-o", ms=3, color=col, label=lab)
        ax2.plot([e["kl"] for e in r["eval"]], [e["reward"] for e in r["eval"]], "-o", ms=3, color=col, label=lab)
    ax1.set_yscale("symlog", linthresh=1)
    ax2.set_xscale("symlog", linthresh=1)
    ax1.set_xlabel("training step")
    ax1.set_ylabel("KL (nats, log scale above 1)")
    ax1.set_title("(a) distance during the epoch")
    ax2.set_xlabel("KL (nats, log scale above 1)")
    ax2.set_ylabel("mean p(positive)")
    ax2.set_title("(b) score vs distance")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "losses.png", dpi=200)
    plt.close(fig)

    # Re-runs of runs_overopt: diversity / perplexity vs KL, and held-out judges vs training judge
    oo = load_runs(MODEL, "runs_overopt")
    order = sorted(oo.items(), key=lambda kv: -kv[1]["eval"][-1]["kl"])
    import numpy as np
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.plot([0.5, 1], [0.5, 1], color="k", lw=0.6, ls=":")
    for name, r in order:
        if r["cfg"]["method"] == "ipo":  # IPO is in the backup slides only
            continue
        lab, col = style(r["cfg"])
        ev = [e for e in r["eval"] if "heldout" in e]
        ax.plot([e["reward"] for e in ev], [np.mean(list(e["heldout"].values())) for e in ev], "-o", ms=3,
                color=col, label=lab)
    pts = json.loads((ROOT / "out" / f"bon_{MODEL}_heldout.json").read_text())["points"]
    ax.plot([p["reward"] for p in pts], [np.mean(list(p["heldout"].values())) for p in pts], ":s", ms=4,
            color="green", label="Best-of-N (N=1..32)")
    ax.annotate("N=32", (pts[-1]["reward"], np.mean(list(pts[-1]["heldout"].values()))), textcoords="offset points",
                xytext=(-30, -12), fontsize=8, color="green")
    ax.set_xlabel("training judge (siebert): mean p(positive)")
    ax.set_ylabel("held-out judges: mean p(positive)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "heldout.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
