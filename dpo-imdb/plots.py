#!/usr/bin/env python
"""Figures and summary numbers from runs/*/log.jsonl and out/bon_<model>.json.

  python plots.py [--model gpt2-large] [--kl_ref 3] [--hide ipo ...] [--fig_dir figures/slides]
Writes figures/exp1_frontier.png, figures/exp2_noise.png, figures/displacement.png, figures/summary.json
(--hide leaves out the runs of these methods; the slides use: --hide ipo --fig_dir figures/slides)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"


def load_runs(model: str, runs_dir: str = "runs") -> dict:
    runs = {}
    for d in sorted((ROOT / runs_dir).glob("*")):
        cfg_f, log_f = d / "config.json", d / "log.jsonl"
        if not (cfg_f.exists() and log_f.exists()):
            continue
        cfg = json.loads(cfg_f.read_text())
        if cfg.get("model") != model:
            continue
        recs = [json.loads(l) for l in log_f.read_text().splitlines() if l.strip()]
        if not any(r["type"] == "eval" for r in recs):  # run just started
            continue
        runs[d.name] = dict(cfg=cfg, eval=[r for r in recs if r["type"] == "eval"],
                            train=[r for r in recs if r["type"] == "train"])
    return runs


def reward_at_kl(ev: list, kl_ref: float):
    """Reward when the run first reaches KL = kl_ref (linear interpolation between evaluations)."""
    for a, b in zip(ev, ev[1:]):
        if a["kl"] <= kl_ref <= b["kl"] and b["kl"] > a["kl"]:
            t = (kl_ref - a["kl"]) / (b["kl"] - a["kl"])
            return a["reward"] + t * (b["reward"] - a["reward"])
    return None


STYLE = {  # (label, color)
    ("dpo", 0.05): ("DPO β=0.05", "#1f77b4"),
    ("dpo", 0.1): ("DPO β=0.1", "#ff7f0e"),
    ("dpo", 1.0): ("DPO β=1", "#17becf"),
    ("unlikelihood", None): ("Unlikelihood", "#7f7f7f"),
    ("preferred_ft", None): ("Preferred-FT", "#404040"),
    ("dpo_unweighted", None): ("DPO without weight", "#d62728"),
    ("ipo", None): ("IPO τ=0.1", "#9467bd"),
}


def noise_tag(cfg):
    return "BT flips (near-ties)" if cfg.get("noisy") else "random flips" if cfg.get("noisy_random") else "clean"


def style(cfg):
    key = (cfg["method"], cfg["beta"]) if cfg["method"] == "dpo" else (cfg["method"], None)
    return STYLE.get(key, (cfg["method"], "black"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2-large")
    ap.add_argument("--kl_ref", type=float, default=3.0)
    ap.add_argument("--root", default=None, help="folder holding runs/ and out/ (e.g. juliet_results)")
    ap.add_argument("--hide", nargs="*", default=[], help="methods left out of the figures, e.g. ipo")
    ap.add_argument("--fig_dir", default=None, help="output folder (default: <root>/figures)")
    a = ap.parse_args()
    global ROOT, FIG
    if a.root:
        ROOT = Path(a.root).resolve()
        FIG = ROOT / "figures"
    if a.fig_dir:
        FIG = Path(a.fig_dir).resolve()
    FIG.mkdir(parents=True, exist_ok=True)
    runs = {k: r for k, r in load_runs(a.model).items() if r["cfg"]["method"] not in a.hide}
    clean = {k: r for k, r in runs.items() if noise_tag(r["cfg"]) == "clean"}
    noisy = {k: r for k, r in runs.items() if noise_tag(r["cfg"]) != "clean"}
    bon_f = ROOT / "out" / f"bon_{a.model}.json"
    bon = json.loads(bon_f.read_text()) if bon_f.exists() else None
    summary = dict(model=a.model, kl_ref=a.kl_ref, runs={})

    # ---------------- Exp. 1: reward vs KL frontier
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    labelled = set()
    for name, r in clean.items():
        if r["cfg"]["method"] == "dpo_unweighted":  # separate figure (ablation.png)
            continue
        lab, col = style(r["cfg"])
        kl = [e["kl"] for e in r["eval"]]
        rw = [e["reward"] for e in r["eval"]]
        ax.plot(kl, rw, "-o", color=col, ms=3, lw=1, alpha=0.8, label=None if lab in labelled else lab)
        labelled.add(lab)
    if bon:
        pts = bon["points"]
        ax.plot([p["kl"] for p in pts], [p["reward"] for p in pts], ":s", color="green", ms=4,
                label="Best-of-N (KL bound)")
        ax.annotate(f"N={pts[-1]['N']}", (pts[-1]["kl"], pts[-1]["reward"]), textcoords="offset points",
                    xytext=(4, 4), fontsize=8, color="green")
    ax.set_xlabel(r"distance from the fine-tuned model: KL($\pi_\theta \| \pi_{ref}$), nats")
    ax.set_ylabel("score: mean p(positive)")
    n_eval = next(iter(runs.values()))["cfg"].get("n_eval", "?") if runs else "?"
    ax.set_title(f"Exp. 1: reward vs KL ({a.model}, IMDb, {n_eval} test prompts)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "exp1_frontier.png", dpi=200)
    plt.close(fig)

    for name, r in runs.items():
        ev = r["eval"]
        summary["runs"][name] = dict(final_reward=ev[-1]["reward"], final_kl=ev[-1]["kl"],
                                     reward_at_kl_ref=reward_at_kl(ev, a.kl_ref), steps=ev[-1]["step"])
    if bon:
        summary["best_of_n"] = bon["points"]

    # ---------------- Exp. 2: clean vs noisy labels
    if noisy:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        for name, r in sorted(runs.items()):
            cfg = r["cfg"]
            if cfg["method"] != "dpo" or cfg["seed"] != 0 or cfg["beta"] not in (0.1, 1.0):
                continue
            lab, col = style(cfg)
            tag = noise_tag(cfg)
            ls, mk = {"clean": ("--", "D"), "BT flips (near-ties)": ("-", "o"), "random flips": (":", "x")}[tag]
            ax1.plot([e["step"] for e in r["eval"]], [e["kl"] for e in r["eval"]], ls, color=col,
                     label=f"β={cfg['beta']:g}, {tag}")
            last = r["eval"][-1]
            ax2.scatter(last["kl"], last["reward"], color=col, marker=mk, s=40,
                        label=f"β={cfg['beta']:g}, {tag}")
        for name, r in clean.items():  # background: all clean DPO evaluations of Exp. 1
            if r["cfg"]["method"] == "dpo":
                ax2.scatter([e["kl"] for e in r["eval"]], [e["reward"] for e in r["eval"]], color="0.85", s=6,
                            zorder=0)
        ax1.set_xlabel("training step")
        ax1.set_ylabel("KL (nats)")
        ax1.set_title("(a) distance during training")
        ax2.set_xlabel("KL (nats)")
        ax2.set_ylabel("mean p(positive)")
        ax2.set_title("(b) end of training: score vs distance")
        for ax in (ax1, ax2):
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle("Exp. 2: 20% of labels flipped: Bradley-Terry noise (near-ties) vs uniformly random")
        fig.tight_layout()
        fig.savefig(FIG / "exp2_noise.png", dpi=200)
        plt.close(fig)

    # ---------------- ablation: DPO with vs without the sigma(-margin) weight of the gradient
    abl = [r for r in clean.values() if r["cfg"]["method"] == "dpo_unweighted"]
    ref_run = [r for r in clean.values() if r["cfg"]["method"] == "dpo" and r["cfg"]["beta"] == 0.1
               and r["cfg"]["seed"] == 0]
    if abl and ref_run:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        for r in ref_run + abl:
            lab, col = style(r["cfg"])
            lab = lab if r["cfg"]["method"] == "dpo_unweighted" else "DPO β=0.1 (with weight)"
            ax1.plot([e["step"] for e in r["eval"]], [e["kl"] for e in r["eval"]], "-o", ms=3, color=col, label=lab)
            ax2.plot([e["kl"] for e in r["eval"]], [e["reward"] for e in r["eval"]], "-o", ms=3, color=col, label=lab)
        ax1.set_xlabel("training step")
        ax1.set_ylabel("KL (nats)")
        ax1.set_title("(a) distance during training")
        ax2.set_xlabel("KL (nats)")
        ax2.set_ylabel("mean p(positive)")
        ax2.set_title("(b) score vs distance")
        for ax in (ax1, ax2):
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle(r"Ablation: removing the weight $\sigma(\hat r(y_l)-\hat r(y_w))$ from the DPO gradient")
        fig.tight_layout()
        fig.savefig(FIG / "ablation.png", dpi=200)
        plt.close(fig)

    # ---------------- bonus: what happens to log p(y_w) and log p(y_l)
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, r in sorted(clean.items()):
        cfg = r["cfg"]
        if cfg["seed"] != 0 or not r["train"]:
            continue
        lab, col = style(cfg)
        st = [t["step"] for t in r["train"]]
        ax.plot(st, [t["lp_w"] - t["ref_w"] for t in r["train"]], "-", color=col, label=f"{lab}: chosen")
        ax.plot(st, [t["lp_l"] - t["ref_l"] for t in r["train"]], ":", color=col, label=f"{lab}: rejected")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("training step")
    ax.set_ylabel(r"$\log \pi_\theta(y) - \log \pi_{ref}(y)$ (training batch)")
    ax.set_title("Log-likelihood change of chosen vs rejected endings")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "displacement.png", dpi=200)
    plt.close(fig)

    # ---------------- drift: KL during training for the clean runs (seed 0)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for name, r in sorted(clean.items(), key=lambda kv: -kv[1]["eval"][-1]["kl"]):
        cfg = r["cfg"]
        if cfg["seed"] != 0 or cfg["method"] in ("preferred_ft", "unlikelihood"):
            continue
        lab, col = style(cfg)
        ax.plot([e["step"] for e in r["eval"]], [e["kl"] for e in r["eval"]], "-o", ms=3, color=col, label=lab)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel("training step")
    ax.set_ylabel("KL to the fine-tuned model (nats)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "drift.png", dpi=200)
    plt.close(fig)

    # ---------------- over-optimisation: training judge vs held-out judges
    oo = load_runs(a.model, "runs_overopt")
    bon_h_f = ROOT / "out" / f"bon_{a.model}_heldout.json"
    bon_h = json.loads(bon_h_f.read_text())["points"] if bon_h_f.exists() else None
    if oo or bon_h:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        summary["overopt"] = {}

        def ho_mean(rec):
            return float(np.mean(list(rec["heldout"].values())))

        curves = [(style(r["cfg"]), [e for e in r["eval"] if "heldout" in e], name) for name, r in sorted(oo.items())]
        if bon_h:
            curves.append((("Best-of-N", "green"), bon_h, "best_of_n"))
        for (lab, col), ev, name in curves:
            if not ev:
                continue
            kl = [e["kl"] for e in ev]
            tr = [e["reward"] for e in ev]
            ho = [ho_mean(e) for e in ev]
            ax1.plot(kl, tr, "-o", ms=3, color=col, label=f"{lab}: training judge")
            ax1.plot(kl, ho, "--", color=col, alpha=0.8, label=f"{lab}: held-out judges")
            ax2.plot(kl, [t - h for t, h in zip(tr, ho)], "-o", ms=3, color=col, label=lab)
            summary["overopt"][name] = dict(final_kl=kl[-1], train_judge=tr[-1], heldout=ev[-1]["heldout"])
        ax1.set_xlabel("KL (nats)")
        ax1.set_ylabel("mean p(positive)")
        ax1.set_title("(a) score by the training judge (solid) and held-out judges (dashed)")
        ax2.axhline(0, color="k", lw=0.5)
        ax2.set_xlabel("KL (nats)")
        ax2.set_ylabel("training judge − held-out judges")
        ax2.set_title("(b) gap: what only the training judge sees")
        ax1.legend(fontsize=6, ncol=2)
        ax2.legend(fontsize=7)
        for ax in (ax1, ax2):
            ax.grid(alpha=0.3)
        fig.suptitle("Reward over-optimisation: is the policy learning sentiment or the judge's quirks?")
        fig.tight_layout()
        fig.savefig(FIG / "overopt.png", dpi=200)
        plt.close(fig)

    (FIG / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
