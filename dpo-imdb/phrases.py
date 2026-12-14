#!/usr/bin/env python
"""Stock phrases in the evaluated endings of the over-optimisation runs (runs_overopt/*/eval_texts.jsonl).

For a few praise phrases, counts how many of the 200 test texts contain each one, at five evaluations of
increasing KL (start, DPO beta=0.1 at step 300 and at the end, DPO beta=0.05 and DPO without weight at the
end). The phrases are among those whose frequency rises most between the start and the end of training.
Needs figures/quality.json (python quality.py) for the step, KL and distinct-2 of each evaluation.
  python phrases.py [--model gpt2-medium]  ->  figures/phrases.json, table printed as LaTeX rows
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PHRASES = {
    "one of the best / greatest": r"\bone of the (best|greatest|finest|most)\b",
    "I love / I loved": r"\bi (love|loved)\b",
    "highly recommend": r"\bhighly recommend",
    "wonderful": r"\bwonderful",
    "beautiful": r"\bbeautiful",
}
# (run name without the model prefix, index of the evaluation in eval_texts.jsonl)
COLUMNS = [("dpo_b0.1_s0", 0), ("dpo_b0.1_s0", 6), ("dpo_b0.1_s0", -1), ("dpo_b0.05_s0", -1),
           ("dpo_unweighted_b0.1_s0", -1)]


def load_texts(run: str, index: int) -> list:
    """The 200 texts written at evaluation number `index` of run directory `run`."""
    lines = (ROOT / "runs_overopt" / run / "eval_texts.jsonl").read_text(encoding="utf-8").splitlines()
    return json.loads(lines[index])["texts"]


def count_texts(texts: list, pattern: str) -> int:
    """Number of texts that contain `pattern` (case-insensitive regex) at least once."""
    return sum(bool(re.search(pattern, t.lower())) for t in texts)


def column(model: str, run: str, index: int, quality: dict) -> dict:
    """Step, KL, distinct-2 and phrase counts of one evaluation."""
    name = f"{model}_{run}"
    ev = quality[name]["evals"][index]
    texts = load_texts(name, index)
    counts = {k: count_texts(texts, p) for k, p in PHRASES.items()}
    counts["any of these"] = count_texts(texts, "|".join(f"(?:{p})" for p in PHRASES.values()))
    return dict(run=run, step=ev["step"], kl=ev["kl"], distinct2=ev["distinct2"], n_texts=len(texts),
                counts=counts)


def latex_rows(cols: list) -> str:
    """Table body: one row per phrase, one column per evaluation."""
    head = "KL & " + " & ".join(f"{c['kl']:.1f}" for c in cols) + r"\\"
    rows = [f"{k} & " + " & ".join(str(c["counts"][k]) for c in cols) + r"\\" for k in cols[0]["counts"]]
    return "\n".join([head] + rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2-medium")
    a = ap.parse_args()
    quality = json.loads((ROOT / "figures" / "quality.json").read_text())
    cols = [column(a.model, run, i, quality) for run, i in COLUMNS]
    (ROOT / "figures" / "phrases.json").write_text(json.dumps(cols, indent=1))
    print(latex_rows(cols))


if __name__ == "__main__":
    main()
