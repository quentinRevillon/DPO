# DPO on IMDb: controlled sentiment generation

Reimplementation from scratch of the IMDb experiment of *Direct Preference Optimization*
(Rafailov et al., 2023, Sec. 6.1), with extra experiments.

## Files

| File | Role |
| --- | --- |
| `dpo.py` | Whole pipeline: `download`, `data`, `sft`, `pairs`, `bon`, `train`, `sweep` |
| `plots.py` | Figures and `figures/summary.json` from `runs/*/log.jsonl` and `runs_overopt/*/log.jsonl` |
| `check_judges.py` | Accuracy of the training and held-out judges on 300 IMDb test reviews, and their agreement on 40-word excerpts |
| `quality.py` | Text diversity (distinct-2) and GPT-2 small perplexity of the evaluated texts (`figures/quality.json`, `figures/overopt_quality.png`) |
| `run_night.sh` | Laptop run (RTX 4060 8 GB, GPT-2 medium): SFT, pairs, Best-of-N, Exp. 1 and 2 |
| `run_extra.sh` | Extra laptop runs: IPO and the random-flip control of Exp. 2 |
| `run_overopt.sh` | Over-optimisation: 5 runs re-scored by two held-out judges (`runs_overopt/`, `figures/overopt.png`); Best-of-N re-scored in `out/bon_gpt2-medium_heldout.json` |
| `juliet/` | SLURM scripts for the Juliet cluster (GPT-2 large, as in the paper) |
| `runs/*/` | `config.json` and `log.jsonl` of each run (evaluations and training stats) |
| `figures/` | Plots and summary numbers |
| `report/`, `slides/` | LaTeX sources and PDFs of the report and of the 10-minute talk |
| `fiche_dpo.html` | Teaching sheet on the paper (French) |
| `fiche_contexte.html` | Context sheet on all our experiments, for the team (French) |
| `REVIEW.md` | Review passes on the sheet, the report and the slides |

## Experiments (`dpo.py sweep <index>`)

| Index | Run |
| --- | --- |
| 0-4 | DPO, β = 0.05, 0.1 (seeds 0, 1, 2), 1 |
| 5, 6 | Baselines: Preferred-FT, Unlikelihood |
| 7, 8 | Exp. 2: DPO β = 0.1 and 1 with 20% of labels flipped (Bradley-Terry noise, near-ties) |
| 9 | Ablation: DPO without the σ weight of the gradient |
| 10 | IPO (Azar et al. 2024), τ = 0.1 |
| 11 | Exp. 2 control: DPO β = 0.1 with 20% of labels flipped uniformly at random |

## Reproduce on a laptop

```bash
python -m venv .venv && .venv/Scripts/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
.venv/Scripts/pip install transformers==4.46.3 datasets==3.1.0 "numpy<2" matplotlib
python dpo.py download --models gpt2-medium && python dpo.py data
PY=.venv/Scripts/python bash run_night.sh     # ~5 h on an RTX 4060 8 GB
python plots.py --model gpt2-medium
bash run_overopt.sh && python quality.py   # held-out judges, then diversity and perplexity
```

On 8 GB the reference model is kept in bf16 (`--ref_bf16`), which shifts the KL at step 0 by 0.013 nat.
On Juliet: `export MESONET_USER=<login>` then `bash juliet/autopilot.sh`.
