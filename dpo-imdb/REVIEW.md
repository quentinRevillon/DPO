# Review log

Three or more review passes per deliverable: the context sheet (`fiche_contexte.html`), the report
(`report/report.tex`) and the slides (`slides/slides.tex`). Each entry lists what the pass checked and
what it corrected. Every number was checked against `runs/*/log.jsonl`, `runs_overopt/*/log.jsonl`,
`out/bon_gpt2-medium_heldout.json`, `figures/summary.json` and `figures/quality.json`.

## Context sheet (`fiche_contexte.html`)

### Pass 1: facts and numbers
- Recomputed every value of the tables from the logs.
- The IPO plateau was described as "0.9 to 1.0 from step 400". The logs give 0.86 to 1.06, so the text now gives that range and the value at step 200 (0.44).
- IPO was cited as Azar et al. 2023; the report cites the AISTATS 2024 version. Both now say 2024.
- The sentence "a KL of 6 means texts are e^6 times more likely" now says it is a geometric mean, since the KL is an average of log-ratios.
- The Best-of-N table printed the gap at N = 1 without its sign ("0,046"). The generator now writes "+0,046" and "−0,019".
- Checked against the paper PDF that the paper evaluates "every 100 training steps" and samples 4 completions for 25,000 prefixes, as the sheet says.
- Checked against `night.log` that the generation of the 32,000 endings took 361 s ("6 minutes" is correct).

### Pass 2: readable without knowing the paper
- Read the sheet as someone who has not read the paper. Added a line under the title saying that section 1 summarizes the paper and that every technical term is in the glossary, with a link.
- The Bradley-Terry noise was described with a formula only. It now says what the Bradley-Terry model is and gives two worked values (d = 0.5 gives a flip probability of 0.39, d = 5 gives 0.01). The phrase "a near-tie is flipped one time in two" was wrong for near-ties with d around 1; it now says "a pair with almost equal scores".
- IPO was said to have "the smallest margin" (0.16). Preferred-FT (0.05), Unlikelihood (0.08) and the random-flip run (0.15) are lower; it now says "a small margin", and adds that its gap h_w − h_l (1.6 nats) is still far from the 5-nat target, so the plateau is not the optimum of IPO. The same nuance was added to the report.
- The glossary said "one epoch, as in the paper"; the paper does not give the number of epochs for IMDb. Corrected.
- Added 12 glossary entries used in the text but not defined: nat, SFT, Bradley-Terry, Preferred-FT, Unlikelihood, IPO, Best-of-N, held-out judges, over-optimization, distinct-2, perplexity, bf16.

### Pass 3: final run (DPO beta = 1) and consistency with the report
- Regenerated section 8 once the fifth over-optimization run (DPO beta = 1) had finished: its row (KL 0.54, siebert 0.744, held-out 0.746 / 0.765, distinct-2 0.858, perplexity 73.8) is now in the table, and the gap range became -0.014 to +0.060 (it was -0.014 to +0.037 with four runs).
- "sans tendance avec le KL" was imprecise once beta = 1 was added: its gaps are the largest (+0.030 on average) but positive. The sentence now says the gap does not decrease with the KL and that the largest gaps are positive.
- Checked every number shared with the report (Table 1, BoN lead +0.087 / +0.040, DPO at KL 2.5 0.887 / 0.889, displacement table, noise percentages) against `figures/summary.json`, `figures/quality.json` and the logs: identical. No em or en dash in the file.

## Report (`report/report.tex`)

The draft `_1_2cm.pdf` had no LaTeX source, so the report was rebuilt in LaTeX and extended with the
over-optimization study (Section 3.4, Figure 4), IPO, the held-out judges and the text-quality metrics.

### Pass 1: numbers and protocol
- Recomputed every cell of Table 1 from the logs (final KL and reward, reward at KL = 3, last-10 margin and accuracy, mean ± standard deviation with ddof = 1 over the three seeds). All match.
- The draft reported the margin of the final record (0.04 / 0.29 / 0.44); the table now uses the mean of the last 10 logs and says so in the caption, with the definition u = β(h_w − h_l) and of the accuracy.
- IPO: the text said its KL "stays between 0.9 and 1.0 from step 400". The logs give 0.86 to 1.06 (reward 0.78 to 0.84); corrected.
- The setup said "the settings of the paper" including gradient clipping at 10. The paper (Appendix B) gives β = 0.1, batch 64, RMSprop, learning rate 1e-6 and 150 warm-up steps, but no clipping; the clipping is now presented as our choice.
- Added the justifications the draft lacked: one epoch (not specified by the paper; no pair seen twice; 28 min per run), the fixed prompts and seed of every evaluation, why KL = 3 (crossed by DPO β ≤ 0.1, Unlikelihood and DPO without weight), and the use of the seed standard deviation as a yardstick for single runs.
- The held-out judges' accuracy (0.92, 0.95; training judge 0.94) was checked against the output of `check_judges.py` (300 IMDb test reviews, first 1,500 characters; script added to the repository), and their agreement with the training judge on 40-word excerpts (87 %, 88 %) was added.
- Unlikelihood was described as "adding" the unlikelihood term; it now gives the full objective, which matches `pair_loss` in `dpo.py`.
- Fixed an overfull table (shorter column headers).

### Pass 2: claims against the paper, and wording of the conclusions
- Checked every statement about the paper against `DPO_paper.pdf`: the default hyper-parameters (Appendix B), the IMDb protocol (Appendix C.1: SFT for one epoch, 4 completions for 25,000 prefixes, 6 pairs each, siebert as reward), the evaluation every 100 steps, and the "degeneration without the weight" claim, which points to Appendix Table 3, whose caption says it shows Unlikelihood samples. The reference to "a table" is now "its Appendix Table 3".
- Added a fairness caveat: the paper sweeps the Unlikelihood coefficient α in [0, 1], we used α = 1 only.
- Softened two conclusions that went beyond the data: "labels produced by a classifier push DPO further than human labels would" is now presented as a suggestion (our hesitant annotator is simulated), and hesitant labels "play a role close to" label smoothing instead of "act like" it.
- The likelihood-displacement paragraph now says why we think the removed mass goes to more positive texts (the reward of sampled texts keeps increasing), instead of asserting it.
- "IPO stops at a KL of 1" (abstract, conclusion) became "stays near a KL of 1", consistent with the 0.86 to 1.06 range.

### Pass 3: final run (DPO beta = 1), layout and guidelines
- Section 3.4 still gave the held-out gap of four runs (-0.013 to +0.037). With the fifth run it is -0.014 to +0.060 over 80 evaluations; the text now says where the largest gaps come from (DPO beta = 1, mean +0.030) and that they are positive, so they do not indicate judge exploitation. A first draft explained them by the judges' calibration in the 0.6-0.75 range; Best-of-2 at 0.74 has a negative gap, so this unverified explanation was removed.
- Added the final held-out score of DPO beta = 1 (0.755 vs 0.744) and its diversity (distinct-2 0.858, perplexity 73.8) next to IPO, so every run of Figure 4 is described in the text.
- Rounding: the minimum gap is -0.01354, i.e. -0.014, not -0.013.
- Re-checked the abstract and conclusion against Section 3 (35 % and 59 % KL reductions are relative to the clean seed-0 run, 6.25 nats; 0.910 +- 0.009 at KL 3).
- Guidelines: 6 pages including references (`pdfinfo`), AI-assistant section present and states that the assistant wrote the code and helped write and proofread the report and slides; the guiding questions (did we like the paper, are we convinced, is the setup satisfying, limits) are answered in Section 4. pdflatex exit code 0, no overfull box. The guidelines ask for one or two plots; the report has four figures (flagged to the team).
- No em or en dash in the source.

## Slides (`slides/slides.tex`)

Built from the layout of the draft deck `main_sim.pdf`: 16:9, section names in the headline with the
current one highlighted, navy titles, slide numbers, a "Plan of the talk" slide repeated with ticks
and an arrow. The simulated numbers of the draft (64 %, 150k pairs, A100, 2343 steps) were all
replaced by our measured ones and our figures.

### Pass 1: layout and numbers
- Compiled and looked at every page. Fixed: a two-line title on slide 4 (shortened), the setup table and the experiments table running past the right margin (narrower columns, smaller font), the Exp. 1 figure overlapping its title (smaller figure), a caption wrapping on two lines on slide 9.
- The section headline was empty: beamer needs two compilations to write the navigation; the build now runs pdflatex twice.
- The plan slides were placed before `\section`, so the headline highlighted the previous section; moved after.
- The draft-like slide "20 training runs, about 12 GPU-hours" was wrong: we have 12 runs in `runs/` and 5 re-runs in `runs_overopt/`, i.e. 17 runs of 28 to 41 minutes, about 10 GPU-hours.
- Pipeline timings checked against `night.log`: generation 361 s, generation and judging about 7 minutes together; SFT 20 minutes; 28 minutes per training run.
- Removed the dashes from the figure titles produced by `plots.py` ("Exp. 1: ...", "Exp. 2: ...", "Ablation: ...").
- Checked the source for em or en dashes: none (only the `--` of TikZ paths).

### Pass 2: message of each slide and wording
- Read the deck as a 10-minute talk: title, 3 plan slides and 16 content slides, each with one take-away in the blue box. Checked that each box states a measured fact, not a slogan.
- The setup slide said "same β values as the paper"; we did not check which β the paper sweeps on IMDb, so it now says "same judge, prompts and optimizer settings".
- "IPO stops" (two places) became "IPO levels off near KL = 1": its KL still moves between 0.86 and 1.06, and its gap h_w − h_l is far from the IPO target.
- "with two lines of loss" was not natural English; now "with a loss of two lines of code".
- The likelihood-displacement box asserted that the mass goes to more positive text; it now gives the reason (the reward still rises) and keeps the caveat.
- The over-optimization slide had a comment placeholder inside its box and no numbers; it now gives the Best-of-32 lead (0.087 for the training judge, 0.040 for the held-out judges) and the distinct-2 drop (0.87 to 0.82 and 0.75), and the figure was shrunk so that the box fits (overfull of 15 pt removed).

### Pass 3: visual check of every slide
- Rendered all 20 slides and read them in order. Slide 15: the blue box broke in the middle of a sentence ("so the mass goes / to more positive text"); rewritten as two short sentences, one per line.
- Slide 16: the caption under the figure wrapped onto a second line and the box wrapped twice; shortened the caption and split the box into three lines (DPO on the diagonal and Best-of-N below it; Best-of-32 lead 0.087 vs 0.040; distinct-2 0.87 to 0.82 and 0.75).
- Regenerated `overopt_quality.png` with the fifth run (DPO beta = 1, cyan); the slide message is unchanged and the numbers on slides 12 to 16 match the report.
- pdflatex exit code 0 after two runs; the two remaining overfull boxes are 0.74 pt and 2.2 pt and invisible. No em or en dash, no "---" in the source.
