#!/usr/bin/env python
"""DPO on IMDb controlled sentiment generation, written from scratch.

Reproduces the setup of Rafailov et al. (2023), Sec. 6.1 and App. C.1:
  GPT-2 is fine-tuned on IMDb reviews (SFT), writes 4 endings per review prefix,
  a sentiment classifier (the "judge") ranks them into 6 preference pairs per prefix,
  then the SFT model is trained on the pairs with DPO or a baseline.

Sub-commands (run in this order):
  download  cache the models (login node: compute nodes may have no internet)
  data      IMDb -> data/imdb.json (cleaned texts, train prefixes, test prefixes)
  sft       supervised fine-tuning of GPT-2 on IMDb train reviews
  pairs     4 endings per prefix -> judge -> 6 pairs per prefix (+ noisy labels)
  bon       Best-of-N baseline from the SFT model
  train     one training run (DPO / IPO / unweighted DPO / Unlikelihood / Preferred-FT)
  sweep     one run of the planned experiments, by index (SLURM array)

Python >= 3.9 (Juliet has 3.9): no 3.10-only syntax.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "out"
RUNS = ROOT / "runs"
JUDGE = "siebert/sentiment-roberta-large-english"  # same judge as the paper (App. C.1)
# Held-out judges: never used to build the pairs, only to evaluate. If the training judge's score keeps rising
# while theirs stalls, the policy is exploiting the training judge (reward over-optimisation, Gao et al. 2022).
HELDOUT_JUDGES = ["lvwerra/distilbert-imdb", "textattack/roberta-base-imdb"]


# ----------------------------------------------------------------------------- utils
def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast():
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def load_tokenizer(name: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.eos_token
    return tok


def load_lm(path, dropout: bool = True):
    from transformers import AutoModelForCausalLM
    kw = {} if dropout else dict(resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    return AutoModelForCausalLM.from_pretrained(str(path), **kw).to(device())


def read_data() -> dict:
    with open(DATA / "imdb.json") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- judge
class Judge:
    """Sentiment classifier. score = logit(POSITIVE) - logit(NEGATIVE); p(positive) = sigmoid(score)."""

    def __init__(self, name: str = JUDGE, batch_size: int = 128, dev=None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.name, self.dev = name, dev or device()
        self.tok = AutoTokenizer.from_pretrained(name)
        dtype = torch.float16 if self.dev.type == "cuda" else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(name, torch_dtype=dtype).to(self.dev).eval()
        labels = {v.upper(): k for k, v in self.model.config.id2label.items()}
        self.pos = labels.get("POSITIVE", labels.get("POS", 1))  # LABEL_0 / LABEL_1 models: 1 = positive
        self.neg = labels.get("NEGATIVE", labels.get("NEG", 0))
        self.bs = batch_size

    @torch.no_grad()
    def scores(self, texts: list) -> np.ndarray:
        out = []
        for batch in chunks(texts, self.bs):
            enc = self.tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.dev)
            logits = self.model(**enc).logits.float()
            out.append((logits[:, self.pos] - logits[:, self.neg]).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


# ----------------------------------------------------------------------------- LM helpers
@torch.no_grad()
def generate(model, tok, prompts: list, n: int, max_new: int, batch_size: int, temperature: float = 1.0) -> list:
    """Sample n endings per prompt (pure sampling: no top-k / top-p, so log-probs match the sampler).
    Returns, for each prompt, a list of n token-id lists; an ending stops at (and keeps) the first EOS."""
    eos = tok.eos_token_id
    model.eval()
    results = []
    for batch in chunks(prompts, batch_size):
        L = max(len(p) for p in batch)
        ids = torch.full((len(batch), L), eos, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        for i, p in enumerate(batch):  # left padding for generation
            ids[i, L - len(p):] = torch.tensor(p)
            mask[i, L - len(p):] = 1
        with autocast():
            out = model.generate(
                input_ids=ids.to(device()), attention_mask=mask.to(device()),
                do_sample=True, top_k=0, top_p=1.0, temperature=temperature,
                max_new_tokens=max_new, num_return_sequences=n, pad_token_id=eos,
            )
        gen = out[:, L:].cpu().tolist()
        for i in range(len(batch)):
            endings = []
            for seq in gen[i * n:(i + 1) * n]:
                if eos in seq:
                    seq = seq[:seq.index(eos) + 1]
                endings.append(seq)
            results.append(endings)
    return results


def token_logps(model, prompts: list, endings: list):
    """Per-token log-probs of the endings given the prompts (right padding).
    Returns (logp [B, T], mask [B, T]) over ending positions only."""
    seqs = [p + e for p, e in zip(prompts, endings)]
    T = max(len(s) for s in seqs)
    ids = torch.zeros((len(seqs), T), dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    lab = torch.zeros((len(seqs), T), dtype=torch.bool)
    for i, (p, e) in enumerate(zip(prompts, endings)):
        s = p + e
        ids[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
        lab[i, len(p):len(s)] = True
    ids, att, lab = ids.to(device()), att.to(device()), lab.to(device())
    with autocast():
        logits = model(input_ids=ids, attention_mask=att).logits
    logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    tgt = ids[:, 1:]
    lp = torch.gather(logp, 2, tgt.unsqueeze(-1)).squeeze(-1)
    m = lab[:, 1:].float()
    return lp * m, m


@torch.no_grad()
def seq_logps(model, prompts: list, endings: list, batch_size: int) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(prompts), batch_size):
        lp, _ = token_logps(model, prompts[i:i + batch_size], endings[i:i + batch_size])
        out.append(lp.sum(1).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def evaluate(policy, ref, tok, judge: Judge, prompts: list, max_new: int, batch_size: int, seed: int, n_samples: int = 0,
             heldout: list = (), texts_out=None):
    """Reward = mean p(positive) of one sampled ending per test prompt.
    KL = sequence-level KL(policy || ref), Monte-Carlo estimate E_{y~policy}[log pi(y|x) - log ref(y|x)]."""
    rng_state = torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(seed)  # same sampling noise at every evaluation
    endings = [e[0] for e in generate(policy, tok, prompts, 1, max_new, batch_size)]
    lp_pol = seq_logps(policy, prompts, endings, batch_size)
    lp_ref = seq_logps(ref, prompts, endings, batch_size)
    texts = [tok.decode(p + e, skip_special_tokens=True) for p, e in zip(prompts, endings)]
    p = sigmoid(judge.scores(texts))
    torch.set_rng_state(rng_state[0])
    if rng_state[1] is not None:
        torch.cuda.set_rng_state_all(rng_state[1])
    res = dict(reward=float(p.mean()), kl=float((lp_pol - lp_ref).mean()),
               length=float(np.mean([len(e) for e in endings])))
    if heldout:
        res["heldout"] = {j.name: float(sigmoid(j.scores(texts)).mean()) for j in heldout}
    if texts_out is not None:  # keep every evaluated text, so that any other judge can re-score them later
        texts_out.write(json.dumps(dict(texts=texts, p=[round(float(x), 4) for x in p])) + "\n")
        texts_out.flush()
    if n_samples:
        res["samples"] = [dict(prompt=tok.decode(prompts[i]), ending=tok.decode(endings[i], skip_special_tokens=True),
                               p_positive=float(p[i])) for i in range(min(n_samples, len(prompts)))]
    return res


# ----------------------------------------------------------------------------- download / data
def cmd_download(a):
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
    for name in a.models:
        log(f"caching {name}")
        AutoTokenizer.from_pretrained(name)
        AutoModelForCausalLM.from_pretrained(name)
    log(f"caching {JUDGE}")
    AutoTokenizer.from_pretrained(JUDGE)
    AutoModelForSequenceClassification.from_pretrained(JUDGE)
    from datasets import load_dataset
    load_dataset("stanfordnlp/imdb")
    log("done")


def cmd_data(a):
    from datasets import load_dataset
    tok = load_tokenizer("gpt2")  # all GPT-2 sizes share this tokenizer
    ds = load_dataset("stanfordnlp/imdb")

    def clean(t):
        return re.sub(r"\s+", " ", t.replace("<br />", " ")).strip()

    rng = random.Random(0)
    train = [clean(t) for t in ds["train"]["text"]]
    test = [clean(t) for t in ds["test"]["text"]]
    rng.shuffle(train)  # IMDb splits are sorted by label
    rng.shuffle(test)

    def prefix(t):  # paper: prefixes of 2-8 tokens
        return tok(t)["input_ids"][:rng.randint(2, 8)]

    out = dict(train_texts=train, train_prompts=[prefix(t) for t in train],
               test_prompts=[prefix(t) for t in test[:a.n_test]])
    DATA.mkdir(exist_ok=True)
    with open(DATA / "imdb.json", "w") as f:
        json.dump(out, f)
    log(f"{len(train)} train reviews, {len(out['test_prompts'])} test prompts -> {DATA / 'imdb.json'}")


# ----------------------------------------------------------------------------- SFT
def cmd_sft(a):
    set_seed(a.seed)
    tok = load_tokenizer(a.model)
    model = load_lm(a.model, dropout=True)
    texts = read_data()["train_texts"][:a.n_train]
    seqs = []
    for t in texts:
        ids = tok(t)["input_ids"]
        seqs.append(ids[:a.max_len] if len(ids) >= a.max_len else ids + [tok.eos_token_id])
    order = list(range(len(seqs)))
    random.shuffle(order)
    steps = math.ceil(len(seqs) / a.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) * max(0.0, 1 - s / steps))
    model.train()
    t0 = time.time()
    for step, idx in enumerate(chunks(order, a.batch_size)):
        tot = 0.0
        for mb in chunks(idx, a.micro_batch):
            batch = [seqs[i] for i in mb]
            T = max(len(s) for s in batch)
            ids = torch.full((len(batch), T), tok.eos_token_id)
            att = torch.zeros((len(batch), T), dtype=torch.long)
            for i, s in enumerate(batch):
                ids[i, :len(s)] = torch.tensor(s)
                att[i, :len(s)] = 1
            labels = ids.masked_fill(att == 0, -100)
            with autocast():
                loss = model(input_ids=ids.to(device()), attention_mask=att.to(device()), labels=labels.to(device())).loss
            (loss * len(mb) / len(idx)).backward()
            tot += loss.item() * len(mb) / len(idx)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0 or step == steps - 1:
            log(f"sft step {step}/{steps} loss {tot:.3f} ({time.time() - t0:.0f}s)")
    out = OUT / f"sft_{a.model}"
    model.save_pretrained(out)
    tok.save_pretrained(out)
    log(f"saved {out}")


# ----------------------------------------------------------------------------- pairs
def cmd_pairs(a):
    set_seed(a.seed)
    sft = OUT / f"sft_{a.model}"
    tok = load_tokenizer(str(sft))
    model = load_lm(sft)
    prompts = read_data()["train_prompts"][:a.n_prompts]
    t0 = time.time()
    endings = generate(model, tok, prompts, a.k, a.max_new, a.gen_batch)
    log(f"generated {len(prompts)}x{a.k} endings ({time.time() - t0:.0f}s)")
    del model
    torch.cuda.empty_cache()

    judge = Judge()
    flat = [tok.decode(p + e, skip_special_tokens=True) for p, es in zip(prompts, endings) for e in es]
    s = judge.scores(flat).reshape(len(prompts), a.k)
    log(f"judged {len(flat)} endings ({time.time() - t0:.0f}s)")

    P = dict(prompt=[], chosen=[], rejected=[], s_chosen=[], s_rejected=[])
    for i, p in enumerate(prompts):
        for j in range(a.k):
            for l in range(j + 1, a.k):
                if s[i, j] == s[i, l]:
                    continue
                w, r = (j, l) if s[i, j] > s[i, l] else (l, j)
                P["prompt"].append(p)
                P["chosen"].append(endings[i][w])
                P["rejected"].append(endings[i][r])
                P["s_chosen"].append(float(s[i, w]))
                P["s_rejected"].append(float(s[i, r]))
    sw, sl = np.array(P["s_chosen"]), np.array(P["s_rejected"])
    same = float(np.mean((sw > 0) == (sl > 0)))

    # Noisy, "human-like" labels: under Bradley-Terry with temperature tau, a pair whose judge scores
    # differ by d is mislabelled with probability sigmoid(-d / tau). tau is set so that the overall
    # flip rate is a.flip_rate, so flips land almost only on near-ties.
    d = sw - sl
    lo, hi = 1e-4, 1e4
    for _ in range(100):
        tau = math.sqrt(lo * hi)
        if sigmoid(-d / tau).mean() < a.flip_rate:
            lo = tau
        else:
            hi = tau
    rng = np.random.default_rng(a.seed)
    flip = rng.random(len(d)) < sigmoid(-d / tau)
    near_tie = np.abs(sigmoid(sw) - sigmoid(sl)) < 0.1
    P["flip"] = flip.tolist()
    P["stats"] = dict(n_prompts=len(prompts), n_pairs=len(d), same_sentiment=same, tau=tau,
                      flip_rate=float(flip.mean()),
                      flipped_that_are_near_ties=float(near_tie[flip].mean()) if flip.any() else 0.0,
                      mean_p_endings=float(sigmoid(s).mean()))
    OUT.mkdir(exist_ok=True)
    torch.save(P, OUT / f"pairs_{a.model}.pt")
    log(f"pairs: {json.dumps(P['stats'])}")


# ----------------------------------------------------------------------------- Best-of-N
def cmd_bon(a):
    set_seed(a.seed)
    sft = OUT / f"sft_{a.model}"
    tok = load_tokenizer(str(sft))
    model = load_lm(sft)
    prompts = read_data()["test_prompts"][:a.n_eval]
    endings = generate(model, tok, prompts, a.n_max, a.max_new, max(1, a.gen_batch // a.n_max))
    del model
    torch.cuda.empty_cache()
    judge = Judge()
    flat = [tok.decode(p + e, skip_special_tokens=True) for p, es in zip(prompts, endings) for e in es]
    p = sigmoid(judge.scores(flat)).reshape(len(prompts), a.n_max)
    ho = {}
    if a.heldout:  # held-out judges score the ending that the training judge picked
        del judge
        torch.cuda.empty_cache()
        for name in HELDOUT_JUDGES:
            ho[name] = sigmoid(Judge(name).scores(flat)).reshape(len(prompts), a.n_max)
    res = []
    N = 1
    while N <= a.n_max:
        k = (a.n_max // N) * N
        groups = p[:, :k].reshape(len(prompts), -1, N)  # disjoint groups of N, lower variance
        r = dict(N=N, reward=float(groups.max(-1).mean()),
                 kl=math.log(N) - (N - 1) / N)  # analytic KL bound of best-of-N
        if ho:
            pick = groups.argmax(-1)[..., None]
            r["heldout"] = {name: float(np.take_along_axis(h[:, :k].reshape(len(prompts), -1, N), pick, -1).mean())
                            for name, h in ho.items()}
        res.append(r)
        N *= 2
    samples = [dict(prompt=tok.decode(prompts[i]), ending=tok.decode(endings[i][0], skip_special_tokens=True),
                    p_positive=float(p[i, 0])) for i in range(min(20, len(prompts)))]
    with open(OUT / f"bon_{a.model}{'_heldout' if a.heldout else ''}.json", "w") as f:
        json.dump(dict(points=res, sft_samples=samples), f, indent=1)
    log("best-of-N: " + ", ".join(f"N={r['N']}: {r['reward']:.3f}" for r in res))


# ----------------------------------------------------------------------------- training
def pair_loss(method: str, beta: float, alpha: float, lp_w, lp_l, m_w, m_l, ref_w, ref_l):
    """lp_* : per-token log-probs of the policy [B, T]; ref_* : summed log-probs of the reference [B]."""
    pi_w, pi_l = lp_w.sum(1), lp_l.sum(1)
    z = beta * ((pi_w - ref_w) - (pi_l - ref_l))  # implicit reward margin r(y_w) - r(y_l)
    if method == "dpo":  # Eq. 7
        loss = -F.logsigmoid(z).mean()
    elif method == "ipo":  # Azar et al. 2023: squared loss towards a finite margin 1/(2 tau), tau = beta
        h = (pi_w - ref_w) - (pi_l - ref_l)
        loss = ((h - 1 / (2 * beta)) ** 2).mean()
    elif method == "dpo_unweighted":  # same gradient direction without the sigma(-z) weight (Sec. 4)
        loss = -z.mean()
    elif method == "unlikelihood":  # Welleck et al.: up-weight y_w, token-level unlikelihood on y_l
        p_l = lp_l.exp().clamp(max=1 - 1e-6)
        ul = (torch.log1p(-p_l) * m_l).sum(1)
        loss = -(pi_w + alpha * ul).mean()
    elif method == "preferred_ft":  # imitate the preferred ending only
        loss = -pi_w.mean()
    else:
        raise ValueError(method)
    return loss, z.detach()


def cmd_train(a):
    set_seed(a.seed)
    sft = OUT / f"sft_{a.model}"
    tok = load_tokenizer(str(sft))
    policy = load_lm(sft, dropout=False)
    ref = load_lm(sft, dropout=False).eval()
    if a.ref_bf16:  # saves memory on small GPUs (8 GB laptop); log-probs then differ by bf16 rounding only
        ref = ref.to(torch.bfloat16)
    for q in ref.parameters():
        q.requires_grad_(False)
    judge = Judge()
    # held-out judges sit on the CPU: the 8 GB laptop GPU has no room left during training
    heldout = [Judge(nm, dev=torch.device("cpu")) for nm in HELDOUT_JUDGES] if a.heldout else []
    P = torch.load(OUT / f"pairs_{a.model}.pt", weights_only=False)
    chosen, rejected = list(P["chosen"]), list(P["rejected"])
    flips = None
    if a.noisy:  # Bradley-Terry flips, almost only near-ties (see cmd_pairs)
        flips = np.array(P["flip"])
    elif a.noisy_random:  # control: same flip rate, but pairs drawn uniformly at random
        flips = np.random.default_rng(a.seed + 1000).random(len(chosen)) < np.mean(P["flip"])
    if flips is not None:
        sw, sl = np.array(P["s_chosen"]), np.array(P["s_rejected"])
        near_tie = np.abs(sigmoid(sw) - sigmoid(sl)) < 0.1
        log(f"flipping {flips.mean():.3f} of the pairs, {near_tie[flips].mean():.3f} of them near-ties")
        for i in np.flatnonzero(flips):
            chosen[i], rejected[i] = rejected[i], chosen[i]
    n = len(chosen) if a.max_pairs <= 0 else min(a.max_pairs, len(chosen))
    order = np.random.default_rng(a.seed).permutation(len(chosen))[:n]
    steps = n // a.batch_size
    test = read_data()["test_prompts"][:a.n_eval]

    name = a.name or f"{a.model}_{a.method}_b{a.beta}{'_noisy' if a.noisy else ''}{'_noisyrand' if a.noisy_random else ''}_s{a.seed}"
    run = ROOT / a.runs_dir / name
    run.mkdir(parents=True, exist_ok=True)
    with open(run / "config.json", "w") as f:
        json.dump(dict({k: v for k, v in vars(a).items() if k != "fn"}, steps=steps, n_pairs=n), f, indent=1)
    logf = open(run / "log.jsonl", "w")
    texts_f = open(run / "eval_texts.jsonl", "w", encoding="utf-8") if a.heldout else None

    def write(rec):
        logf.write(json.dumps(rec) + "\n")
        logf.flush()

    opt = torch.optim.RMSprop(policy.parameters(), lr=a.lr)  # paper: RMSprop, lr 1e-6, 150 warmup steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup))
    t0 = time.time()
    acc_hist = []
    for step in range(steps + 1):
        if step % a.eval_every == 0 or step == steps:
            ev = evaluate(policy, ref, tok, judge, test, a.max_new, a.eval_batch, seed=1234,
                          n_samples=20 if step == steps else 0, heldout=heldout, texts_out=texts_f)
            write(dict(type="eval", step=step, **ev))
            log(f"{name} step {step}/{steps} reward {ev['reward']:.3f} kl {ev['kl']:.2f} ({time.time() - t0:.0f}s)")
            if step == steps:
                break
        policy.train()
        idx = order[step * a.batch_size:(step + 1) * a.batch_size]
        stats = dict(loss=0.0, acc=0.0, margin=0.0, lp_w=0.0, lp_l=0.0, ref_w=0.0, ref_l=0.0)
        for mb in chunks(list(idx), a.micro_batch):
            pr = [P["prompt"][i] for i in mb]
            yw = [chosen[i] for i in mb]
            yl = [rejected[i] for i in mb]
            with torch.no_grad():
                rl, _ = token_logps(ref, pr + pr, yw + yl)
                rs = rl.sum(1)
                ref_w, ref_l = rs[:len(mb)], rs[len(mb):]
            lp, m = token_logps(policy, pr + pr, yw + yl)  # chosen and rejected in one forward pass
            loss, z = pair_loss(a.method, a.beta, a.alpha, lp[:len(mb)], lp[len(mb):], m[:len(mb)], m[len(mb):],
                                ref_w, ref_l)
            w = len(mb) / len(idx)
            (loss * w).backward()
            stats["loss"] += loss.item() * w
            stats["acc"] += (z > 0).float().mean().item() * w
            stats["margin"] += z.mean().item() * w
            stats["lp_w"] += lp[:len(mb)].sum(1).mean().item() * w
            stats["lp_l"] += lp[len(mb):].sum(1).mean().item() * w
            stats["ref_w"] += ref_w.mean().item() * w
            stats["ref_l"] += ref_l.mean().item() * w
        torch.nn.utils.clip_grad_norm_(policy.parameters(), a.clip)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        acc_hist.append(stats["acc"])
        if step % 10 == 0:
            write(dict(type="train", step=step, **stats))
    logf.close()
    if texts_f:
        texts_f.close()
    if a.save:
        policy.save_pretrained(run / "model")
    mem = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    log(f"{name} done in {time.time() - t0:.0f}s, peak GPU memory {mem:.2f} GiB")


# ----------------------------------------------------------------------------- planned experiments
# Exp. 1: which method gives the most positive reviews without moving too far? (reward-KL frontier)
# Exp. 2: same pairs, 20% of labels flipped (Bradley-Terry noise, mostly near-ties).
SWEEP = [
    dict(method="dpo", beta=0.05, seed=0),
    dict(method="dpo", beta=0.1, seed=0),
    dict(method="dpo", beta=0.1, seed=1),
    dict(method="dpo", beta=0.1, seed=2),
    dict(method="dpo", beta=1.0, seed=0),
    dict(method="preferred_ft", beta=0.1, seed=0),
    dict(method="unlikelihood", beta=0.1, seed=0),
    dict(method="dpo", beta=0.1, seed=0, noisy=True),
    dict(method="dpo", beta=1.0, seed=0, noisy=True),
    dict(method="dpo_unweighted", beta=0.1, seed=0),  # optional ablation (index 9)
    dict(method="ipo", beta=0.1, seed=0),  # IPO, tau = 0.1 -> target margin 5 nats (index 10)
    dict(method="dpo", beta=0.1, seed=0, noisy_random=True),  # Exp. 2 control: 20% random flips (index 11)
]


def cmd_sweep(a):
    cfg = SWEEP[a.index]
    for k, v in cfg.items():
        setattr(a, k, v)
    a.name = ""
    log(f"sweep run {a.index}: {cfg}")
    cmd_train(a)


# ----------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--model", default="gpt2-large", help="gpt2 | gpt2-medium | gpt2-large (paper)")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--max_new", type=int, default=48, help="max tokens per ending")
        p.add_argument("--gen_batch", type=int, default=256, help="sequences per generation batch")
        p.add_argument("--n_eval", type=int, default=500, help="test prompts per evaluation")
        p.add_argument("--heldout", action="store_true", help="also score with the held-out judges (over-optimisation)")

    p = sub.add_parser("download")
    p.add_argument("--models", nargs="+", default=["gpt2-large"])
    p.set_defaults(fn=cmd_download)

    p = sub.add_parser("data")
    p.add_argument("--n_test", type=int, default=500)
    p.set_defaults(fn=cmd_data)

    p = sub.add_parser("sft")
    common(p)
    p.add_argument("--n_train", type=int, default=25000)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--micro_batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=int, default=50)
    p.set_defaults(fn=cmd_sft)

    p = sub.add_parser("pairs")
    common(p)
    p.add_argument("--n_prompts", type=int, default=25000, help="paper: 25,000 prefixes")
    p.add_argument("--k", type=int, default=4, help="endings per prefix (4 -> 6 pairs)")
    p.add_argument("--flip_rate", type=float, default=0.2)
    p.set_defaults(fn=cmd_pairs)

    p = sub.add_parser("bon")
    common(p)
    p.add_argument("--n_max", type=int, default=64)
    p.set_defaults(fn=cmd_bon)

    for cmd, fn in (("train", cmd_train), ("sweep", cmd_sweep)):
        p = sub.add_parser(cmd)
        common(p)
        if cmd == "sweep":
            p.add_argument("index", type=int, help=f"0..{len(SWEEP) - 1}")
        p.add_argument("--method", default="dpo", choices=["dpo", "ipo", "dpo_unweighted", "unlikelihood", "preferred_ft"])
        p.add_argument("--beta", type=float, default=0.1)
        p.add_argument("--alpha", type=float, default=1.0, help="unlikelihood weight")
        p.add_argument("--noisy", action="store_true", help="use the flipped (noisy) labels")
        p.add_argument("--noisy_random", action="store_true", help="flip the same share of pairs, at random")
        p.add_argument("--lr", type=float, default=1e-6)
        p.add_argument("--warmup", type=int, default=150)
        p.add_argument("--batch_size", type=int, default=64)
        p.add_argument("--micro_batch", type=int, default=64)
        p.add_argument("--eval_batch", type=int, default=250)
        p.add_argument("--eval_every", type=int, default=100)
        p.add_argument("--clip", type=float, default=10.0)
        p.add_argument("--max_pairs", type=int, default=0, help="0 = all pairs, one pass")
        p.add_argument("--name", default="")
        p.add_argument("--runs_dir", default="runs", help="where the run folders go")
        p.add_argument("--save", action="store_true", help="save the final policy")
        p.add_argument("--ref_bf16", action="store_true", help="store the reference model in bf16 (laptop)")
        p.set_defaults(fn=fn)

    a = ap.parse_args()
    if a.cmd not in ("download", "data"):
        log(f"device {device()}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    a.fn(a)


if __name__ == "__main__":
    main()
