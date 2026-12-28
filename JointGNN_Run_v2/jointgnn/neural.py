"""Finite shared-weight execution and discrete, causal policy rollouts."""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as fn

from .plans import FIXED, LEARNED


def mlp(n_in, hidden, n_out):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, n_out))


class Executor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h, middle, m = cfg["state"], cfg["hidden"], cfg["message"]
        self.h, self.m = h, m
        self.left = mlp(h, middle, m)
        self.right = mlp(h, middle, m)
        self.joint = mlp(2 * h, middle, m)
        self.global_score = mlp(h, middle, 1)
        self.update = mlp(h + 3 + 9 * 3 * m + 2, middle, h)
        self.norm = nn.LayerNorm(h)
        self.head = mlp(h, middle, 1)

    def init(self, x):
        return fn.pad(x.tag, (0, self.h - 3))

    def marginal_sum(self, h, layout):
        # Transform each ordered pair once. The sums sort feature columns separately.
        # No nonlinear function of aligned legs is applied in this path.
        a = self.left(h).index_select(0, layout.left)
        b = self.right(h).index_select(0, layout.right)
        return layout.pool(torch.cat((a, b), 1))

    def joint_sum(self, h, layout):
        a = h.index_select(0, layout.left)
        b = h.index_select(0, layout.right)
        return layout.pool(self.joint(torch.cat((a, b), 1)))

    def step(self, h, x, chosen):
        """chosen contains paid graph indices, already finalized before this call."""
        marg = self.marginal_sum(h, x.marginal)
        if chosen:
            used = x.joint_layout(chosen)
            joint = self.joint_sum(h, used)
            calls = used.left.numel()
        else:
            joint = h.new_zeros((x.P * 9, self.m))
            calls = 0
        channels = torch.cat((marg, joint), 1).view(x.P, -1)
        signal = x.maxima(self.global_score(h)).tanh()
        paid = h.new_tensor([i in chosen for i in x.all])
        shared = torch.stack((signal, paid), 1).index_select(0, x.owner)
        features = torch.cat((h, x.tag, channels, shared), 1)
        return self.norm(h + self.update(features)), calls

    def read(self, h, targets):
        # Apply the scalar head everywhere before selecting any query.
        logits = self.head(h).flatten()
        q = targets.query
        return logits.index_select(0, q.flatten()).view_as(q).mean(dim=2)


class Planner(nn.Module):
    """A sum over the available anonymous histogram followed by relative slot scoring."""
    def __init__(self, cfg, preview):
        super().__init__()
        width, mid = cfg["state"], cfg["hidden"]
        self.preview = preview
        self.embed = mlp(12 if preview else 3, mid, width)
        self.score = mlp(width + 6, mid, 1)

    def forward(self, x, rounds, k):
        val, weights, rows = x.histogram(self.preview)
        source = self.embed(val) * weights[:, None]
        padded = torch.cat([source, source.new_zeros((1, source.size(1)))])
        hist = padded.index_select(0, rows.flatten()).view(*rows.shape, -1).sum(1) / 512
        d = rounds - 1
        u = torch.arange(1, rounds, device=val.device, dtype=val.dtype) / d
        public = torch.stack([u, 1-u, u*(1-u), torch.full_like(u, rounds/24),
                              torch.full_like(u, k/2), torch.full_like(u, float(self.preview))], 1)
        return self.score(torch.cat((hist[:, None].expand(-1, d, -1),
                                     public[None].expand(x.size, -1, -1)), 2)).squeeze(-1)


class Online(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.local = mlp(cfg["state"] + 5, cfg["hidden"], 1)

    def forward(self, x, h, t, rounds, k, remaining):
        controls = h.new_tensor([[rounds/24, t/rounds, float(t == 2), k/2, r/2] for r in remaining])
        scores = self.local(torch.cat((h, controls.index_select(0, x.owner)), 1))
        top = x.maxima(scores)
        return -top if t == 2 else top


def new_models(cfg, method, seed, device, *, frozen=False):
    # Each executor, and both losses for a given router family, start from paired weights.
    torch.manual_seed(seed)
    executor = Executor(cfg).to(device)
    if frozen:
        executor.requires_grad_(False)
        executor.eval()
    policy = None
    if method in LEARNED:
        if method.startswith("online"):
            policy = Online(cfg).to(device)
        else:
            policy = Planner(cfg, method.startswith("preview")).to(device)
    elif method not in FIXED:
        raise ValueError(method)
    return executor, policy


def planner_pick(scores, k, stochastic):
    """Return an unordered mask. For PG retain log P of the ordered sample."""
    if not 0 < k <= scores.size(1):
        raise ValueError(k)
    if not stochastic:
        ids = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :k]
        return torch.zeros_like(scores, dtype=torch.bool).scatter(1, ids, True), None
    taken = torch.zeros_like(scores, dtype=torch.bool)
    logp = scores.new_zeros(scores.size(0))
    for _ in range(k):
        # The mask is never modified in place after entering an autograd operation.
        law = torch.distributions.Categorical(logits=scores.masked_fill(taken, -torch.inf))
        pos = law.sample()
        logp = logp + law.log_prob(pos)
        taken = taken.scatter(1, pos[:, None], True)
    return taken, logp


def clamp(requested, remaining):
    if len(requested) != len(remaining):
        raise ValueError("request batch")
    return tuple(i for i, (want, left) in enumerate(zip(requested, remaining)) if want and left > 0)


def labels_from_words(words, device):
    return torch.tensor([[float(op == "F") for op in w[1:]] for w in words], device=device)


def _mask_to_words(mask):
    return ["W" + "".join("F" if x else "W" for x in row) for row in mask.tolist()]


@dataclass
class Run:
    h: torch.Tensor
    executed: list
    requested: list
    blocked: list
    logits: torch.Tensor | None
    logp: torch.Tensor | None
    decisions_ms: list
    joint_witnesses: list


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def rollout(executor, policy, x, method, rounds, k, *, words=None, teacher=None,
            stochastic=False, clock=False):
    """One action per graph before each update. No query or target object accepted.

    words: fixed interventions only. teacher: evaluation-only diagnostic on
    learned policies. No training or scored policy rollout uses teacher.
    """
    fixed, online = method in FIXED, method.startswith("online")
    if fixed != (words is not None) or fixed != (policy is None) or method not in FIXED + LEARNED:
        raise ValueError("policy/word mismatch")
    if teacher is not None and (fixed or stochastic or torch.is_grad_enabled()):
        raise ValueError("teacher requires separate, gradient-free evaluation diagnostics")
    if stochastic and not method.endswith("_pg"):
        raise ValueError("stochastic actions are reserved for policy-gradient training")
    for supplied in (words, teacher):
        if supplied is not None:
            if len(supplied) != x.size or any(len(w) != rounds or set(w) - set("WF")
                    or (method != "joint" and (w[0] != "W" or w.count("F") > k))
                    for w in supplied):
                raise ValueError("illegal external execution word")
    h = executor.init(x)
    planned = words
    cap = rounds if method == "joint" else k
    remaining = [cap] * x.size
    actual, requests, blocked = [[""] * x.size for _ in range(3)]
    decisions, workload, online_scores = [], [], []
    scores, logp = None, None
    decide_at = 2 if method.startswith("preview") else 1
    for t in range(1, rounds + 1):
        if clock:
            sync(x.device)
            start = time.perf_counter_ns()
        if not fixed and not online and t == decide_at:
            scores = policy(x, rounds, k)
            mask, logp = planner_pick(scores, k, stochastic)
            planned = _mask_to_words(mask)
        if online and t > 1:
            raw = policy(x, h, t, rounds, k, remaining)
            online_scores.append(raw)
            if stochastic:
                law = torch.distributions.Bernoulli(logits=raw)
                draws = law.sample()
                valid = raw.new_tensor([v > 0 for v in remaining])
                term = law.log_prob(draws) * valid
                logp = term if logp is None else logp + term
                want = draws.bool().tolist()
            else:
                want = (raw >= 0).tolist()
        elif planned is not None:
            want = [w[t-1] == "F" for w in planned]
        else:
            want = [False] * x.size
        issue = [w[t-1] == "F" for w in teacher] if teacher is not None else want
        chosen = clamp(issue, remaining)
        for i in x.all:
            requests[i] += "F" if want[i] else "W"
            blocked[i] += "1" if want[i] and remaining[i] == 0 else "0"
            actual[i] += "F" if i in chosen else "W"
            remaining[i] -= int(i in chosen)
        if clock:
            sync(x.device)
            decisions.append((time.perf_counter_ns() - start) / 1e6)
        h, calls = executor.step(h, x, chosen)
        if calls != sum(x.parts[i].left.numel() for i in chosen):
            raise RuntimeError("joint workload mismatch")
        workload.append(calls)
    if online:
        scores = torch.stack(online_scores, dim=1)
    if scores is not None and not bool(torch.isfinite(scores).all().item()):
        raise FloatingPointError("non-finite router scores")
    if any(w.count("F") > cap or (method != "joint" and w[0] != "W") for w in actual):
        raise RuntimeError("execution violated cap")
    if teacher is None and fixed and list(words) != actual:
        raise RuntimeError("external word was not executed")
    return Run(h, actual, requests, blocked, scores, logp, decisions, workload)


def graph_losses(executor, out, y):
    logits = executor.read(out.h, y)
    losses = fn.binary_cross_entropy_with_logits(logits, y.label, reduction="none").mean(1)
    return logits, losses


def objective(out, edge_losses, supervision, baseline, cfg):
    """Minimize edge loss. The policy objective is (loss - prior mean loss) log P."""
    loss = edge_losses.mean()
    if supervision is not None:
        ce = fn.binary_cross_entropy_with_logits(out.logits, supervision)
        loss = loss + cfg["supervision_weight"] * ce
    if out.logp is not None:
        # A previous-batch baseline avoids using the drawn action in its own baseline.
        advantage = edge_losses.detach() - (0.0 if baseline is None else baseline)
        loss = loss + (advantage * out.logp).mean()
        value = float(edge_losses.detach().mean())
        a = cfg["baseline_decay"]
        baseline = value if baseline is None else a * baseline + (1-a) * value
    return loss, baseline
