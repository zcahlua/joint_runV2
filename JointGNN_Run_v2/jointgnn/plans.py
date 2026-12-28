"""Paper design, word arithmetic, and the exact population underlying each run.

All externally recorded positions use physical rounds numbered from one.
Only the transfer formula and fixed suffix generators use suffix coordinates.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from itertools import combinations
from math import comb

FIXED = ("weak", "early", "late", "balanced", "selected", "random", "oracle", "joint")
LEARNED = tuple(f"{family}_{loss}" for family in ("initial", "preview", "online")
                for loss in ("sup", "pg"))
METHODS = FIXED + LEARNED
REGIMES = ("frozen", "refit")
TRACKS = (("uniform", 1), ("uniform", 2), ("gap", 2))
TOPOLOGIES = ("leaf", "tree0", "tree1", "tree2", "tree3")


def seed_for(*identity) -> int:
    """Stable independent integer streams. Never depend on hash randomization."""
    return int.from_bytes(hashlib.sha256(repr(identity).encode("utf8")).digest()[:8], "big") >> 1


@dataclass(frozen=True, order=True)
class Unit:
    track: str
    k: int
    seed: int

    @property
    def key(self):
        return f"{self.track}-k{self.k}-s{self.seed}"


@dataclass(frozen=True)
class Panel:
    D: int
    slack: int = 0
    variant: str = "base"

    @property
    def key(self):
        return f"d{self.D}-s{self.slack}-{self.variant}"

    @property
    def rounds(self):
        return self.D + self.slack


def units(cfg):
    return [Unit(track, k, seed) for track, k in TRACKS for seed in cfg["seeds"]]


def train_depths(unit, cfg):
    return range(5 if unit.track == "gap" else 4, cfg["val_D"])


def demands(unit, D, split):
    if split not in ("train", "val", "test") or (unit.track, unit.k) not in TRACKS:
        raise ValueError((unit, split))
    candidates = list(combinations(range(2, D + 1), unit.k))
    if unit.track == "gap":
        checks = {"train": lambda x: x >= 3, "val": lambda x: x == 2,
                  "test": lambda x: x == 1}
        candidates = [a for a in candidates if checks[split](a[1] - a[0])]
    if not candidates:
        raise ValueError(f"No feasible {split} demands for {unit} at D={D}")
    return tuple(candidates)


def panels(cfg):
    d = cfg["val_D"] + 1
    return ([Panel(d, s) for s in cfg["slacks"]] +
            [Panel(x) for x in cfg["extrapolate"]] +
            [Panel(d, 0, v) for v in cfg["variants"]])


def exact_slots(d, k):
    return combinations(range(1, d + 1), k)


def transfer(slots, d0, d):
    """Round-half-up with exact integer arithmetic, preserving strict order."""
    k = len(slots)
    if (d0 <= k or d < k or any(j < 1 or j > d0 for j in slots)
            or tuple(slots) != tuple(sorted(set(slots)))):
        raise ValueError((slots, d0, d))
    a = d0 - k
    return tuple(i + (2 * (j - i) * (d - k) + a) // (2 * a)
                 for i, j in enumerate(slots, 1))


def as_word(d, slots):
    s = set(slots)
    if len(s) != len(slots) or not s <= set(range(1, d + 1)):
        raise ValueError((d, slots))
    return "W" + "".join("F" if j in s else "W" for j in range(1, d + 1))


def target(D, A, slack=0):
    if any(x > D or x < 2 for x in A) or slack < 0:
        raise ValueError((D, A, slack))
    return as_word(D - 1 + slack, tuple(p - 1 for p in A))


def legal_words(D, k, *, exact=False):
    """Host length D includes the mandatory first W."""
    return tuple(as_word(D - 1, s) for j in (range(k, k + 1) if exact else range(k + 1))
                 for s in exact_slots(D - 1, j))


def covers(D, A, word):
    if set(word) - {"W", "F"}:
        raise ValueError(word)
    matched = 0
    for t, op in enumerate(word):
        if matched + 1 not in A or (op == "F" and t > 0):
            matched += 1
            if matched == D:
                return True
    return False


def balanced(d, k):
    if not 0 <= k <= d:
        raise ValueError((d, k))
    a, r = divmod(d - k, k + 1)
    return tuple(i * (a + 1) + min(r, i) for i in range(1, k + 1))


def fixed_word(method, panel, k, *, A=None, slots=None, d0=None, rng=None):
    d = panel.rounds - 1
    if method == "oracle":
        return target(panel.D, A, panel.slack)
    if method == "joint":
        return "F" * (d + 1)   # out-of-cap endpoint. Every actual call is charged.
    if method == "weak":
        return "W" * (d + 1)
    if method == "early":
        pos = tuple(range(1, k + 1))
    elif method == "late":
        pos = tuple(range(d - k + 1, d + 1))
    elif method == "balanced":
        pos = balanced(d, k)
    elif method == "random":
        pos = rng.sample(range(1, d + 1), k)
    elif method == "selected":
        pos = transfer(slots, d0, d)
    else:
        raise ValueError(method)
    return as_word(d, pos)


def fit_key(regime, method, slots=None):
    if method == "oracle" or (regime == "frozen" and method in FIXED):
        return "supplied"
    if method == "selected":
        return "refit-fixed-" + "-".join(f"{s:02d}" for s in slots)
    return f"{regime}-{method}"


def fits(unit, cfg):
    """Order also gives the dependencies. Any frozen policy loads supplied."""
    yield "refit", "oracle", None
    for regime in REGIMES:
        for method in METHODS:
            if method == "oracle" or (regime == "frozen" and method in FIXED):
                continue
            if method == "selected":
                for beta in exact_slots(cfg["val_D"] - 1, unit.k):
                    yield regime, method, beta
            else:
                yield regime, method, None


def design_rows(cfg):
    for unit in units(cfg):
        val = cfg["val_D"]
        populations = [len(demands(unit, D, "train")) for D in train_depths(unit, cfg)]
        n = sum(populations)
        options = comb(val - 1, unit.k)
        f = len(list(fits(unit, cfg)))
        yield dict(unit=unit.key, train_graphs=n, val_graphs=len(demands(unit, val, "val")),
                   test_graphs=len(demands(unit, val+1, "test")),
                   draws_per_epoch=n, batches_per_epoch=(n + cfg["batch"] - 1) // cfg["batch"],
                   epochs_max=cfg["epochs"], fits=f, refit_candidates=options,
                   test_panels=len(panels(cfg)), policies=len(METHODS), regimes=len(REGIMES),
                   frozen_hindsight_word_graphs=sum(len(legal_words(val+1+s, unit.k)) *
                       len(demands(unit, val+1, "test")) for s in cfg["slacks"]))
