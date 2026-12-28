"""Ragged batches. Never construct a tensor of neural joint messages for inactive graphs."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate

import torch

from .graphs import build_structure, query_rows


@dataclass(frozen=True)
class Local:
    dim: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor
    chunks: dict
    h0: torch.Tensor
    h1: torch.Tensor
    multiplicity: torch.Tensor


def local(g):
    raw = build_structure(g)
    targets, buckets = defaultdict(list), defaultdict(list)
    for slot, first, count in raw.rows:
        width = 1 << (count - 1).bit_length()
        targets[width].append(slot)
        # Extra entries reference the zero row prefixed by pool(), never a real witness.
        buckets[width].append(list(range(first + 1, first + count + 1)) + [0] * (width - count))
    hist, freq = zip(*raw.histogram1)
    chunks = {w: (torch.tensor(targets[w]), torch.tensor(buckets[w])) for w in targets}
    return Local(torch.tensor(raw.distance), torch.tensor(raw.left), torch.tensor(raw.right),
                 chunks, torch.tensor(raw.histogram0, dtype=torch.float32),
                 torch.tensor(hist, dtype=torch.float32), torch.tensor(freq, dtype=torch.float32))


cached = lru_cache(maxsize=512)(local)
query_cache = lru_cache(maxsize=1024)(query_rows)


@dataclass(frozen=True)
class Layout:
    left: torch.Tensor
    right: torch.Tensor
    targets: torch.Tensor
    buckets: tuple
    slots: int

    def pool(self, messages):
        """Sort *each feature independently* before adding. Marginals retain no alignment."""
        padded = torch.cat([messages.new_zeros((1, messages.size(1))), messages], dim=0)
        sums = []
        for idx in self.buckets:
            h = padded.index_select(0, idx.flatten()).view(*idx.shape, -1)
            sums.append(h[:, 0] if idx.size(1) == 1 else h.sort(dim=1).values.sum(dim=1))
        rows = torch.cat(sums, dim=0)
        return messages.new_zeros((self.slots, messages.size(1))).index_copy(0, self.targets, rows)


def layout(parts, offsets, chosen, size, device):
    destinations, groups, ls, rs = defaultdict(list), defaultdict(list), [], []
    first = 0
    for i in chosen:
        p, off = parts[i], offsets[i]
        ls.append(p.left + off)
        rs.append(p.right + off)
        for w, (rows, pos) in p.chunks.items():
            destinations[w].append(rows + 9 * off)
            groups[w].append(torch.where(pos > 0, pos + first, pos))
        first += p.left.numel()
    widths = sorted(groups)
    return Layout(torch.cat(ls).to(device), torch.cat(rs).to(device),
                  torch.cat([torch.cat(destinations[w]) for w in widths]).to(device),
                  tuple(torch.cat(groups[w]).to(device) for w in widths), size * 9)


class Inputs:
    """Anonymous topology and exact support only. No queries, labels, demands or IDs."""

    def __init__(self, parts, device):
        self.parts = parts
        self.size = len(parts)
        self.sizes = tuple(len(p.dim) for p in parts)
        self.device = device
        self.offsets = tuple(accumulate((0,) + self.sizes))[:-1]
        self.P = sum(self.sizes)
        self.all = tuple(range(self.size))
        self.marginal = layout(parts, self.offsets, self.all, self.P, device)
        self._cache = {self.all: self.marginal}
        self.tag = torch.eye(3).index_select(0, torch.cat([p.dim for p in parts])).to(device)
        self.owner = torch.repeat_interleave(torch.arange(self.size), torch.tensor(self.sizes)).to(device)
        self.ranges = torch.tensor([list(range(a, a+n)) + [self.P] * (max(self.sizes)-n)
                                    for a, n in zip(self.offsets, self.sizes)]).to(device)
        self._hist = {}

    def joint_layout(self, chosen):
        if not chosen:
            raise ValueError("no joint update authorized")
        if chosen not in self._cache:
            self._cache[chosen] = layout(self.parts, self.offsets, chosen, self.P, self.device)
        return self._cache[chosen]

    def maxima(self, scalar):
        padded = torch.cat((scalar.flatten(), scalar.new_full((1,), -torch.inf)))
        return padded.index_select(0, self.ranges.flatten()).view_as(self.ranges).max(dim=1).values

    def histogram(self, preview):
        """Used only on the appropriate round. Return descriptor, count, graph rows."""
        if preview not in self._hist:
            if preview:
                vals = torch.cat([p.h1 for p in self.parts])
                desc = torch.cat([torch.eye(3)[vals[:, 0].long()], vals[:, 1:]], 1)
                count = torch.cat([p.multiplicity for p in self.parts])
                lens = [len(p.h1) for p in self.parts]
            else:
                desc = torch.eye(3).repeat(self.size, 1)
                count = torch.cat([p.h0 for p in self.parts])
                lens = [3] * self.size
            starts = list(accumulate([0] + lens))
            rows = torch.tensor([list(range(a, a+n)) + [len(count)] * (max(lens)-n)
                                 for a, n in zip(starts, lens)])
            self._hist[preview] = tuple(x.to(self.device) for x in (desc, count, rows))
        return self._hist[preview]


@dataclass(frozen=True)
class Targets:
    query: torch.Tensor
    label: torch.Tensor


def pack(items, device, *, fresh=False):
    """The returned Targets object is consumed only after the rollout."""
    parts = tuple((local if fresh else cached)(item.g) for item in items)
    inputs = Inputs(parts, device)
    q = []
    for off, item in zip(inputs.offsets, items):
        indices = (query_rows if fresh else query_cache)(item)
        q.append([[off + u, off + v] for u, v in indices])
    targets = Targets(torch.tensor(q, device=device),
                      torch.tensor([x.labels for x in items], dtype=torch.float32, device=device))
    return inputs, targets
