"""Unlabelled graphs and separate structural supervision. Standard library only."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from .core import Pairs, edges, graph, require
from .plans import Panel, covers, demands, legal_words

# Rooted non-plane full binary trees with six leaves. Each root gets one link to H1.
A2 = (None, None)
A3 = (None, A2)
A4L = (None, A3)
A4B = (A2, A2)
TREES = ((None, (None, A4L)), (None, (None, A4B)), (A2, A4L), (A3, A3))


def make_graph(D, A, variant="base"):
    if D < 2 or tuple(sorted(set(A))) != A or any(j < 2 or j > D for j in A):
        raise ValueError((D, A))
    m = [None, -2, 2]
    for j in range(2, D + 1):
        pos = m[j - 1]
        m.append(pos + (1 if pos > 0 else -1) * (2 + 2 * (j in A)))
    lo, hi = min(m[1:]), max(m[1:])

    def x(t, bit):
        return 2 * (t - lo) + bit

    n = 2 * (hi - lo + 1)
    links = [(x(t, a), x(t+1, a)) for t in range(lo, hi) for a in range(2)]
    links.extend((x(lo, a), x(hi, b)) for a in range(2) for b in range(2))
    h1 = n
    hub_pairs = [(i, i + 1) for i in range(1, D)] + [(j - 1, j + 1) for j in A]
    for u, v in hub_pairs:
        links.extend((n, x(m[i], b)) for i in (u, v) for b in (0, 1))
        n += 1

    def sprout(root, tree):
        nonlocal n
        child = n
        n += 1
        links.append((root, child))
        if tree is not None:
            for subtree in tree:
                sprout(child, subtree)

    if variant == "leaf":
        sprout(h1, None)
    elif variant in ("tree0", "tree1", "tree2", "tree3"):
        sprout(h1, TREES[int(variant[-1])])
    elif variant != "base":
        raise ValueError(variant)
    return graph(n, links)


def supervision(g):
    """No construction metadata, IDs or attributes. Recompute on every topology."""
    two = {v for v, nei in enumerate(g) if len(nei) == 2}
    B = {v for v, nei in enumerate(g) if len(nei) >= 3 and nei & two}

    def linked(x, y):
        queue, seen = [x], {x}
        for z in queue:
            for u in g[z] - seen:
                if z in two or u in two:
                    queue.append(u)
                    seen.add(u)
        return y in seen

    pairs = tuple((u, v) for u, v in edges(g) if u in B and v in B)
    labels = tuple(int(linked(u, v)) for u, v in pairs)
    require(len(labels) == 4 and sum(labels) == 2, "invalid query set", pairs, labels)
    return pairs, labels


@dataclass(frozen=True)
class Sample:
    D: int
    A: tuple
    variant: str
    g: tuple
    queries: tuple
    labels: tuple

    @property
    def key(self):
        return f"d{self.D}-a{'-'.join(map(str, self.A))}-{self.variant}"


def from_adjacency(D, A, variant, g):
    return Sample(D, A, variant, g, *supervision(g))


@lru_cache(maxsize=2048)
def sample(D, A, variant="base"):
    return from_adjacency(D, A, variant, make_graph(D, A, variant))


def population(unit, panel: Panel, split):
    return [sample(panel.D, a, panel.variant) for a in demands(unit, panel.D, split)]


def permute(item, rng):
    order = list(range(len(item.g)))
    rng.shuffle(order)
    g = graph(len(order), ((order[x], order[y]) for x, y in edges(item.g)))
    other = from_adjacency(item.D, item.A, item.variant, g)
    align = tuple(other.queries.index(tuple(sorted((order[x], order[y])))) for x, y in item.queries)
    require(tuple(other.labels[j] for j in align) == item.labels, "label permutation")
    return other, align


@dataclass(frozen=True)
class Structure:
    """For a single graph. Query rows are deliberately kept out of this object."""
    distance: tuple
    left: tuple
    right: tuple
    rows: tuple
    histogram0: tuple
    histogram1: tuple


def build_structure(g):
    table = Pairs([g])
    left, right, rows = [], [], []
    histogram1 = Counter()
    for p, (h, row) in enumerate(zip(table.dim, table.groups)):
        counts = [0] * 9
        for r, matches in row:
            counts[r] = len(matches)
            rows.append((p * 9 + r, len(left), len(matches)))
            for l, rr in matches:
                left.append(l)
                right.append(rr)
        # Initial colours in channel (p,q) are the constants p and q.
        # Thus distance plus all nine counts is an exact C1 descriptor.
        histogram1[(h, *counts)] += 1
    return Structure(table.dim, tuple(left), tuple(right), tuple(rows),
                     tuple(table.dim.count(h) for h in range(3)), tuple(sorted(histogram1.items())))


def query_rows(item):
    indices = Pairs([item.g]).index[0]
    return tuple((indices[u, v], indices[v, u]) for u, v in item.queries)


def symbolic_success(item, *, words=None):
    """Check all opposite-label pairs by exact symbolic refinement, sharing prefixes."""
    words = words or legal_words(item.D, len(item.A))
    table = Pairs([item.g])
    ids = [table.index[0][q] for q in item.queries]
    trie, result = {}, {}
    for word in words:
        node = trie
        for op in word:
            node = node.setdefault(op, {})
        node["end"] = word

    def walk(node, c):
        if "end" in node:
            bins = [set(), set()]
            for idx, y in zip(ids, item.labels):
                bins[y].add(table.key(c, idx))
            word = node["end"]
            result[word] = dict(separable=bins[0].isdisjoint(bins[1]),
                                embedding=covers(item.D, item.A, word),
                                classes=len(bins[0] | bins[1]))
        for op in ("W", "F"):
            if op in node:
                walk(node[op], table.step(c, op))
    walk(trie, table.base)
    require(set(result) == set(words), "incomplete symbolic panel")
    return result
