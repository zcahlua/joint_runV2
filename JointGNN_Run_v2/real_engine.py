"""Exact graph-uniform separation bounds for one eligible, fixed CPU panel.

The caller supplies unlabelled topology classes certified by isomorphism. Only
the scoring routine sees edge labels. The all-W word and each legal placement
of one F after the first W are evaluated on the full ordered distance-2 support.
"""
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction

from e4_bounds import calculate
from jointgnn.core import Pairs, graph


def _ratio(value):
    # Real panels can have LCMs longer than Python's int -> str digit limit.
    try:
        return str(value)
    except ValueError:
        return f"{Decimal(value.numerator)}/{Decimal(value.denominator)}"


def _guard(g, uid, max_pairs, max_rows):
    """Count support and ordered (x,w,y) witness triples before building Pairs."""
    balls = []
    support = 0
    for x, ns in enumerate(g):
        ball = {x, *ns}
        for y in ns:
            ball.update(g[y])
        support += len(ball)
        if support > max_pairs:
            raise ValueError(f"{uid}: support exceeds max_pairs={max_pairs}")
        balls.append(ball)
    # One diagonal contributes |B2(x)|. Off-diagonal intersections are symmetric.
    triples = support
    for x, ball in enumerate(balls):
        for y in ball:
            if x < y:
                triples += 2 * len(ball & balls[y])
        if triples > max_rows:
            raise ValueError(f"{uid}: ordered witness triples exceed max_rows={max_rows}")
    return support, triples


def _weak(table, previous, alphabet):
    """Use the same alphabet across every graph still in one history class."""
    if previous is None:
        # Within channel (p,q) the first leg colours are exactly p and q.
        keys = ((d, tuple((r, len(legs)) for r, legs in channels))
                for d, channels in zip(table.dim, table.groups))
    else:
        def observe(channels):
            return tuple((r, tuple(sorted(previous[l] for l, _ in legs)),
                          tuple(sorted(previous[m] for _, m in legs)))
                         for r, legs in channels)

        keys = ((v, observe(ch)) for v, ch in zip(previous, table.groups))
    return tuple(alphabet.setdefault(k, len(alphabet)) for k in keys)


def _counts(table, scored, q, depth):
    """Integer numerators in order all-W, F in slot 2, ..., F in slot D."""
    def count(colors):
        total, same = Counter(), Counter()
        separated = q
        for j, y in scored:
            key = table.key(colors, j)
            separated -= total[key] - same[key, y]
            total[key] += 1
            same[key, y] += 1
        return separated

    # The first W can be evaluated by channel counts. Within a graph the
    # numerical names, like Pairs.step, follow first occurrence order.
    weak = [None, _weak(table, None, {})]
    if count(weak[1]) == q:
        return [q] * depth
    while len(weak) <= depth:
        nxt = table.step(weak[-1], "W")
        if nxt == weak[-1]:
            break
        weak.append(nxt)
    base = count(weak[-1])
    values = [base] * depth
    if base == q:  # Every single-F word refines all-W at this depth.
        return values
    for t in range(1, min(depth, len(weak))):
        c = table.step(weak[t], "F")
        if c == weak[min(t + 1, len(weak) - 1)]:
            continue
        if t == len(weak) - 1:
            # The W prefix is fixed from t onward. Each later placement of F
            # uses this same state followed by a shorter W suffix.
            for slot in range(depth - 1, t - 1, -1):
                values[slot] = count(c)
                if slot == t:
                    break
                nxt = table.step(c, "W")
                if nxt == c:
                    values[t:slot] = [values[slot]] * (slot - t)
                    break
                c = nxt
        else:
            for _ in range(depth - t - 1):
                nxt = table.step(c, "W")
                if nxt == c:
                    break
                c = nxt
            values[t] = count(c)
    return values


def _score(item, words, max_pairs, max_rows, h1_keys):
    uid, n, edges, labels = (item[k] for k in ("id", "n", "edges", "labels"))
    if type(n) is not int or n < 1 or type(item["topology"]) not in (int, str):
        raise ValueError(f"{uid}: invalid n or topology")
    if n + 2 * len(edges) > max_pairs:
        raise ValueError(f"{uid}: support exceeds max_pairs={max_pairs}")
    if len(edges) != len(labels) or any(y is not None and type(y) is not int for y in labels):
        raise ValueError(f"{uid}: need one integer or None per edge")
    if any(type(u) is not int or type(v) is not int or not 0 <= u < v < n for u, v in edges):
        raise ValueError(f"{uid}: need undirected edges 0 <= u < v < n")
    freq = Counter(y for y in labels if y is not None)
    m = sum(freq.values())
    q = (m * m - sum(v * v for v in freq.values())) // 2
    if not q:
        raise ValueError(f"{uid}: no unlike-label pairs of scored edges")
    g = graph(n, edges)
    if sum(map(len, g)) != 2 * len(edges):
        raise ValueError(f"{uid}: duplicate undirected edge")
    support, triples = _guard(g, uid, max_pairs, max_rows)
    table = Pairs([g])
    if support != len(table.base):
        raise RuntimeError(f"{uid}: inconsistent ordered support")
    scored = [(table.index[0][u, v], y) for (u, v), y in zip(edges, labels) if y is not None]
    # The distance and nine channel counts form an exact H1 descriptor.
    # Retain occupancy even when no later history needs to be evaluated.
    descriptors=Counter((d,tuple((r,len(legs)) for r,legs in channels))
                        for d,channels in zip(table.dim,table.groups))
    h1_cell=h1_keys.setdefault(tuple(sorted(descriptors.items())),len(h1_keys))
    counts = _counts(table, scored, q, len(words))
    return dict(id=uid, status="eligible", topology=item["topology"], n=n, edges=len(edges),
                scored_edges=m, h1_cell=h1_cell, support=support, ordered_triples=triples, q=q,
                separated=dict(zip(words, counts)), history=None)


def _partition(ids, key):
    groups = defaultdict(list)
    for i in ids:
        groups[key(i)].append(i)
    return list(groups.values())


def _collisions(cells, rows):
    """Pairs here refer to two distinct graph records in the same cell."""
    pairs = mixed = mixed_cells = 0
    for cell in cells:
        if len(cell) < 2:
            continue
        sizes = Counter(rows[i]["topology"] for i in cell)
        pairs += len(cell) * (len(cell) - 1) // 2
        mixed += (len(cell)**2 - sum(s * s for s in sizes.values())) // 2
        mixed_cells += len(sizes) > 1
    return dict(groups=len(cells), collision_groups=sum(len(c) > 1 for c in cells),
                graphs_in_collisions=sum(len(c) for c in cells if len(c) > 1),
                graph_pairs=pairs, mixed_topology_groups=mixed_cells,
                mixed_topology_pairs=mixed)


def _conflict(cell, rows, words):
    # I_cell = T_cell iff some single word is optimal in every topology
    # subgroup. Records in one topology may have different labels or masks.
    shared = set(words)
    for group in _partition(cell, lambda i: rows[i]["topology"]):
        if len(group) == 1:
            values = rows[group[0]]["separated"]
        else:
            values = {w: sum(Fraction(rows[i]["separated"][w], rows[i]["q"])
                             for i in group) for w in words}
        best = max(values.values())
        shared.intersection_update(w for w, v in values.items() if v == best)
        if not shared:
            return True
    return False


def _histories(graphs, rows, cell, refined):
    """Resolve exact H_t equality, one conflicting H_0 class at a time.

    W retains the previous colour, so different parent classes can never
    merge. Within a parent, intern the full observations jointly. Only one
    representative per certified topology needs refinement. A one-topology
    cell stays intact forever by isomorphism and retention.
    """
    copies = _partition(cell, lambda i: rows[i]["topology"])
    representatives = [c[0] for c in copies]
    histories = {i: [] for i in representatives}
    active, colors = [representatives], {}
    for t in range(len(refined)):
        children = []
        for group in active:
            if len(group) == 1:
                children.append(group)
                continue
            alphabet, buckets = {}, defaultdict(list)
            for i in group:
                item = graphs[i]
                # This graph passed the exact per-graph guards during scoring.
                table = Pairs([graph(item["n"], item["edges"])])
                c = _weak(table, colors.get(i), alphabet)
                del table
                colors[i] = c
                buckets[tuple(sorted(Counter(c).items()))].append(i)
                refined[t] += 1
            children.extend(buckets.values())
        for child in children:
            for i in child:
                histories[i].append(child[0])
            if len(child) == 1:
                colors.pop(child[0], None)
        active = children
    for group in copies:
        for i in group:
            rows[i]["history"] = histories[group[0]]


def analyze(graphs, depth, *, max_pairs=250000, max_rows=3000000, progress=None):
    """Return JSON-ready exact bounds and per-record counts for one panel.

    Input fields are id, n, edges (u<v), labels (aligned integers or None),
    and topology (an exact unlabelled isomorphism class). Fractions are strings.
    Budget violations fail the panel. No graph is silently dropped.
    """
    if not graphs or type(depth) is not int or depth < 2:
        raise ValueError("need an eligible panel and integer depth >= 2")
    if any(type(v) is not int or v < 1 for v in (max_pairs, max_rows)):
        raise ValueError("max_pairs and max_rows must be positive integers")
    ids = [g["id"] for g in graphs]
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("need unique nonempty graph IDs")
    words = ["W" * depth] + ["W" * t + "F" + "W" * (depth - t - 1) for t in range(1, depth)]
    rows = []
    n = len(graphs)
    h1_keys={}
    for i, item in enumerate(graphs, 1):
        rows.append(_score(item, words, max_pairs, max_rows, h1_keys))
        if progress and (i == 1 or i % 100 == 0 or i == n):
            progress(f"D={depth} scored {i}/{n} graphs")
    panel = calculate(rows, depth)
    initial = _partition(range(n), lambda i: (rows[i]["n"], rows[i]["edges"], rows[i]["support"]))
    topologies = _partition(range(n), lambda i: rows[i]["topology"])
    h1 = _partition(range(n), lambda i: rows[i]["h1_cell"])
    if any(len({rows[i]["h1_cell"] for i in cell})!=1 for cell in topologies):
        raise RuntimeError("Topology group has inconsistent H1")
    conflicts = [c for c in initial if len(c) > 1 and _conflict(c, rows, words)]
    if bool(conflicts) != (panel["I"] < panel["T"]):
        raise RuntimeError("inconsistent topology conflict test")

    # Each H0 cell can be optimized independently. Unexamined cells contribute
    # exactly I_cell = T_cell at every deadline, with no invented histories.
    curve = [panel["I"] * n] * (depth - 1)
    refined = [0] * (depth - 1)
    for j, cell in enumerate(conflicts, 1):
        if progress:
            progress(f"D={depth} resolving H0 conflict {j}/{len(conflicts)} ({len(cell)} graphs)")
        _histories(graphs, rows, cell, refined)
        part = calculate([rows[i] for i in cell], depth, [rows[i]["history"] for i in cell])
        for t, score in enumerate(part["curve"]):
            curve[t] += len(cell) * (score - part["I"])
    curve = [v / n for v in curve]
    chain = [panel[k] for k in ("B", "S", "I")] + curve + [panel["T"], panel["G"]]
    if chain != sorted(chain):
        raise RuntimeError("deadline ordering failed")
    direct = sum(max(sum(Fraction(rows[i]["separated"][w],rows[i]["q"]) for i in cell)
                     for w in words) for cell in h1)/n
    if direct != curve[0]:
        raise RuntimeError("Planner value failed direct H1 check")
    panel.update(P=curve[0], O=curve[-1], online_minus_first=curve[-1] - curve[0])
    out = {k: _ratio(v) if isinstance(v, Fraction) else v for k, v in panel.items()}
    resolved = [i for cell in conflicts for i in cell]
    history_stats = []
    for t, count in enumerate(refined):
        if resolved:
            groups = _partition(resolved, lambda i: rows[i]["history"][t])
            history_stats.append(dict(t=t + 1, representatives_refined=count,
                                      **_collisions(groups, rows)))
    per_word = {}
    best = [max(r["separated"].values()) for r in rows]
    for w in words:
        nums = [r["separated"][w] for r in rows]
        mean = sum(Fraction(v, r["q"]) for v, r in zip(nums, rows)) / n
        per_word[w] = dict(mean=_ratio(mean), separated=sum(nums),
                           graphs_best=sum(v == b for v, b in zip(nums, best)),
                           graphs_above_B=sum(v > r["separated"][words[0]] for v, r in zip(nums, rows)))
    ties = Counter(sum(v == b for v in r["separated"].values()) for r, b in zip(rows, best))
    out.update(D=depth, curve=list(map(_ratio, curve)), q_total=sum(r["q"] for r in rows),
               best_shared_words=[w for w in words if per_word[w]["mean"] == out["S"]],
               best_word_count_histogram={str(k): v for k, v in sorted(ties.items())},
               per_word=per_word, rows=rows,
               collisions=dict(H0=_collisions(initial, rows), H1=_collisions(h1,rows), topology=_collisions(topologies, rows)),
               histories=dict(scope="conflicting_H0_cells", graphs=len(resolved),
                              topology_groups=len({rows[i]["topology"] for i in resolved}),
                              initial_groups=len(conflicts), graphs_by_I_eq_T=n - len(resolved),
                              rounds=history_stats))
    return out
