"""Post-fit diagnostics from P5-C training words, with s=0 and one available F."""
from collections import Counter, defaultdict
import re


BLOCK = 100
DEPTHS = range(4, 11)


def summarize(rows, seed, method):
    """Return observed (update block, D, j) cells from one fit's native steps.

    Reached means budget remains just before physical round j. Only online PG
    uses this as the mask for a fresh policy-gradient term at j. Preview has
    already planned its word, and supervised BCE scores every suffix position.
    A batch is counted once in each j it contains. Mixed refers to the entire
    batch containing both hits and misses, so batch counts do not sum over j.
    """
    pg = method.endswith("_pg")
    cells = defaultdict(Counter)
    steps = set()
    for row in rows:
        step, d, n = row["step"], row["D"], row["draws"]
        if row["seed"] != seed or row["method"] != method:
            raise ValueError("Training history crosses fits")
        if step < 1 or step in steps or d not in DEPTHS:
            raise ValueError("Invalid training step or depth")
        steps.add(step)
        start = (step-1)//BLOCK * BLOCK + 1
        keys, words = row["sample_keys"].split(), row["executed"].split()
        if n < 1 or len(keys) != n or len(words) != n:
            raise ValueError(f"Misaligned training draws at step {step}")
        positions = set()
        hits = 0
        for key, word in zip(keys, words):
            match = re.fullmatch(rf"d{d}-a([1-9][0-9]*)-base", key)
            if not match or not 2 <= int(match[1]) <= d:
                raise ValueError(f"Invalid singleton demand at step {step}")
            j = int(match[1])
            if (len(word) != d or word[0] != "W" or set(word) - set("WF")
                    or word.count("F") > 1 or (method.startswith("preview") and "F" not in word)):
                raise ValueError(f"Illegal training word at step {step}")
            call = word.find("F") + 1  # Physical round, or zero for unused.
            cells[start, d, j][call] += 1
            hits += int(call == j)
            positions.add(j)
        mixed = int(0 < hits < n)
        if row.get("hits", hits) != hits or (pg and row.get("pg_mixed", mixed) != mixed):
            raise ValueError(f"Inconsistent training outcomes at step {step}")
        for j in positions:
            counts = cells[start, d, j]
            counts["batches"] += 1
            counts["mixed"] += mixed

    if not steps:
        raise ValueError("Empty training history")
    last = max(steps)
    result = []
    for (start, d, j), counts in sorted(cells.items()):
        premature = sum(counts[t] for t in range(2, j))
        late = sum(counts[t] for t in range(j+1, d+1))
        hit, unused = counts[j], counts[0]
        reached = hit + late + unused
        draws = premature + reached
        result.append(dict(
            seed=seed, method=method, block_start=start, block_end=min(last, start+BLOCK-1),
            D=d, j=j, draws=draws, reached=reached, premature=premature, hit=hit, late=late,
            unused=unused, reach_rate=reached/draws, hit_rate=hit/draws,
            hit_given_reached=hit/reached if reached else None,
            batches=counts["batches"], pg_mixed_batches=counts["mixed"] if pg else None,
            **{f"first_F_{t}": counts[t] for t in range(2, max(DEPTHS)+1)}))
    return result
