"""Offline coverage ceilings for the base, single-demand population only.

These hindsight optima are computed after inference and never supplied to a head.
"""
from collections import Counter, defaultdict
from jointgnn.core import Pairs
from jointgnn.graphs import build_structure


def ceilings(items, slack, cap=5):
    d=items[0].D
    if slack<0 or any(g.D!=d or len(g.A)!=1 for g in items):
        raise ValueError("Expected one depth and one demand per graph")
    rounds=d+slack
    table=Pairs([g.g for g in items])
    h=table.base
    groups=[]
    n=len(items)
    for t in range(1,min(cap,rounds-1)+1):
        h=table.step(h,"W")
        group=[tuple(sorted(Counter(h[a:b]).items())) for a,b in zip([0]+table.end,table.end)]
        if t==1:
            descriptor=[build_structure(g.g).histogram1 for g in items]
            if any((group[i]==group[j])!=(descriptor[i]==descriptor[j])
                   for i in range(n) for j in range(i)):
                raise ValueError("Planner input disagrees with H1")
        groups.append(group)
        if len(set(group))==n:break

    def parts(ids,t):
        by=defaultdict(list)
        for i in ids:by[groups[t-1][i]].append(i)
        return by.values()

    def hits(ids,slot):
        return sum(items[i].A[0]<=slot<=items[i].A[0]+slack for i in ids)

    def value(ids,t,deadline):
        if t==deadline:
            return max(hits(ids,j) for j in range(t+1,rounds+1))
        return max(hits(ids,t+1),sum(value(c,t+1,deadline) for c in parts(ids,t+1)))

    fixed=max(hits(range(n),j) for j in range(2,rounds+1))
    curve=[sum(value(c,1,t) for c in parts(range(n),1)) for t in range(1,len(groups)+1)]
    if [fixed]+curve!=sorted([fixed]+curve) or curve[-1]>n:
        raise ValueError("Nonmonotone causal coverage bounds")
    return dict(fixed_hits_max=fixed,H1_hits_max=curve[0],H2_hits_max=curve[min(1,len(curve)-1)],
                fixed_ceiling=fixed/n,H1_ceiling=curve[0]/n,H2_ceiling=curve[min(1,len(curve)-1)]/n,
                earliest_full_observed=curve.index(n)+1 if n in curve else None,
                deadline_hits=" ".join(map(str,curve)),last_deadline_computed=len(curve))
