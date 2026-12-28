"""Exact ordered pair refinement, distance-only initialization.
No training, third-party package or user data. All graph IDs are for enumeration.
"""
from collections import deque


def require(ok, *why):
    if not ok:
        raise AssertionError(why)


def graph(n, edges):
    g = [set() for _ in range(n)]
    for i,j in edges:
        require(i != j and 0 <= min(i,j) and max(i,j) < n, "non-simple",i,j)
        g[i].add(j)
        g[j].add(i)
    return tuple(frozenset(a) for a in g)


def edges(g):
    return [(i,j) for i,s in enumerate(g) for j in sorted(s) if i<j]


def components(g):
    unseen=set(range(len(g)))
    while unseen:
        v=min(unseen)
        comp={v}
        q=[v]
        for w in q:
            for u in g[w]-comp:
                q.append(u)
                comp.add(u)
        yield comp
        unseen-=comp


def distance(g,s,cap=None):
    d={s:0}
    q=deque([s])
    while q:
        v=q.popleft()
        if cap is not None and d[v]>=cap:
            continue
        for w in g[v]:
            if w not in d:
                d[w]=d[v]+1
                q.append(w)
    return d


def cycles(g,cap=6):
    def go(path):
        a=path[0]
        v=path[-1]
        if len(path)>=3 and a in g[v] and path[1]<v:
            yield path
        if len(path)<cap:
            for w in sorted(g[v]):
                if w>a and w not in path:
                    yield from go(path+(w,))
    for a in range(len(g)):
        yield from go((a,))


def classify(g):
    c=list(cycles(g))
    def disjoint(k):
        used=set()
        for a in c:
            if len(a)>k: continue
            for x,y in zip(a,a[1:]+a[:1]):
                e=min(x,y),max(x,y)
                if e in used:return False
                used.add(e)
        return True
    return (disjoint(5),disjoint(6),not c)


def intern(rows):
    """Exact equality of records. Names in first occurrence order."""
    t={}
    return tuple(t.setdefault(x,len(t)) for x in rows)


def project(a,b):
    """First inconsistent image, or None if a determines b."""
    require(len(a)==len(b))
    m={}
    for i,s in enumerate(a):
        j=m.setdefault(s,i)
        if b[i]!=b[j]:
            return j,i
    return None


class Pairs:
    def __init__(self,gs):
        """Colours are shared over the disjoint union. Rows of a channel stay ordered."""
        self.gs=gs
        self.pairs=[]
        self.dim=[]
        self.diags=[]
        self.edge=[]
        self.far=[]
        self.groups=[]
        self.index=[]
        self.end=[]
        self.rev=[]
        for i,g in enumerate(gs):
            d=[distance(g,x,2) for x in range(len(g))]
            ids={}
            for x,ds in enumerate(d):
                for y in sorted(ds):
                    j=len(self.pairs)
                    ids[x,y]=j
                    self.pairs.append((i,x,y))
                    h=ds[y]
                    self.dim.append(h)
                    (self.diags,self.edge,self.far)[h].append(j)
            self.index.append(ids)
            for x,y in ids:
                self.rev.append(ids[y,x])
                entries={}
                for w,p in d[x].items():
                    q=d[y].get(w)
                    if q is not None:
                        entries.setdefault(3*p+q,[]).append((ids[x,w],ids[w,y]))
                self.groups.append(tuple((r,tuple(legs)) for r,legs in sorted(entries.items())))
            self.end.append(len(self.pairs))
        self.base=intern(self.dim)
        self.dim=tuple(self.dim)

    def step(self,c,action):
        require(action in ("W","F"))
        def weak(rows):
            return tuple((r,tuple(sorted(c[l] for l,_ in pp)),
                            tuple(sorted(c[m] for _,m in pp))) for r,pp in rows)
        def strong(rows):
            return tuple((r,tuple(sorted((c[l],c[m]) for l,m in pp))) for r,pp in rows)
        obs=weak if action=="W" else strong
        return intern((v,obs(q)) for v,q in zip(c,self.groups))

    def execute(self,word):
        z=self.base
        for a in word:
            z=self.step(z,a)
        return z

    def close(self,c,act):
        counts=[len(set(c))]
        while True:
            nxt=self.step(c,act)
            counts.append(len(set(nxt)))
            if nxt==c:return c,counts
            require(counts[-1]>counts[-2],"retention",counts)
            c=nxt

    def key(self,c,j):
        return tuple(sorted((c[j],c[self.rev[j]])))

    def implication(self,src,dst,ix=None):
        if ix is None:return project(src,dst)
        witness=project([src[i] for i in ix],[dst[i] for i in ix])
        return tuple(ix[i] for i in witness) if witness else None

    def report(self,bad):
        if not bad:return None
        return [(i,x,y,len(self.gs[i]),edges(self.gs[i])) for i,x,y in
                (self.pairs[j] for j in bad)]

    def check(self,a,b,mask=None,where=""):
        p=self.implication(a,b,mask)
        require(p is None,where,self.report(p))
