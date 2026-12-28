"""Exact bounds for one eligible panel at b=1, with optional W-histogram keys.

This is a calculation kernel, not an archive validator or experiment runner.
It never opens a ZINC file. Supply pre-authorized eligible records from ONE
fixed split and variant, after checking the input and protocol receipts.
An optional history list contains H_1...H_{D-1}, in a common alphabet.
"""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import csv,json

def require(test, why):
    if not test: raise ValueError(why)

def calculate(rows, D=6, histories=None):
    require(D>=2 and len(rows)>0,'empty panel or invalid D')
    words=['W'*D]+['W'*(q-1)+'F'+'W'*(D-q) for q in range(2,D+1)]
    n=len(rows)
    U=[]; initial=[]; topology=[]
    for row in rows:
        require(row.get('status')=='eligible' and type(row['q'])==int and row['q']>0,'need eligible rows')
        values=[row['separated'][w] for w in words]
        require(all(type(x)==int and 0<=x<=row['q'] for x in values),'invalid count')
        require(min(values)>=values[0],'all-W projection violated')
        U.append([F(x,row['q']) for x in values])
        v,m,ps=row['n'],row['edges'],row['support']
        require(0<=v+2*m<=ps<=v*v and row['topology'] is not None,'invalid support or topology')
        initial.append((v,2*m,ps-v-2*m))
        topology.append(row['topology'])
    def part(ids,keys):
        cells=defaultdict(list)
        for i in ids:cells[keys[i]].append(i)
        return list(cells.values())
    def value(cell,q):
        return sum(U[i][q] for i in cell)
    def by_key(keys):
        return sum(max(value(c,q) for q in range(D)) for c in part(range(n),keys))/n
    def refines(fine,coarse):
        return all(len({coarse[i] for i in c})==1 for c in part(range(n),fine))
    require(refines(topology,initial),'equal topology with inconsistent initial counts')
    B=sum(u[0] for u in U)/n
    S=by_key([None]*n)
    I=by_key(initial)
    T=by_key(topology)
    G=sum(max(u) for u in U)/n
    require(B<=S<=I<=T<=G,'bound ordering failed')
    out=dict(graphs=n,B=B,S=S,I=I,T=T,G=G,delta=G-S,upper_online_minus_first=T-I,
             graphs_with_joint_gain=sum(max(u)>u[0] for u in U),
             graphs_with_position_effect=sum(max(u[1:])>min(u[1:]) for u in U),
             topology_groups=len(set(topology)),initial_groups=len(set(initial)))
    if histories is not None:
        require(len(histories)==n and all(len(h)==D-1 for h in histories),'history length mismatch')
        keys=[initial]+[[h[t] for h in histories] for t in range(D-1)]
        for t in range(1,D):
            require(refines(keys[t],keys[t-1]),'missing retention, use full prefix keys')
            require(refines(topology,keys[t]),'history separates isomorphic inputs')
        def solve(ids,t,deadline):
            # At the end of t W steps, column t means F in slot t+1.
            if t==deadline:
                return max(value(ids,u) for u in [0]+list(range(t,D)))
            wait=sum(solve(c,t+1,deadline) for c in part(ids,keys[t+1]))
            return max(value(ids,t),wait)
        curve=[sum(solve(c,1,t) for c in part(range(n),keys[1]))/n for t in range(1,D)]
        require(curve[0]==by_key(keys[1]) and [I]+curve+[T]==sorted([I]+curve+[T]),'DP bounds failed')
        out.update(P=curve[0],O=curve[-1],curve=curve,online_minus_first=curve[-1]-curve[0])
    elif T==I:
        out.update(P=I,O=I,online_minus_first=F(0))
    return out

def selfcheck():
    # Abstract score matrices below exercise the DP. No claim about molecules.
    def toy(values,top,n=4):
        word=['WWW','WFW','WWF']
        return dict(status='eligible',q=1,separated=dict(zip(word,values)),
                    topology=top,n=n,edges=3,support=14)
    a=toy([0,1,0],1); b=toy([0,0,1],2); c=toy([0,0,1],1)
    g=calculate([a,b],3,[('A',1),('A',2)])
    # In round 2, deciding at t=2 already forfeits the earlier call.
    require(g['G']==1 and g['P']==g['O']==F(1,2),'missed early call test')
    same=calculate([a,c],3)
    require(same['O']==same['T']==F(1,2) and same['G']==1,'isomorphic test')
    zero=calculate([a,a],3)
    require(zero['S']==1 and zero['B']==0 and zero['delta']==0,'common useful schedule test')
    try:
        calculate([a,c],3,[('A',1),('A',2)])
    except ValueError: pass
    else: raise AssertionError('failed to reject a spurious split')
    # The portable package builds positive controls directly from synthetic
    # adjacency in test_real_engine. No P4 archive or external path is used.
    controls={}
    # Independently compare every binary reward assignment on a small filtration
    # with all deterministic decisions at the common node and its two children.
    from itertools import product
    total=0
    for bits in product((0,1),repeat=9):
        data=[]
        for i in range(3):
            data.append(dict(status='eligible',n=4,edges=3,support=14,topology=i,q=1,
                             separated=dict(zip(['WWWW','WFWW','WWFW','WWWF'],[0,*bits[3*i:3*i+3]]))))
        rows_out=calculate(data,4,[('X',0,0),('X',0,1),('X',1,2)])
        score=max(sum(bits[3*i+(0 if first else 1 if after[i//2] else 2)] for i in range(3))
                  for first in [0,1] for after in product((0,1),repeat=2))
        require(rows_out['O']==F(score,3),'explicit tree comparison')
        total+=1
    return dict(scope='synthetic only',controls=controls,three_graph_score_matrices=total,
                same_topology_test=same,common_gain_test=zero,missed_early_test=g)
if __name__=='__main__':
    print(json.dumps(selfcheck(),default=str,indent=2))
