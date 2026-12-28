"""Natural panels use held-out edge attributes only in the scoring step."""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import json

import panels
from common import atomic, atomic_csv, atomic_json, digest, read_json, sha256
from real_engine import analyze, _ratio
from decimal import Decimal


def exact(text):
    # Only internal ratios produced by the exact engine, never user input.
    values = [int(Decimal(n)) for n in text.split("/")]
    return Fraction(*values)


def _zinc(opts, split):
    if opts.trusted_pyg is not None:
        return panels.zinc_pyg(opts.trusted_pyg, split)
    path = opts.data if split == opts.split else opts.train_data or opts.data
    return panels.zinc_json(path,split,opts.pilot)


def load(opts):
    if opts.dataset == "ZINC":
        if opts.target not in (None,"edge") or opts.split=="collection":
            raise ValueError("ZINC uses edge labels and train, val or test")
        if (opts.data is None) == (opts.trusted_pyg is None):
            raise ValueError("Pass exactly one of --data (v1 or one split) and --trusted-pyg")
        if opts.limit and not opts.pilot:
            raise ValueError("Subsampling ZINC requires --pilot")
        if opts.split=='test' and opts.pilot:
            raise ValueError("Pilot mode never uses the test split")
        task="edge"
        rows,source=_zinc(opts,opts.split)
    else:
        if opts.data is None or opts.trusted_pyg or opts.split!='collection':
            raise ValueError("For TU use --data RAW_DIRECTORY --split collection")
        task=opts.target or {'PROTEINS':'node-equal','COLLAB':'all-pairs','MUTAG':'edge'}[opts.dataset]
        rows,source=panels.tu(opts.data,opts.dataset,task)
    subset,drops=panels.select(rows,opts.max_nodes,opts.max_pairs,opts.max_rows,opts.limit,opts.sample_seed)
    if opts.dataset=='ZINC' and not opts.pilot and drops:
        raise ValueError(f"ZINC cannot drop graphs for resource limits: {drops}. Review memory limits.")
    train=[]
    if opts.exclude_train:
        if opts.dataset!='ZINC' or opts.split=='train':
            raise ValueError("--exclude-train applies to ZINC val or test only")
        train,source['train_for_overlap']=_zinc(opts,'train')
    if opts.split=='val' and opts.dataset=='ZINC':
        prefix='zinc-val'
    else:
        prefix=opts.dataset.lower()+'-'+opts.split
    if opts.pilot:prefix+="-pilot"
    if opts.exclude_train:prefix+="-nonoverlap"
    label=prefix+'-'+task+f"-D{opts.depth}"
    signature=dict(dataset=opts.dataset,split=opts.split,target=task,depth=opts.depth,
                   exclude_train=opts.exclude_train,limit=opts.limit,
                   sample_seed=opts.sample_seed,max_nodes=opts.max_nodes,max_rows=opts.max_rows,
                   max_pairs=opts.max_pairs,pilot=opts.pilot)
    source['selected_sha256']=digest(subset)
    # Only explicit collection analyses may use deterministic resource screening.
    return label,signature,source,subset,train,drops


def structure_descriptors(row):
    adj=[set() for _ in range(row["n"])]
    for x,y in row["edges"]:
        adj[x].add(y)
        adj[y].add(x)
    triangles=sum(len(adj[x]&adj[y]) for x,y in row["edges"])//3
    common=Counter()
    for neighbors in adj:
        for x in neighbors:
            for y in neighbors:
                if x<y:common[x,y]+=1
    fours=sum(c*(c-1)//2 for c in common.values())//2
    return dict(mean_degree=2*len(row["edges"])/row["n"],triangles=triangles,four_cycles=fours)


def score(folder,signature,source,subset,train,drops,validation=None):
    import networkx as nx
    groups=panels.classes(train+subset)
    train_groups=set(groups[:len(train)])
    seen=0
    eligible=[]
    inventory=[]
    for row,gid in zip(subset,groups[len(train):]):
        if gid in train_groups:
            seen+=1
            state="overlap"
        elif len(set(k for k in row['labels'] if k is not None))<2:
            state="empty"
        else:
            eligible.append(dict(row,topology=gid))
            state="eligible"
        inventory.append(dict(id=row["id"],topology=gid,status=state,n=row["n"],edges=len(row["edges"]),
                              **structure_descriptors(row)))
    totals=Counter(v['status'] for v in inventory)
    counts=dict(input=source['records'],screened_out=sum(drops.values()),removed_overlap=seen,
                empty_Q=totals["empty"],eligible=len(eligible))
    if counts['input']!=sum(v for k,v in counts.items() if k!='input'):
        raise RuntimeError('Denominator mismatch')
    atomic_json(folder/'population.json',dict(counts=counts,exclusions=drops,source=source))
    if inventory:atomic_csv(folder/'inventory.csv',inventory)
    if not eligible:
        raise ValueError('No eligible graph after exclusions. See population.json. Scores are undefined.')
    result=analyze(eligible,signature['depth'],max_pairs=signature["max_pairs"],
                   max_rows=signature["max_rows"],progress=lambda s:print(s,flush=True))
    detail=result.pop("rows")
    with atomic(folder/'rows.jsonl') as f:
        for row in detail:
            f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    # Lexicographic tie break as in v1. Fit the shared word only on validation.
    result['best_shared_word']=min(result['best_shared_words'])
    if validation is not None:
        word=validation['best_shared_word']
        result['validation_word']=word
        result['validation_word_on_test']=result['per_word'][word]['mean']
    active=[g for g in inventory if g["status"]=="eligible"]
    shape=dict(mean_nodes=sum(g["n"] for g in active)/len(active),
               mean_degree=sum(g["mean_degree"] for g in active)/len(active),
               with_triangle=sum(g["triangles"]>0 for g in active),
               with_four_cycle=sum(g["four_cycles"]>0 for g in active))
    result["eligible_structure"]=shape
    result['counts']=counts
    result['exclusions']=drops
    result['networkx']=str(nx.__version__)
    result['settings']=signature
    result['source']=source
    result['O_minus_P']=result['online_minus_first']
    result['components']={}
    for a,b in zip("BSIPOT","SIPOTG"):
        result['components'][b+'-'+a]=_ratio(exact(result[b])-exact(result[a]))
    metrics={k:result[k] for k in ['B','S','I','P','O','T','G','delta','O_minus_P','upper_online_minus_first']}
    flat={**signature,**counts,**shape,**{k+'_exact':v for k,v in metrics.items()},
          **{k:float(exact(v)) for k,v in metrics.items()},
          **{k:result[k] for k in ('topology_groups','initial_groups','graphs_with_position_effect',
                                   'graphs_with_joint_gain','best_shared_word')}}
    for k in ('validation_word','validation_word_on_test'):
        if k in result:flat[k]=result[k]
    flat.update({"H1_"+k:v for k,v in result["collisions"]["H1"].items()})
    atomic_csv(folder/'bounds.csv',[flat])
    atomic_csv(folder/'deadlines.csv',[dict(t=t,value_exact=v,value=float(exact(v)))
                                      for t,v in enumerate(result['curve'],1)])
    atomic_json(folder/'panel.json',result)
    print("Exact panel",counts,metrics,flush=True)
    return dict(counts=counts,metrics=metrics,conditioned_on_labels=True)
