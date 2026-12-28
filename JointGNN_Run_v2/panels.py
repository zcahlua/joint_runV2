"""Offline readers. Task attributes are held out until structural scoring."""
from __future__ import annotations
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from common import digest, read_json, sha256

SIZES = {"train":10000, "val":1000, "test":1000}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def unique_keys(items):
    out = {}
    for k,v in items:
        need(k not in out, "Duplicate JSON key")
        out[k] = v
    return out


def collapsed(n, arcs, require_reverse=True, allow_loops=False):
    """Validate and collapse directed copies, reporting discarded TU loops."""
    labels = {}
    dirs = set()
    loops = 0
    need(type(n) is int and n>0, "Expected a positive node count")
    for row in arcs:
        need(len(row)==3 and all(type(v) is int for v in row),"Expected integer (u,v,label)")
        x,y,a = row
        need(0<=x<n and 0<=y<n, "Invalid endpoint")
        if x==y:
            need(allow_loops, "Self-loop in input")
            loops+=1
            continue
        need((x,y) not in dirs, "Repeated directed edge")
        dirs.add((x,y))
        edge=min(x,y),max(x,y)
        need(labels.setdefault(edge,a)==a,"Inconsistent edge labels")
    if require_reverse:
        need(all((y,x) in dirs for x,y in dirs),"Missing reverse edge")
    edges=sorted(labels)
    return edges,[labels[e] for e in edges],loops


def zinc_row(row, split):
    need(isinstance(row,dict) and row.get("split")==split,
         "Unexpected split. Use the correct split file or the original ordered v1 export.")
    uid=row.get("id")
    need(isinstance(uid,str) and uid.strip(),"Missing example ID")
    arcs=row.get("edges")
    need(isinstance(arcs,list) and all(isinstance(v,(list,tuple)) for v in arcs),"Invalid edges")
    edges,labels,_=collapsed(row["n"],arcs)
    return dict(id=uid,n=row["n"],edges=edges,labels=labels)


def zinc_json(path,split,small=False):
    """Split-only file or v1 subset export with train/val/test in fixed order.
    No iteration through the test portion when targeting a non-test split.
    """
    path=Path(path)
    meta=path.with_suffix(path.suffix+'.source.json')
    expected=SIZES[split]
    ordered=False
    if meta.exists():
        receipt=read_json(meta)
        ordered=(receipt.get('source')=='torch_geometric.datasets.ZINC'
                 and receipt.get('subset') is True and receipt.get('counts')==SIZES)
        hashes=receipt.get("processed_sha256",{})
        ordered=(ordered and isinstance(hashes,dict) and set(hashes)==set(SIZES)
                 and all(re.fullmatch("[0-9a-f]{64}",str(x)) for x in
                         [receipt.get("sha256"),*hashes.values()])
                 and all(isinstance(receipt.get(k),str) and receipt[k].strip()
                         for k in ("created","python","torch","pyg")))
        need(ordered,"Unrecognized v1 ZINC metadata. Use a trusted split-only file.")
    start=sum(SIZES[k] for k in list(SIZES)[:list(SIZES).index(split)]) if ordered else 0
    rows=[]; seen=set(); checksum=hashlib.sha256()
    with path.open('rb') as f:
        for _ in range(start):
            need(f.readline(),"Truncated input before requested split")
        for _ in range(expected):
            raw=f.readline()
            if not raw: break
            checksum.update(raw)
            item=zinc_row(json.loads(raw,object_pairs_hook=unique_keys),split)
            need(item['id'] not in seen,"Duplicate graph ID inside split")
            seen.add(item['id'])
            rows.append(item)
        if not ordered or split=='test':
            need(not f.readline(), "Extra rows. Supply one split or a v1 export with its .source.json.")
    need(rows and ((small and not ordered) or len(rows)==expected),"Unexpected ZINC split count")
    if ordered and split=="test":
        need(sha256(path)==receipt["sha256"],"Full export does not match the upstream v1 receipt")
    return rows,dict(format='v1_ordered' if ordered else 'split_jsonl', split=split,
                     selected_bytes_sha256=checksum.hexdigest(), records=len(rows),
                     official_count=len(rows)==expected,
                     receipt_sha256=sha256(meta) if ordered else None,
                     provenance="selected rows only, upstream trust required")


def zinc_pyg(root, split):
    """Only for a known, trusted local PyG subset cache. No download or processing."""
    path=Path(root)/"subset"/"processed"/(split+".pt")
    need(path.is_file(),f"Missing local PyG subset/processed/{split}.pt")
    import torch
    import torch_geometric
    from torch_geometric.data import InMemoryDataset
    ds=InMemoryDataset()
    ds.load(str(path))
    need(len(ds)==SIZES[split],"Unexpected ZINC subset size")
    rows=[]
    for i,graph in enumerate(ds):
        ei=graph.edge_index
        a=graph.edge_attr
        need(ei.ndim==2 and ei.size(0)==2 and a is not None and
             a.numel()==ei.size(1) and (a.ndim==1 or (a.ndim==2 and a.size(1)==1)),"ZINC schema")
        arcs=list(zip(*ei.cpu().tolist(),a.cpu().reshape(-1).tolist()))
        rows.append(zinc_row(dict(id=f"{split}-{i:05d}",split=split,
                                  n=int(graph.num_nodes),edges=arcs),split))
    return rows,dict(format='trusted_pyg_subset',split=split,records=len(rows),
                     processed_sha256=sha256(path),pyg=str(torch_geometric.__version__),
                     torch=str(torch.__version__))


def tu_path(root,name,stem):
    for d in (Path(root),Path(root)/'raw',Path(root)/name/'raw',Path(root)/name):
        p=d/(name+'_'+stem+'.txt')
        if p.is_file():return p
    raise FileNotFoundError(f"Expected local {name}_{stem}.txt in TU raw directory")


def tu(root,name,target):
    """TU collection. No graph labels are used or required."""
    need(re.fullmatch('[a-zA-Z0-9_-]+',name) is not None, "Invalid collection name")
    need(target in ('edge','node-equal','all-pairs'),"Unknown scoring target")
    files={stem:tu_path(root,name,stem) for stem in ('graph_indicator','A')}
    if target=='edge':files['edge_labels']=tu_path(root,name,'edge_labels')
    if target=='node-equal':files['node_labels']=tu_path(root,name,'node_labels')
    def scalar(stem):
        with files[stem].open(encoding='utf-8-sig') as f:
            return [int(x.strip()) for x in f]
    ids=scalar('graph_indicator')
    need(ids and all(i>=1 for i in ids),"Empty TU graph indicator or invalid IDs")
    n_by_group=Counter(); local=[]
    for g in ids:
        local.append(n_by_group[g]);n_by_group[g]+=1
    node_labels=scalar('node_labels') if target=='node-equal' else None
    edge_labels=scalar('edge_labels') if target=='edge' else None
    if node_labels is not None:need(len(ids)==len(node_labels),"TU node labels have wrong size")
    arcs=defaultdict(list)
    m=0
    with files['A'].open(encoding='utf-8-sig') as f:
        for m,line in enumerate(f,1):
            u,v=(int(s)-1 for s in re.split(r'[,\s]+',line.strip()))
            need(min(u,v)>=0 and max(u,v)<len(ids) and ids[u]==ids[v],"Bad TU edge")
            if edge_labels is not None:
                need(m<=len(edge_labels),"Missing TU edge label")
                y=edge_labels[m-1]
            elif node_labels is not None:
                y=int(node_labels[u]==node_labels[v])
            else:
                y=0
            arcs[ids[u]].append((local[u],local[v],y))
    if edge_labels is not None:need(m==len(edge_labels),"Extra TU edge label")
    graphs=[];dropped=0
    for ix,n in sorted(n_by_group.items()):
        edges,labels,loops=collapsed(n,arcs[ix],require_reverse=False,allow_loops=True)
        if target=='all-pairs':
            # Unique labels are scoring-only, equivalent to using all distinct edge pairs.
            labels=list(range(len(edges)))
        graphs.append(dict(id=f"{name}-{ix}",n=n,edges=edges,labels=labels))
        dropped+=loops
    return graphs,dict(format='TU-raw-text',task=target,records=len(graphs),
                       loops_removed=dropped,source_sha256={k:sha256(p) for k,p in files.items()})


def classes(rows):
    """Isomorphism classes of simple unlabelled undirected graphs.
    Coarse counts only filter candidates. Exact isomorphism decides equality.
    """
    import networkx as nx
    buckets=defaultdict(list)
    result=[]
    for i,row in enumerate(rows):
        g=nx.Graph()
        g.add_nodes_from(range(row['n']))
        g.add_edges_from(row['edges'])
        key=(len(g),len(row['edges']),tuple(sorted(tuple(sorted(g.degree[v] for v in g[u])) for u in g)))
        for j in buckets[key]:
            prior=rows[j]
            other=nx.Graph()
            other.add_nodes_from(range(prior['n']))
            other.add_edges_from(prior['edges'])
            if nx.is_isomorphic(g,other):
                result.append(j)
                break
        else:
            result.append(i)
            buckets[key].append(i)
    return result


def resources(row,max_pairs,max_rows):
    """Count exact support and number of witness rows, including endpoints."""
    n=row["n"]
    if n>max_pairs: return None
    adj=[set() for _ in range(n)]
    for a,b in row['edges']:
        adj[a].add(b); adj[b].add(a)
    balls=[];p=0
    for v,near in enumerate(adj):
        B={v}|near
        for x in near: B.update(adj[x])
        p+=len(B)
        if p>max_pairs:return None
        balls.append(B)
    L=0
    for A in balls:
        for j in A:
            L+=len(A & balls[j])
            if L>max_rows: return None
    return p,L


def select(rows,max_nodes,max_pairs,max_rows,limit,seed=0):
    """The fixed size/work screen and sample order ignore all targets."""
    counts=Counter()
    chosen=[]
    ids=set()
    for row in rows:
        need(row['id'] not in ids,'duplicate ID')
        ids.add(row['id'])
        if max_nodes and row['n']>max_nodes:
            counts['node_cap']+=1
        elif resources(row,max_pairs,max_rows) is None:
            counts['work_cap']+=1
        else:chosen.append(row)
    if limit and len(chosen)>limit:
        chosen.sort(key=lambda x:(digest([seed,x['id']]),x['id']))
        counts['limit']=len(chosen)-limit
        chosen=chosen[:limit]
    return chosen,dict(counts)
