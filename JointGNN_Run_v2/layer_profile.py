"""Paired, single-graph CUDA microbenchmark of two full v1 steps, no training."""
from __future__ import annotations
from statistics import median
from math import ceil
import gc
import time
from common import atomic_csv, atomic_json, digest, seed_all
from panels import resources, tu


def cases(opt):
    sizes=(4,8,16,32)
    if opt.tu:
        rows,src=tu(opt.tu,opt.collection,'all-pairs')
        # Restrict to a fixed interval in mean degree, never relabel it exact.
        for degree in sizes:
            candidates=[row for row in rows if 0.9*degree<=2*len(row['edges'])/row['n']<=1.1*degree
                        and row['n']<=opt.nodes]
            candidates.sort(key=lambda x:digest([opt.seed,x['id']]))
            valid=[]
            for row in candidates:
                if resources(row,opt.max_pairs,opt.max_rows) is not None:
                    valid.append(row)
                    if len(valid)==opt.replicates:break
            if not valid:
                yield degree,None
            for g in valid:yield degree,g
    else:
        import networkx as nx
        if opt.nodes<=max(sizes) or opt.nodes>2048:
            raise ValueError('Controlled benchmark expects 33..2048 vertices')
        for degree in sizes:
            for rep in range(opt.replicates):
                seed=opt.seed+100*degree+rep
                g=nx.random_regular_graph(degree,opt.nodes,seed=seed)
                edges=sorted((min(i,j),max(i,j)) for i,j in g.edges)
                yield degree,dict(id=f"regular-{degree}-{rep}",n=opt.nodes,edges=edges)


def geometry(row,p,l):
    n=row["n"]
    estimate=4*(l*640+p*2300)
    return dict(P=p,L=l,L_per_pair=l/p,P_fraction=p/(n*n),L_fraction=l/(n**3),
                graph_sha256=digest([n,row["edges"]]),estimate_bytes=estimate,
                required_free_bytes=(estimate*4+2)//3,
                F_W_linear_macs=1+18432*l/(101120*p))


class MemoryLimit(RuntimeError):
    pass


def measure(row,degree,opt,exe,device):
    import torch
    from jointgnn.core import graph
    from jointgnn.batch import local,Inputs
    bound=resources(row,opt.max_pairs,opt.max_rows)
    if bound is None: raise ValueError("Graph exceeds preset work limit; use smaller --nodes")
    P,L=bound
    shape=geometry(row,P,L)
    def check_free():
        free,_=torch.cuda.mem_get_info(device)
        if free < shape["required_free_bytes"]:
            raise MemoryLimit(f"Required free {shape['required_free_bytes']} bytes, available {free}")
        return free
    check_free()
    x=Inputs((local(graph(row["n"],row["edges"])),),device)
    if (x.P,x.parts[0].left.numel())!=(P,L): raise RuntimeError('Inconsistent support accounting')
    # One W creates the COMMON, nontrivial input state to every timed trial.
    # Cache both index layouts before timing. No synchronization inside a step.
    x.joint_layout((0,))
    torch.cuda.synchronize(device)
    free=check_free()
    h,_=exe.step(exe.init(x),x,())
    def step(op):
        out,used=exe.step(h,x,(0,) if op=="F" else ())
        if used!=(L if op=="F" else 0): raise RuntimeError("Wrong joint workload")
        return out
    for i in range(opt.warmup):
        for op in ("WF" if i%2==0 else "FW"):
            y=step(op)
            if not torch.isfinite(y).all().item():raise FloatingPointError("Non-finite warm-up")
            del y
    torch.cuda.synchronize(device)
    passes=[];times={"F":[],"W":[]};mem={"F":[],"W":[]}
    for i in range(opt.repeats):
        for op in ("WF" if i%2==0 else "FW"):
            torch.cuda.synchronize(device)
            before=torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            start=time.perf_counter_ns()
            y=step(op)
            torch.cuda.synchronize(device)
            elapsed=(time.perf_counter_ns()-start)*1e-6
            peak=torch.cuda.max_memory_allocated(device)
            if not torch.isfinite(y).all().item():raise FloatingPointError("Non-finite output")
            del y
            times[op].append(elapsed)
            mem[op].append(peak-before)
            passes.append(dict(id=row['id'],target_degree=degree,pair=i,op=op,time_ms=elapsed,
                               peak_bytes=peak,incremental_peak_bytes=peak-before))
    def p95(vals):return sorted(vals)[ceil(.95*len(vals))-1]
    m={k:median(v) for k,v in times.items()}
    b={k:median(v) for k,v in mem.items()}
    peaks={k:median(v["peak_bytes"] for v in passes if v["op"]==k) for k in ("W","F")}
    return dict(id=row["id"],status="measured",kind=opt.collection if opt.tu else "regular",
                n=row["n"],m=len(row["edges"]),target_degree=degree,actual_mean_degree=2*len(row["edges"])/row["n"],
                **shape,free_before_step=free,W_ms=m["W"],F_ms=m["F"],F_W_time=m["F"]/m["W"],
                W_p95_ms=p95(times['W']),F_p95_ms=p95(times['F']),W_extra_bytes=b["W"],F_extra_bytes=b["F"],
                W_peak_bytes=peaks["W"],F_peak_bytes=peaks["F"],
                F_W_peak_memory=peaks["F"]/peaks["W"],F_W_extra_memory=b["F"]/b["W"] if b['W'] else None),passes


def run(out,cfg,opt):
    import torch
    from jointgnn.neural import Executor
    device=torch.device('cuda:0')
    seed_all(opt.seed)
    exe=Executor(cfg).eval().to(device)
    rows=[];passes=[]
    with torch.inference_mode():
        for degree,row in cases(opt):
            if row is None:
                rows.append(dict(target_degree=degree,status='no_matching_graph',kind=opt.collection))
                continue
            try:
                summary,samples=measure(row,degree,opt,exe,device)
            except (MemoryLimit,torch.cuda.OutOfMemoryError) as exc:
                # Preserve completed pairs, but never issue a full profile receipt.
                problem=dict(id=row["id"],target_degree=degree,status=type(exc).__name__,
                             **geometry(row,*resources(row,opt.max_pairs,opt.max_rows)))
                atomic_csv(out/"graphs.csv",rows+[problem])
                if passes:
                    atomic_csv(out/"passes.csv",passes)
                raise
            print(summary,flush=True)
            rows.append(summary);passes.extend(samples)
            gc.collect()
    atomic_csv(out/'graphs.csv',rows)
    if not passes: raise ValueError("No matching degree bin was measured")
    atomic_csv(out/'passes.csv',passes)
    grouped=[]
    for k in (4,8,16,32):
        group=[r for r in rows if r['target_degree']==k and r['status']=='measured']
        fields=('actual_mean_degree','n','P','L','L_per_pair','P_fraction','L_fraction','estimate_bytes','required_free_bytes',
                'W_ms','F_ms','F_W_time','W_p95_ms','F_p95_ms',
                'W_peak_bytes','F_peak_bytes','F_W_peak_memory','W_extra_bytes','F_extra_bytes',
                'F_W_extra_memory','F_W_linear_macs')
        grouped.append(dict(target_degree=k,measured=len(group),**{
            key:median(v) if (v:=[r[key] for r in group if r[key] is not None]) else None for key in fields}))
    atomic_csv(out/'ratios.csv',grouped)
    return dict(groups=grouped,scope='single_step_no_routing',device=torch.cuda.get_device_name(0))
