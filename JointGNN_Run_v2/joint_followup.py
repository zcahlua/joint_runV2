"""Optional follow-up only. Fresh executor and policy, terminal BCE only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import math
from common import atomic_csv,atomic_json,atomic_torch,check_files,digest,read_json,seed_all,sha256
from jointgnn import graphs,plans
from executor import make_executor
import router

METHODS=("balanced","preview_pg","online_pg")
FILES=("best.pt","last.pt","updates.csv","validation.csv")


def _new(cfg,method,variant,seed):
    import torch
    seed_all(seed)
    model=make_executor(cfg,variant,router.DEVICE,torch.float32)
    head=None if method=="balanced" else router._fresh(cfg,seed,method)
    seed_all(plans.seed_for("p5-actions",seed))
    return model,head


def _pass(model,head,method,panel,items,train):
    from jointgnn import batch
    x,y=batch.pack(items,router.DEVICE)
    fixed=[plans.fixed_word("balanced",panel,1)]*len(items) if head is None else None
    result,scores,losses,work=router._forward(model,head,x,y,method,panel.rounds,
                                              stochastic=train and head is not None,words=fixed)
    if not (scores.isfinite().all().item() and losses.isfinite().all().item()):
        raise FloatingPointError("Non-finite joint scores")
    if (result.logp is not None)!=(train and head is not None):
        raise RuntimeError("Wrong policy gradient path")
    return result,scores,losses,work


def _score(items,panel,result,logits,losses,work,extra):
    rows=[]
    for g,word,blocked,z,loss,rec in zip(items,result.executed,result.blocked,
                                          logits.detach().tolist(),losses.detach().tolist(),work):
        if word[0]!="W" or word.count("F")>1 or len(z)!=4:
            raise ValueError("Joint budget or query error")
        correct=sum((x>=0)==bool(y) for x,y in zip(z,g.labels))
        rows.append(dict(covered=int(plans.covers(panel.D,g.A,word)),correct=correct,
                         calls=rec["calls"],blocked=blocked.count("1"),bce=loss,
                         linear_macs=rec["linear_macs"],joint_rows=rec["joint_witnesses"]))
    n=len(items)
    if len(rows)!=n:raise ValueError("Partial cohort")
    def total(k):return sum(r[k] for r in rows)
    hits=total("covered")
    return dict(graphs=n,edges=4*n,correct=total("correct"),hits=hits,coverage=hits/n,
                accuracy=total("correct")/(4*n),all4=sum(r["correct"]==4 for r in rows)/n,
                edge_bce=total("bce")/n,
                accuracy_hit=sum(r["correct"] for r in rows if r["covered"])/(4*hits) if hits else None,
                accuracy_miss=sum(r["correct"] for r in rows if not r["covered"])/(4*(n-hits)) if hits<n else None,
                calls=total("calls"),blocked=total("blocked"),linear_macs=total("linear_macs"),
                joint_rows=total("joint_rows"),extra_T=extra["T"],extra_Q=extra["Q"])


def _state(exe,head):
    return dict(executor=router._copy(exe),policy=None if head is None else router._copy(head))


def _eval(exe,head,method,d,seed,split):
    import torch
    panel=plans.Panel(d)
    items=graphs.population(plans.Unit("uniform",1,seed),panel,split)
    exe.eval()
    if head is not None:head.eval()
    outputs=[]
    with torch.no_grad():
        for start in range(0,len(items),16):
            cohort=items[start:start+16]
            data=_pass(exe,head,method,panel,cohort,False)
            outputs.append(_score(cohort,panel,*data,exe.extra_work))
    return merge(outputs)


def merge(rows):
    out={key:sum(r[key] for r in rows) for key in
         ("graphs","edges","correct","hits","calls","blocked","linear_macs","joint_rows","extra_T","extra_Q")}
    for key in ("accuracy","coverage","edge_bce","all4","accuracy_hit","accuracy_miss"):
        def weight(r):
            if key=="accuracy_hit":return r["hits"]
            if key=="accuracy_miss":return r["graphs"]-r["hits"]
            return r["graphs"]
        denom=sum(map(weight,rows))
        out[key]=sum(weight(r)*r[key] for r in rows if weight(r))/denom if denom else None
    return out


def _fit(folder,cfg,spec,smoke):
    import torch
    from jointgnn import neural
    seed,steps,method=spec["seed"],spec["steps"],spec["method"]
    if not smoke and folder.exists():
        return router._checked(folder/"done.json",spec,FILES)
    exe,head=_new(cfg,method,spec["variant"],seed)
    initial=router._signature(exe)
    params=list(exe.parameters())+([] if head is None else list(head.parameters()))
    opt=torch.optim.Adam(params,lr=cfg["lr"],foreach=False)
    baseline=None
    updates=[]
    validation=[]
    best=None
    for step,panel,items in router._draws(seed,steps,cfg["batch"],smoke):
        exe.train()
        if head is not None:head.train()
        opt.zero_grad(set_to_none=True)
        data=_pass(exe,head,method,panel,items,True)
        result,z,losses,_=data
        objective,baseline=neural.objective(result,losses,None,baseline,cfg)
        if not objective.isfinite().item():raise FloatingPointError("Joint loss")
        objective.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,cfg["gradient_clip"],error_if_nonfinite=True,foreach=False)
        opt.step()
        updates.append(dict(step=step,D=panel.D,objective=objective.item(),grad_norm=norm.item(),
                            **_score(items,panel,*data,exe.extra_work)))
        del data,result,z,losses,objective
        if not smoke and (step in (1,steps) or step%25==0):
            val=_eval(exe,head,method,11,seed,"val")
            validation.append(dict(step=step,**val))
            if best is None or val["correct"]>best["correct"]:
                best=dict(step=step,correct=val["correct"],weights=_state(exe,head))
            print("Conditional joint",seed,method,step,steps,"val",val["correct"],"/40",flush=True)
    if smoke:
        return updates
    folder.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=folder.parent,prefix=".building-") as name:
        temp=Path(name)
        atomic_csv(temp/"updates.csv",updates)
        atomic_csv(temp/"validation.csv",validation)
        atomic_torch(temp/"best.pt",best["weights"])
        atomic_torch(temp/"last.pt",_state(exe,head))
        atomic_json(temp/"done.json",dict(identity=spec,initial=initial,best_step=best["step"],
                         best_correct=best["correct"],files=router._stamps(temp,FILES)))
        if folder.exists():raise FileExistsError(folder)
        temp.rename(folder)
    return router._checked(folder/"done.json",spec,FILES)


def run(out,cfg,seed,steps,stage,variant):
    import torch
    if stage not in ("smoke","train","test") or (stage=="smoke" and steps!=2):
        raise ValueError("Invalid joint stage")
    summary=[]
    names=[]
    inits=set()
    for method in METHODS:
        spec=dict(seed=seed,steps=steps,method=method,variant=variant,config=digest(cfg))
        folder=out/"fits"/method
        if stage=="smoke":
            updates=_fit(folder,cfg,spec,True)
            summary.extend(dict(method=method,**r) for r in updates)
            continue
        if stage=="train":
            fit=_fit(folder,cfg,spec,False)
            names.extend(f"fits/{method}/{p}" for p in (*FILES,"done.json"))
        else:
            fit=router._checked(folder/"done.json",spec,FILES)
        inits.add(fit["initial"])
        exe,head=_new(cfg,method,variant,seed)
        weights=torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
        exe.load_state_dict(weights["executor"],strict=True)
        if head is not None:head.load_state_dict(weights["policy"],strict=True)
        for d in ([11] if stage=="train" else [12,16,24]):
            split="val" if stage=="train" else "test"
            row=_eval(exe,head,method,d,seed,split)
            if split=="val" and row["correct"]!=fit["best_correct"]:
                raise RuntimeError("Joint validation score failed replay")
            summary.append(dict(seed=seed,steps=steps,D=d,split=split,variant=variant,
                                method=method,best_step=fit["best_step"],**row))
    if stage!="smoke" and len(inits)!=1:raise RuntimeError("Unpaired executor initialization")
    name=f"joint_{stage}.csv"
    router._csv_once(out,name,summary)
    return dict(identity=dict(seed=seed,steps=steps,variant=variant),
                files=router._stamps(out,names+[name]),rows=len(summary))
