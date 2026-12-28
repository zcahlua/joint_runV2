"""JointGNN offline runner. No automatic downloads, test access or GPU selection."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import platform
import sys
import unittest

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
from common import atomic_json, check_files, digest, exclusive, now, read_json, sha256

SEEDS = list(range(5))
TU = ("MUTAG", "PROTEINS", "COLLAB")
DEPENDENCIES = {
    "core": (), "cpu": ("networkx",), "pyg": ("networkx","torch","torch_geometric"),
    "profile": ("torch","networkx"), "gpu": ("torch",)
}


def preflight(part):
    from importlib import import_module
    print("Interpreter",sys.executable,"Python",platform.python_version(),
          "isolated",bool(sys.flags.isolated),"part",part,flush=True)
    if part in ("cpu","pyg"):
        os.environ["CUDA_VISIBLE_DEVICES"]=""
    for name in DEPENDENCIES[part]:
        try:
            module=import_module(name)
        except (ImportError,OSError) as exc:
            raise ValueError(f"Cannot load {name} for {part}: {exc}. "
                             "Check PYTHON_BIN in the existing environment. "
                             "run.sh uses -I and ignores user-site packages and PYTHONPATH.") from exc
        print(name,getattr(module,"__version__","unknown"),flush=True)


def release():
    names = {}
    for line in (ROOT/"SHA256SUMS").read_text().splitlines():
        stamp, name = line.split("  ",1)
        if name in names:
            raise ValueError("Duplicate manifest entry")
        names[name] = stamp
    check_files(ROOT,names)
    for p in [*ROOT.glob("*.py"),*(ROOT/"jointgnn").glob("*.py"),ROOT/"configs/paper.json"]:
        if p.relative_to(ROOT).as_posix() not in names:
            raise ValueError(f"Untracked program file {p.name}")
    return digest(names)


def parser():
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    subs = p.add_subparsers(dest="cmd",required=True)
    def command(name,help):
        q = subs.add_parser(name,help=help,allow_abbrev=False)
        q.add_argument("--out",type=Path,default=Path(os.environ.get("JOINT_RUNS",ROOT/"runs")))
        return q
    command("verify","check release and synthetic offline tests")
    command("plan","print the fixed experiment grid without accessing data or hardware")
    command("preflight","check imports in the runner environment without reading data").add_argument(
        "--part",choices=tuple(DEPENDENCIES),default="core")
    command("gpu-check","check the selected single visible GPU, no training")
    s = command("smoke","two update steps per arm on training graphs only")
    s.add_argument("--part",choices=["router","executor","both"],default="both")
    r = command("real","exact CPU panel with anonymous inputs")
    r.add_argument("--dataset",choices=("ZINC",*TU),default="ZINC")
    r.add_argument("--split",choices=("train","val","test","collection"))
    r.add_argument("--data",type=Path)
    r.add_argument("--trusted-pyg",type=Path)
    r.add_argument("--target",choices=("edge","node-equal","all-pairs"))
    r.add_argument("--exclude-train",action="store_true")
    r.add_argument("--train-data",type=Path)
    r.add_argument("--depth",type=int,default=6,choices=range(2,13))
    r.add_argument("--limit",type=int)
    r.add_argument("--max-nodes",type=int)
    r.add_argument("--sample-seed",type=int,default=0)
    r.add_argument("--pilot",action="store_true")
    r.add_argument("--open-test",action="store_true")
    b = command("profile","paired single-layer forward timing on CUDA")
    b.add_argument("--tu",type=Path)
    b.add_argument("--collection",choices=TU,default="COLLAB")
    for key,default in (("nodes",128),("replicates",3),("warmup",20),("repeats",100),("seed",0)):
        b.add_argument("--"+key,type=int,default=default)
    for q in (r,b):
        q.add_argument("--max-pairs",type=int,default=250000)
        q.add_argument("--max-rows",type=int)
    c = command("router","frozen hold executor, train or explicitly evaluate learned heads")
    c.add_argument("--stage",choices=["train","test"],default="train")
    c.add_argument("--open-test",action="store_true")
    j = command("joint","optional post-diagnostic joint refit, opt in with a preselected variant")
    j.add_argument("--stage",choices=["smoke","train","test"],default="smoke")
    j.add_argument("--variant",choices=["Base","T","Q","T+Q"],required=True)
    j.add_argument("--open-test",action="store_true")
    e = command("executor","eight paired shallow arms per seed and depth, no held-out evaluation")
    e.add_argument("--depths",type=int,choices=range(4,8),nargs="+",default=[4])
    for q in (c,e,j):
        q.add_argument("--steps",type=int,choices=[500,1000] if q is not e else [93,500,1000],default=1000)
        q.add_argument("--seeds",type=int,choices=SEEDS,nargs="+",default=SEEDS if q is not e else [0])
    for cmd in ("status","report","collect"):
        q = command(cmd,"verify completed jobs and "+{"status":"list them","report":"aggregate tables",
                    "collect":"write a summary-only zip"}[cmd])
        q.add_argument("--include-test",action="store_true",help="include previously opened test results")
    return p


def validate(a):
    if a.cmd=="real":
        zinc=a.dataset=="ZINC"
        a.split=a.split or ("val" if zinc else "collection")
        if (a.split=="test")!=a.open_test:
            raise ValueError("Test evaluation requires --split test --open-test together")
        if a.train_data and (not a.exclude_train or a.trusted_pyg):
            raise ValueError("--train-data requires JSONL with --exclude-train")
        if not zinc and (a.exclude_train or a.pilot):
            raise ValueError("TU uses a collection, no train split or pilot flag")
        if a.limit is None:a.limit=0 if zinc else 256
        if a.max_nodes is None:a.max_nodes=0 if zinc else 80
        if a.max_rows is None:a.max_rows=3000000 if zinc else 200000
        if min(a.limit,a.max_nodes,a.sample_seed)<0:
            raise ValueError("Negative screening parameter")
    if a.cmd=="profile":
        if a.max_rows is None:a.max_rows=3000000
        if min(a.nodes,a.warmup,a.repeats,a.replicates)<1 or a.seed<0:
            raise ValueError("Invalid profiling grid")
    if a.cmd in ("profile","real") and min(a.max_rows,a.max_pairs)<1:
        raise ValueError("Work limits must be positive")
    if a.cmd in ("router","executor","joint"):
        if len(set(a.seeds))!=len(a.seeds):
            raise ValueError("Repeated seeds")
        if a.cmd=="executor" and len(set(a.depths))!=len(a.depths):
            raise ValueError("Repeated depths")
        if a.cmd in ("router","joint") and (a.stage=="test")!=a.open_test:
            raise ValueError("Test evaluation requires --stage test --open-test together")


def gpu_ready():
    token=os.environ.get("CUDA_VISIBLE_DEVICES","").strip()
    if not token or "," in token or token=="-1":
        raise ValueError("Choose one idle physical GPU first. Set CUDA_VISIBLE_DEVICES explicitly.")
    preflight("gpu")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise ValueError("Expected exactly one visible CUDA device")
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    data=dict(device=torch.cuda.get_device_name(0),torch=str(torch.__version__),cuda=torch.version.cuda,
              total_bytes=torch.cuda.get_device_properties(0).total_memory,tf32=False)
    print("CUDA preflight",data,flush=True)
    return data


def receipt(folder,stage,build):
    rec=read_json(folder/("done-"+stage+".json"))
    identity=read_json(folder/"identity.json")
    if (rec["stage"]!=stage or rec["id"]!=digest(identity) or identity["release"]!=build
            or rec["kind"]!=identity["kind"]):
        raise ValueError(f"Inconsistent receipt at {folder}")
    check_files(folder,rec["files"])
    return rec


def job(folder,stage,kind,build,settings,worker,hardware=None):
    identity=dict(kind=kind,release=build,settings=settings)
    with exclusive(folder/".lock"):
        meta=folder/"identity.json"
        if meta.exists():
            if read_json(meta)!=identity:
                raise ValueError(f"Different protocol, code or data at {folder}. Use a fresh --out.")
        else:
            if any(p.name!=".lock" for p in folder.iterdir()):
                raise ValueError(f"Unrecognized nonempty output at {folder}")
            atomic_json(meta,identity)
        marker=folder/("done-"+stage+".json")
        if marker.exists():
            receipt(folder,stage,build)
            print("Already verified",folder,stage,flush=True)
            return
        start=now()
        print("Starting",kind,stage,folder,flush=True)
        result=worker()
        if kind=="joint":
            stamps=result["files"]
        elif kind=="router":
            record="router_"+stage+".json"
            stamps={**result["files"],record:sha256(folder/record)}
        else:
            stamps={p.relative_to(folder).as_posix():sha256(p) for p in sorted(folder.rglob("*"))
                    if p.is_file() and not any(part.startswith(".") for part in p.relative_to(folder).parts)
                    and p.name!="identity.json" and not p.name.startswith("done-")}
        check_files(folder,stamps)
        atomic_json(marker,dict(id=digest(identity),kind=kind,stage=stage,started=start,finished=now(),
                                python=platform.python_version(),hardware=hardware,files=stamps,result=result))
        print("Verified",marker,flush=True)


def cpu(a,build):
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    import real_data
    validation=None
    if a.split=="test":
        if a.dataset!="ZINC" or a.pilot or a.target not in (None,"edge"):
            raise ValueError("Only complete ZINC has an explicit test split")
        path=a.out/"real"/("zinc-val"+("-nonoverlap" if a.exclude_train else "")+f"-edge-D{a.depth}")
        receipt(path,"val",build)
        validation=read_json(path/"panel.json")
        for k,v in validation["settings"].items():
            if k not in ("split","target") and getattr(a,k)!=v:
                raise ValueError(f"Validation mismatch in {k}")
    label,settings,source,subset,train,drops=real_data.load(a)
    settings_id=dict(settings,source=source)
    if validation:
        for k in ("format","receipt_sha256","train_for_overlap"):
            if validation["source"].get(k)!=source.get(k):
                raise ValueError("Use the same data source as validation")
        settings_id["validation_sha256"]=sha256(path/"panel.json")
    out=a.out/"real"/label
    job(out,a.split,"real",build,settings_id,
        lambda:real_data.score(out,settings,source,subset,train,drops,validation))


def gpu(a,build):
    cfg=read_json(ROOT/"configs/paper.json")["neural"]
    if a.cmd in ("router","joint"):
        parent=a.out/"joint"/a.variant if a.cmd=="joint" else a.out/"router"
    if a.cmd in ("router","joint") and a.stage=="test":
        for seed in SEEDS:
            folder=parent/f"steps-{a.steps}"/f"seed-{seed}"
            rec=receipt(folder,"train",build)
            if rec["result"]["identity"]["seed"]!=seed or rec["result"]["identity"]["steps"]!=a.steps:
                raise ValueError("Unpaired training receipt")
    with exclusive(Path("/tmp")/f"jointgnn-p5-{os.getuid()}.lock"):
        hw=gpu_ready()
        if a.cmd=="gpu-check":return
        if a.cmd=="profile":
            import layer_profile,panels
            if not a.tu:
                import networkx
                hw["networkx"]=networkx.__version__
            args={k:v for k,v in vars(a).items() if k not in ("out","tu","cmd","collection")}
            args.update(kind=a.collection if a.tu else "regular")
            if a.tu:
                args["source"]={k:sha256(panels.tu_path(a.tu,a.collection,k)) for k in ("A","graph_indicator")}
            out=a.out/"profile"/(args["kind"]+"-"+digest(args)[:12])
            job(out,"profile","profile",build,dict(args,hardware=hw),
                lambda:layer_profile.run(out,cfg,a),hw)
            return
        if a.cmd=="smoke":
            for m in ("router","executor"):
                if a.part in ("both",m):
                    if m=="router":
                        import router
                    else:
                        import executor
                    out=a.out/"smoke"/m
                    job(out,"smoke",m,build,dict(seed=0,steps=2,hardware=hw),
                        lambda:router.run(out,cfg,0,2,"smoke") if m=="router"
                        else executor.run(out,cfg,0,2,"smoke",4),hw)
        elif a.cmd=="joint":
            import joint_followup
            if a.stage=="smoke":
                out=a.out/"smoke"/("joint-"+a.variant)
                job(out,"smoke","joint",build,dict(seed=0,steps=2,variant=a.variant,hardware=hw),
                    lambda:joint_followup.run(out,cfg,0,2,"smoke",a.variant),hw)
            else:
                for seed in a.seeds:
                    out=parent/f"steps-{a.steps}"/f"seed-{seed}"
                    job(out,a.stage,"joint",build,dict(seed=seed,steps=a.steps,variant=a.variant),
                        lambda:joint_followup.run(out,cfg,seed,a.steps,a.stage,a.variant),hw)
        elif a.cmd=="router":
            import router
            for seed in a.seeds:
                out=a.out/"router"/f"steps-{a.steps}"/f"seed-{seed}"
                job(out,a.stage,"router",build,dict(seed=seed,steps=a.steps),
                    lambda:router.run(out,cfg,seed,a.steps,a.stage),hw)
        elif a.cmd=="executor":
            import executor
            for seed in a.seeds:
                for d in a.depths:
                    out=a.out/"executor"/f"steps-{a.steps}"/f"D{d}"/f"seed-{seed}"
                    job(out,"train","executor",build,dict(seed=seed,steps=a.steps,D=d),
                        lambda:executor.run(out,cfg,seed,a.steps,"train",d),hw)


def main(argv=None):
    a=parser().parse_args(argv)
    validate(a)
    build=release()
    if a.cmd=="verify":
        for f in [*ROOT.glob("*.py"),*(ROOT/"jointgnn").glob("*.py")]:
            compile(f.read_bytes(),str(f),"exec")
        suite=unittest.defaultTestLoader.discover(str(ROOT),pattern="test_*.py")
        result=unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful():raise SystemExit(1)
        print("Offline checks passed",build,"Python",platform.python_version())
    elif a.cmd=="preflight":preflight(a.part)
    elif a.cmd=="plan":
        print("ZINC validation D6 b=1, optional TU panels. GPU profile degrees 4/8/16/32.")
        print("Router: 4 heads x 5 seeds x 1000 updates. D4..10 -> D11. Explicit test only.")
        print("Executor: D4 seed 0 first, 8 arms x 1000. Full D4..7 x 5 seeds = 160 arms.")
    elif a.cmd=="real":cpu(a,build)
    elif a.cmd in ("status","report","collect"):
        import reporting
        reporting.run(a,build,receipt)
    else:gpu(a,build)


if __name__=="__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, ModuleNotFoundError) as e:
        raise SystemExit(f"Stopped: {e}") from e
