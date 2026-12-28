"""Read only completed, matching jobs. Never bundle examples, logs or weights."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import fmean,stdev
from zipfile import ZipFile,ZIP_DEFLATED
from common import atomic,atomic_csv,atomic_json,digest,exclusive,read_json,sha256


def reduce(rows, keys, fields):
    cells=defaultdict(dict)
    for row in rows:
        k=tuple(row[v] for v in keys)
        seed=int(row["seed"])
        if seed in cells[k]:raise ValueError("Duplicate seed in comparison")
        cells[k][seed]=row
    for key,by_seed in sorted(cells.items()):
        out=dict(zip(keys,key),n_seeds=len(by_seed),seeds=" ".join(map(str,sorted(by_seed))),
                 all_five=int(set(by_seed)==set(range(5))))
        for m in fields:
            vs=[float(v[m]) for v in by_seed.values() if v[m] not in ("",None)]
            out[m+"_mean"]=fmean(vs) if vs else None
            out[m+"_sd"]=stdev(vs) if len(vs)>1 else None
            out[m+"_n"]=len(vs)
        yield out


def router_tables(rows):
    groups=["steps","split","D","slack","subset"]
    from router import LEARNED
    table={}
    for row in rows:
        k=tuple(row[v] for v in groups+["seed","method","checkpoint"])
        if k in table:raise ValueError("Duplicate head or checkpoint")
        if row["checkpoint"] not in (("best","final") if row["method"] in LEARNED else ("control",)):
            raise ValueError("Wrong checkpoint type")
        table[k]=row
        row["coverage_minus_H1_max"]=float(row["coverage"])-float(row["H1_ceiling"])
        row["coverage_minus_fixed_max"]=float(row["coverage"])-float(row["fixed_ceiling"])
    deltas=[]
    shifts=[]
    compare=["accuracy","coverage","all4","edge_bce","mean_linear_macs"]
    shift_fields=compare+["min_action_margin","mean_action_margin"]
    for k,a in table.items():
        name,checkpoint=k[-2:]
        if name not in LEARNED:continue
        base={f:a[f] for f in groups+["seed","method"]}
        peer=table[k[:-1]+("final" if checkpoint=="best" else "best",)]
        if checkpoint=="final":
            shifts.append(dict(**base,best_step=peer["checkpoint_step"],final_step=a["checkpoint_step"],
                               **{m:float(a[m])-float(peer[m]) for m in shift_fields}))
        if not name.startswith("online"):continue
        for comparator in (name.replace("online","preview"),"balanced","selected"):
            key=checkpoint if comparator.startswith("preview") else "control"
            b=table[k[:-2]+(comparator,key)]
            deltas.append(dict(**base,checkpoint=checkpoint,versus=comparator,
                               role="historical" if comparator=="selected" else "primary",
                               **{m:float(a[m])-float(b[m]) for m in compare}))
    return dict(router_seeds=rows,router_deltas=deltas,
                router_means=list(reduce(rows,groups+["method","checkpoint"],
                    ["coverage","accuracy","all4","edge_bce","accuracy_hit","accuracy_miss",
                     "coverage_minus_H1_max","coverage_minus_fixed_max","mean_unused","mean_blocked",
                     "numerical_alerts","perm_schedule_changes","perm_prediction_changes",
                     "min_action_margin","mean_action_margin"])),
                router_paired=list(reduce(deltas,groups+["method","checkpoint","versus","role"],compare)),
                router_final_minus_best=shifts,
                router_checkpoint_means=list(reduce(shifts,groups+["method"],shift_fields)))


def read_table(folder,rec,name,extra):
    if name not in rec["files"]:
        raise ValueError(f"Missing certification for {name}")
    with (folder/name).open(newline="",encoding="utf-8") as f:
        rows=[dict(row,**extra) for row in csv.DictReader(f)]
    if not rows:raise ValueError(f"Empty result file {name}")
    return rows


def run(a,build,receipt):
    base=a.out
    if not base.is_dir():
        print("No run directory",base)
        return
    jobs=[]
    pending=[]
    tables=defaultdict(list)
    for category in ("real","router","executor","joint","profile","smoke"):
        for marker in sorted((base/category).rglob("identity.json")):
            folder=marker.parent
            rel=folder.relative_to(base).as_posix()
            if category=="real" and folder.name.startswith("zinc-test-") and not a.include_test:continue
            records=[m for m in sorted(folder.glob("done-*.json")) if m.name!="done-test.json" or a.include_test]
            if not records:
                pending.append(rel)
                print("NOT COMPLETE",rel)
            for target in records:
                stage=target.stem[5:]
                rec=receipt(folder,stage,build)
                meta=read_json(marker)
                params=meta["settings"]
                kind=rec["kind"]
                entry=dict(job=rel,kind=kind,stage=stage,finished=rec["finished"],started=rec["started"],
                           receipt_sha256=sha256(target),python=rec["python"],hardware=rec["hardware"],
                           settings=params)
                if category=="executor":
                    for field in ("relabel_sign_changes","all_W_threshold_anomalies","completed_arms"):
                        entry[field]=rec["result"][field]
                jobs.append(entry)
                print("VERIFIED",stage,rel,flush=True)
                if a.cmd=="status" or stage=="smoke":continue
                def add(table,name,**extra):
                    tables[table].extend(read_table(folder,rec,name,extra))
                if kind=="real":
                    add("real_bounds","bounds.csv",panel=rel)
                    add("real_deadlines","deadlines.csv",panel=rel)
                elif kind=="profile":
                    add("profile_ratios","ratios.csv",panel=rel)
                elif kind=="router":
                    add("router","router_"+stage+"_summary.csv",steps=params["steps"])
                    if stage=="train":
                        from router import LEARNED
                        def projected(name,fields,**fixed):
                            return [{**fixed, **{k:r[k] for k in fields}}
                                    for r in read_table(folder,rec,name,{})]
                        common = dict(steps=params["steps"],seed=params["seed"])
                        tables["router_fixed_selection"].extend(projected("router_selection.csv",
                            ["j","selected","selected_equals_early","correct","expected_correct",
                             "threshold_discrepancy","hits","numerical_alerts"],**common))
                        for method in LEARNED:
                            tables["router_validation"].extend(projected(f"fits/{method}/validation.csv",
                                ["step","correct","coverage","edge_bce","numerical_alerts","margin_kind",
                                 "min_action_margin","mean_action_margin"],method=method,**common))
                            add("router_exploration",f"fits/{method}/exploration.csv",steps=params["steps"])
                elif kind=="joint":
                    add("joint_seeds","joint_"+stage+".csv")
                elif kind=="executor":
                    for t in ("summary","paired","factorial"):
                        add("executor_"+t,t+".csv",steps=params["steps"])
    if not jobs:print("No completed jobs in scope")
    if a.cmd=="status" or not jobs:return
    if "router" in tables:tables.update(router_tables(tables.pop("router")))
    if "joint_seeds" in tables:
        tables["joint_means"]=list(reduce(tables["joint_seeds"],
            ["steps","D","split","variant","method"],
            ["accuracy","coverage","all4","edge_bce","accuracy_hit","accuracy_miss"]))
    if "executor_summary" in tables:
        tables["executor_means"]=list(reduce(tables["executor_summary"],
            ["steps","D","step","variant","goal"],
            ["accuracy","accuracy_all_four","robust_order","robust_classification","min_pair_gap",
             "mean_abs_offset","shared_threshold_gap","centered_accuracy","ordered_raw_fail",
             "relabel_sign_changes","all_W_threshold_anomalies","bce"]))
        tables["executor_contrasts"]=list(reduce(tables["executor_factorial"],
            ["steps","D","step","goal","metric"],
            ["T_alone","Q_alone","T_given_Q","Q_given_T","interaction","both_minus_base"]))
    manifest=dict(release=build,includes_opened_tests=a.include_test,verified_jobs=jobs,incomplete=pending,
                  unit="seeds, sample SD; no pooling across depths, slacks, budgets or panels")
    name=("opened-" if a.include_test else "development-")+digest(manifest)[:12]
    out=base/"reports"/name
    with exclusive(out/".lock"):
        atomic_json(out/"jobs.json",manifest)
        files=["jobs.json"]
        for k,rows in sorted(tables.items()):
            atomic_csv(out/(k+".csv"),rows)
            files.append(k+".csv")
        with atomic(out/"SHA256SUMS") as f:
            for path in files:
                print(sha256(out/path),path,sep="  ",file=f)
        print("Report",out)
        if a.cmd=="collect":
            dest=out.with_suffix(".zip")
            with atomic(dest,binary=True) as f:
                with ZipFile(f,"w",ZIP_DEFLATED) as z:
                    for path in files+["SHA256SUMS"]:
                        z.write(out/path,arcname=name+"/"+path)
            print("Aggregate-only archive",dest,"SHA256",sha256(dest))
