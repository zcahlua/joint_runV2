"""Synthetic data only. No contact with user caches, networks or accelerators."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import panels,layer_profile,reporting,run
from common import atomic_json,read_json,sha256
from ceilings import ceilings
from jointgnn.graphs import sample

NX=find_spec("networkx") is not None


def tiny(split="val",key="example"):
    return dict(id=key,n=4,split=split,
                edges=[[0,1,1],[1,0,1],[1,2,2],[2,1,2],[2,3,2],[3,2,2]])


def tu_example(root,name):
    for stem,lines in {"graph_indicator":"1\n1\n1\n1\n","A":"1,2\n2,1\n2,3\n3,4\n4,4\n",
                       "node_labels":"0\n0\n1\n0\n","edge_labels":"1\n1\n2\n2\n0\n"}.items():
        (root/(name+"_"+stem+".txt")).write_text(lines)


class Package(unittest.TestCase):
    def test_dp_and_descriptors(self):
        from e4_bounds import selfcheck
        from real_data import structure_descriptors
        from itertools import combinations
        self.assertEqual(selfcheck()["three_graph_score_matrices"],512)
        info=structure_descriptors(dict(n=4,edges=list(combinations(range(4),2))))
        self.assertEqual((info["triangles"],info["four_cycles"]),(4,3))

    def test_zinc_and_split_boundary(self):
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)/"fake.jsonl"
            f.write_text("bad training data\n"+json.dumps(tiny())+"\ninvalid unopened tail\n")
            meta=Path(str(f)+".source.json")
            sizes=dict(train=1,val=1,test=1)
            atomic_json(meta,dict(source="torch_geometric.datasets.ZINC",subset=True,counts=sizes,
                        created="fixture",torch="mock",pyg="mock",python="mock",
                        processed_sha256=dict.fromkeys(sizes,"0"*64),sha256=sha256(f)))
            with patch.object(panels,"SIZES",sizes):
                rows,src=panels.zinc_json(f,"val")
                self.assertEqual(rows[0]["labels"],[1,2,2])
                self.assertEqual(src["records"],1)
            with self.assertRaises(ValueError):panels.zinc_json(f,"val")
            for bad in ([[0,1,1]],[[0,1,1],[1,0,2]],[[0,0,1]],[[0,1,1],[0,1,1]]):
                with self.assertRaises(ValueError):panels.collapsed(3,bad)

    def test_tu_and_cap(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            for name,target,labels in [("MUTAG","edge",[1,2,2]),("PROTEINS","node-equal",[1,0,0]),
                                       ("COLLAB","all-pairs",[0,1,2])]:
                tu_example(root,name)
                rows,src=panels.tu(root,name,target)
                self.assertEqual(src["loops_removed"],1)
                self.assertEqual(rows[0]["labels"],labels)
                self.assertEqual(panels.select(rows,3,100,100,0)[1],{"node_cap":1})
            rows=[dict(rows[0],id=str(i)) for i in range(10)]
            self.assertEqual(panels.select(rows,4,100,100,3),panels.select(rows[::-1],4,100,100,3))

    def test_ceilings_call_before_deadline(self):
        for d,h1,h2 in [(8,7,7),(9,7,8),(11,7,10)]:
            rows=[sample(d,(i,)) for i in range(2,d+1)]
            result=ceilings(rows,0)
            self.assertEqual((result["H1_hits_max"],result["H2_hits_max"]),(h1,h2))
            self.assertEqual(ceilings(rows,1)["fixed_hits_max"],2)

    def test_test_locks_and_gpu(self):
        for flags in ["router --stage test","real --split test","real --open-test",
                      "router --seeds 0 0","executor --depths 4 4"]:
            with self.assertRaises(ValueError):run.validate(run.parser().parse_args(flags.split()))
        with tempfile.TemporaryDirectory() as t:
            for flags in ["router --stage test --open-test","real --split test --open-test"]:
                with self.assertRaises(FileNotFoundError),patch.object(run,"release",return_value="fake"):
                    run.main(flags.split()+["--out",t])
        for token in ("","0,1","-1"):
            with patch.dict(os.environ,CUDA_VISIBLE_DEVICES=token),self.assertRaises(ValueError):
                run.gpu_ready()

    def test_joint_followup(self):
        import joint_followup
        a=run.parser().parse_args(["joint","--variant","Q"])
        self.assertEqual(a.stage,"smoke")
        with self.assertRaises(ValueError):
            run.validate(run.parser().parse_args(["joint","--variant","Q","--stage","test"]))
        def fake(n,h):
            return dict(graphs=n,edges=4*n,correct=2*n+2*h,hits=h,calls=n,blocked=0,linear_macs=1,
                        joint_rows=n,extra_T=0,extra_Q=0,accuracy=.5+.5*h/n,coverage=h/n,
                        edge_bce=.6,all4=h/n,accuracy_hit=1 if h else None,
                        accuracy_miss=.5 if h<n else None)
        merged=joint_followup.merge([fake(16,0),fake(7,7)])
        self.assertEqual((merged["hits"],merged["graphs"]),(7,23))
        self.assertEqual(merged["accuracy_hit"],1)
        self.assertEqual(merged["accuracy_miss"],.5)
        self.assertAlmostEqual(merged["accuracy"],60/92)

    def test_mocked_stage_dispatch_and_aggregate(self):
        import router
        from common import atomic_csv,exclusive
        def stub(out,cfg,seed,steps,stage):
            rows=[]
            for m,checkpoint in router.evaluation_grid():
                rows.append(dict(seed=seed,method=m,checkpoint=checkpoint,
                                 checkpoint_step=25 if checkpoint=="best" else steps,
                                 min_action_margin=.2,mean_action_margin=.3,
                                 split="val" if stage=="train" else "test",
                                 D=11 if stage=="train" else 16,slack=0,subset="all",coverage=.5,
                                 accuracy=.75,all4=.5,edge_bce=.5,accuracy_hit=1,accuracy_miss=.5,
                                 mean_unused=0,mean_blocked=0,H1_ceiling=.7,fixed_ceiling=.1,
                                 mean_linear_macs=9,numerical_alerts=0,perm_schedule_changes=0,
                                 perm_prediction_changes=0))
            name=f"router_{stage}_summary.csv"
            atomic_csv(out/name,rows)
            stamps={name:sha256(out/name)}
            if stage=="train":
                def save(filename,row):
                    atomic_csv(out/filename,[row])
                    stamps[filename]=sha256(out/filename)
                save("router_selection.csv",dict(j=2,selected=1,selected_equals_early=1,correct=22,
                     expected_correct=22,threshold_discrepancy=0,hits=1,numerical_alerts=0,logits="PRIVATE"))
                for method in router.LEARNED:
                    save(f"fits/{method}/validation.csv",dict(step=25,correct=22,coverage=.1,edge_bce=.7,
                         numerical_alerts=0,margin_kind="winner_gap",min_action_margin=0,
                         mean_action_margin=.5,words="PRIVATE"))
                    filename=f"fits/{method}/exploration.csv"
                    atomic_csv(out/filename,[dict(seed=seed,method=method,D=4,j=2,draws=16)])
                    stamps[filename]=sha256(out/filename)
            result=dict(identity=dict(seed=seed,steps=steps),files=stamps)
            atomic_json(out/f"router_{stage}.json",result)
            return result
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()), \
              patch.object(run,"release",return_value="fixture"),patch.object(run,"gpu_ready",return_value={}), \
              patch.object(run,"exclusive",side_effect=lambda path:exclusive(Path(t)/"mock.lock" if path.parent==Path("/tmp") else path)), \
              patch.object(router,"run",side_effect=stub) as dispatch:
            args=["router","--out",t]
            run.main(args+["--seeds","0"])
            opening=args+["--stage","test","--open-test"]
            with self.assertRaises(FileNotFoundError):run.main(opening)
            run.main(args)
            run.main(opening)
            run.main(opening)
            self.assertEqual(dispatch.call_count,10)
            for allowed in (False,True):
                run.main(["collect","--out",t]+(["--include-test"] if allowed else []))
                archives=Path(t)/"reports"
                path=next(archives.glob("opened*.zip" if allowed else "development*.zip"))
                with ZipFile(path) as z:
                    raw=z.read(next(n for n in z.namelist() if n.endswith("router_means.csv")))
                    self.assertEqual(b"test" in raw,allowed)
                    self.assertIn(b"val",raw)
                    for n in z.namelist():self.assertNotIn(b"PRIVATE",z.read(n))

    def test_paired_comparison(self):
        rows=[]
        for i in range(2):
            import router
            for m,checkpoint in router.evaluation_grid():
                coverage={"online_pg":.5,"balanced":.4,"selected":.1}.get(m,.3)
                if checkpoint=="final" and m=="online_pg":coverage+=.1
                item=dict(steps=500,split="val",D=11,slack=0,subset="all",method=m,seed=i,
                          checkpoint=checkpoint,checkpoint_step=25 if checkpoint=="best" else 500,
                          min_action_margin=.2,mean_action_margin=.3,
                          coverage=coverage,accuracy=.5,all4=0,edge_bce=.7,
                          accuracy_hit="",accuracy_miss=.5,mean_unused=0,mean_blocked=0,
                          H1_ceiling=.7,fixed_ceiling=.1,mean_linear_macs=10,numerical_alerts=0,
                          perm_schedule_changes=0,perm_prediction_changes=0)
                rows.append(item)
        tab=reporting.router_tables(rows)
        self.assertEqual(len(tab["router_paired"]),12)
        paired={(r["checkpoint"],r["versus"]):r for r in tab["router_paired"] if r["method"]=="online_pg"}
        self.assertAlmostEqual(paired["best","preview_pg"]["coverage_mean"],.2)
        self.assertAlmostEqual(paired["final","preview_pg"]["coverage_mean"],.3)
        self.assertAlmostEqual(paired["best","balanced"]["coverage_mean"],.1)
        self.assertEqual(paired["best","selected"]["role"],"historical")
        self.assertEqual(len(tab["router_means"]),16)
        shifts=[r for r in tab["router_checkpoint_means"] if r["method"]=="online_pg"]
        self.assertAlmostEqual(shifts[0]["coverage_mean"],.1)
        with self.assertRaises(ValueError):
            reporting.router_tables(rows+rows[:1])
        self.assertEqual(tab["router_means"][0]["accuracy_hit_n"],0)
        self.assertFalse(tab["router_means"][0]["all_five"])

    @unittest.skipUnless(NX,"optional NetworkX required for regular graph generation")
    def test_profile_inputs(self):
        args=SimpleNamespace(nodes=40,tu=None,replicates=1,seed=0)
        cases=list(layer_profile.cases(args))
        self.assertEqual([d for d,row in cases],[4,8,16,32])
        for d,row in cases:self.assertEqual(2*len(row["edges"]),d*row["n"])

    @unittest.skipUnless(NX,"optional NetworkX required for panel integration")
    def test_cli_cpu_resume_and_archive(self):
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()), \
                patch.object(run,"release",return_value="fixture"),patch.dict(os.environ):
            base=Path(t)
            f=base/"standin.jsonl"
            f.write_text(json.dumps(tiny())+"\n")
            dest=base/"outputs"
            flags=["real","--pilot","--data",str(f),"--out",str(dest)]
            run.main(flags)
            run.main(flags)
            family=dest/"real"/"zinc-val-pilot-edge-D6"
            data=read_json(family/"panel.json")
            self.assertEqual(data["counts"]["eligible"],1)
            self.assertEqual(data["O_minus_P"],"0")
            for name in run.TU:
                tu_example(base,name)
                run.main(["real","--dataset",name,"--data",t,"--out",str(dest)])
            run.main(["collect","--out",str(dest)])
            with ZipFile(next((dest/"reports").glob("*.zip"))) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual({Path(p).name for p in z.namelist()},
                                 {"real_bounds.csv","real_deadlines.csv","SHA256SUMS","jobs.json"})
            f.write_text(json.dumps(tiny(key="changed"))+"\n")
            with self.assertRaises(ValueError):run.main(flags)
            (family/"panel.json").write_text("{}")
            with self.assertRaises(ValueError):run.main(["status","--out",str(dest)])
