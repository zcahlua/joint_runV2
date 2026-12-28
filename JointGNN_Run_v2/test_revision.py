"""v2 regressions on exact combinatorics and artificial logits, no CUDA or user data."""
from contextlib import redirect_stdout
import io
from itertools import combinations
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import executor
import layer_profile
import router
from jointgnn import plans


class Revision(unittest.TestCase):
    def test_active_margin(self):
        m=router.decision_margin
        self.assertAlmostEqual(m("online_pg","WWFWW",[-.4,.1,.001,0]),.1)
        self.assertAlmostEqual(m("online_sup","WWWWW",[-.4,-.1,-.03,-.04]),.03)
        self.assertEqual(m("online_sup","WFWWW",[0,.2,.3,.4]),0)
        self.assertAlmostEqual(m("preview_sup","WWFW",[.4,.7,.5]),.2)
        self.assertEqual(m("preview_pg","WWFW",[.3,.4,.4]),0)
        with self.assertRaises(ValueError):m("preview_pg","WWFW",[0])

    def test_balanced_matches_best_full_word(self):
        for d,slacks in ((11,[0]),(12,[0,1,3,4]),(16,[0,4]),(24,[0,4])):
            for slack in slacks:
                panel=plans.Panel(d,slack)
                def word(m):
                    return plans.fixed_word(m,panel,1,slots=(1,),d0=10)
                def hits(w):
                    return sum(plans.covers(d,(j,),w) for j in range(2,d+1))
                self.assertEqual(word("early"),word("selected"))
                self.assertEqual(hits(word("early")),1)
                self.assertEqual(hits(word("balanced")),slack+1)
                self.assertEqual(hits(word("balanced")),max(map(hits,plans.legal_words(panel.rounds,1))))
        with patch.object(router,"_validate",return_value=dict(hits=1,correct=22)):
            j,grid=router._select(None,None)
            self.assertEqual(j,2)
            self.assertEqual(sum(r["selected"] for r in grid),1)
            self.assertTrue(all(r["threshold_discrepancy"]==0 for r in grid))

    def test_executor_offset(self):
        def row(bias):
            return executor._core_scores((0,0,1,1),(bias-1,bias-1,bias+1,bias+1))
        a,b,c=row(0),row(4),row(10)
        self.assertEqual([r["robust_order"] for r in (a,b,c)],[1,1,1])
        self.assertEqual([r["robust_classification"] for r in (a,b,c)],[1,0,0])
        self.assertEqual([r["centered_accuracy"] for r in (a,b,c)],[1.,1.,1.])
        self.assertEqual(executor.threshold_diagnostics([b,b])["shared_threshold_possible"],1)
        x=executor.threshold_diagnostics([b,c])
        self.assertEqual((x["shared_threshold_possible"],x["ordered_raw_fail"]),(0,1.0))
        self.assertLess(x["shared_threshold_gap"],0)
        eps=executor.EPS
        tie=executor._core_scores((0,0,1,1),(-eps,-eps,eps,eps))
        self.assertFalse(executor.threshold_diagnostics([tie])["shared_threshold_possible"])

    def test_geometry(self):
        g=dict(n=128,edges=list(combinations(range(128),2)))
        result=layer_profile.geometry(g,128**2,128**3)
        self.assertEqual((result["P_fraction"],result["L_fraction"]),(1,1))
        self.assertEqual(result["estimate_bytes"],5519441920)
        self.assertEqual(result["required_free_bytes"],7359255894)
        self.assertAlmostEqual(result["F_W_linear_macs"],24.3316455696)

    def test_load_uses_the_requested_state_and_hash(self):
        calls=[]
        class Policy:
            def load_state_dict(self,state,strict):calls.append((state,strict))
            def requires_grad_(self,value):return self
            def eval(self):return self
        def fake_load(src,map_location,weights_only):
            self.assertTrue(weights_only)
            return src.name
        fit=dict(initial_sha256="init",best_sha256="a",final_sha256="b")
        with patch.dict(sys.modules,torch=SimpleNamespace(load=fake_load)), \
             patch.object(router,"_checked",return_value=fit), \
             patch.object(router,"_fresh",return_value=Policy()), \
             patch.object(router,"_signature",return_value="init"), \
             patch.object(router,"_frozen") as verify:
            for c in router.CHECKPOINTS:
                router._load(Path("."),{},dict(seed=0),"online_pg",c)
            self.assertEqual(calls,[("best.pt",True),("final.pt",True)])
            self.assertEqual([call.args[1] for call in verify.call_args_list],["a","b"])

    def test_validation_dispatch_each_control_once(self):
        import jointgnn
        # Real synthetic D11 population and exact ceilings, stub neural work only.
        fits={m:dict(best_step=25,identity=dict(steps=1000),tie_count=2,last_tie_step=50,
                     best_correct=22,final_correct=20 if m.startswith("online") else 22)
              for m in router.LEARNED}
        heads={(m,c):c for m,c in router.evaluation_grid() if m not in router.CONTROLS}
        heads["hand_online","control"]="hand"
        def forward(exe,policy,x,y,method,rounds,words):
            return (words,policy)
        def observe(items,panel,method,words,policy):
            if words is None:
                skip=method.startswith("online") and policy=="final"
                words=["W"*11 if skip else "WF"+"W"*9]*len(items)
            return [dict(sample=g.key,executed=w,j=g.A[0]) for g,w in zip(items,words)]
        def summary(meta,subset,rows,n):
            hit=sum(plans.covers(11,(r["j"],),r["executed"]) for r in rows)
            return dict(**meta,subset=subset,hits=hit,correct=2*n+2*hit)
        fake=SimpleNamespace(pack=lambda items,device:(None,None))
        with patch.object(jointgnn,"batch",fake,create=True), \
             patch.object(router,"_forward",side_effect=forward), \
             patch.object(router,"_observations",side_effect=observe), \
             patch.object(router,"_permutation"),patch.object(router,"_teacher",return_value=[]), \
             patch.object(router,"_summary",side_effect=summary),redirect_stdout(io.StringIO()):
            tables=router._evaluate(dict(batch=16),0,"val",None,heads,fits,2)
        data=tables["summary"]
        self.assertEqual(len(data),16)
        self.assertEqual(len(tables["graphs"]),250)
        self.assertEqual(len({(r["method"],r["checkpoint"]) for r in data}),16)
        self.assertEqual([r["correct"] for r in data if r["method"]=="online_pg"],[22,20])
        self.assertEqual([r["checkpoint_step"] for r in data if r["method"]=="preview_pg"],[25,1000])
        self.assertTrue(all(r["H1_hits_max"]==7 for r in data))


if __name__=="__main__":
    unittest.main()
