"""P5-C bookkeeping on artificial rows only. No neural imports or model runs."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import router


def fake(values):
    return SimpleNamespace(detach=lambda: SimpleNamespace(tolist=lambda: values))


def observation(word, j, logits, *, request=None, blocked=None, slack=0, detailed=True):
    panel = router.plans.Panel(len(word)-slack, slack)
    labels = (0, 1, 0, 1)
    item = SimpleNamespace(key=f"mock-{j}", A=(j,), labels=labels)
    trace = SimpleNamespace(executed=[word], requested=[request or word], logits=None,
                            blocked=[blocked or "0"*len(word)])
    bce = sum(math.log1p(math.exp((1-2*y)*z)) for z, y in zip(logits, labels))/4
    work = dict(calls=word.count("F"), unused=1-word.count("F"), router_queries=0,
                joint_witnesses=0, marginal_witnesses=0, router_macs=0, linear_macs=0)
    return router._observations([item], panel, "online_pg", trace, fake([logits]),
                                fake([bce]), [work], detailed=detailed)[0]


class RouterProtocol(unittest.TestCase):
    def test_feedback_and_empty_condition(self):
        miss = observation("WWWW", 3, [0.]*4)
        hit = observation("WWFW", 3, [-1., 1., -1., 1.])
        self.assertEqual((miss["first_word_error"], miss["correct"], hit["all4"]), (3, 2, 1))
        self.assertIsNone(router._metrics([miss])["accuracy_hit"])
        self.assertIsNone(router._metrics([hit])["accuracy_miss"])
        metrics = router._metrics([miss, hit])
        self.assertEqual((metrics["accuracy"], metrics["coverage"], metrics["accuracy_miss"]),
                         (.75, .5, .5))
        self.assertLess(metrics["bce_identity_error"], 1e-12)
        with patch.object(router.plans, "target", side_effect=AssertionError("supervision leaked")):
            observation("WWWW", 3, [0.]*4, detailed=False)

    def test_caps_signs_and_slack(self):
        accepted = observation("WWWFW", 3, [-1., 1., -1., 1.], slack=1)
        self.assertEqual((accepted["covered"], accepted["first_word_error"]), (1, 3))
        blocked = observation("WFWW", 3, [0.]*4, request="WFFW", blocked="0010")
        self.assertEqual((blocked["rejected"], blocked["unused"]), (1, 0))
        self.assertEqual(observation("WWWW", 2, [-1e-8, 0., 0., 0.])["numerical_alert"], 1)
        with self.assertRaises(RuntimeError):
            observation("WFFW", 3, [0.]*4)
        with self.assertRaises(RuntimeError):
            observation("WFWW", 3, [0.]*4, request="WFFW")
        with self.assertRaises(FloatingPointError):
            observation("WFW", 2, [0.]*4)

    def test_paired_sampling_and_word_grid(self):
        with patch.object(router.graphs, "sample", side_effect=lambda d, a: (d, a[0])):
            a, b = (list(router._draws(1, 100, 16, False)) for _ in range(2))
            self.assertEqual(a, b)
            self.assertEqual({panel.D for _, panel, _ in a}, set(range(4, 11)))
            for _, panel, items in a:
                self.assertEqual(len(items), 16)
                self.assertTrue(all(d == panel.D and 2 <= j <= d for d, j in items))
            self.assertEqual([p.D for _, p, _ in router._draws(0, 2, 16, True)], [4, 6])
        panel = router.plans.Panel(5, 1)
        words = list(router._words("random", panel, [None, None], 2))
        self.assertEqual({w[0].index("F")+1 for w in words}, set(range(2, 7)))
        self.assertTrue(all(u == v for u, v in words))
        self.assertEqual(list(router._words("online_pg", panel, [None], 2)), [None])

    def test_stage_isolation_and_checkpoint_identity(self):
        all_names = [f for stage in ("smoke", "train", "test") for f in router._artifacts(stage)]
        self.assertEqual(len(all_names), len(set(all_names)))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "steps.csv"
            router._csv_once(root, name, [dict(step=1)])
            router._csv_once(root, name, [dict(step=1)])
            with self.assertRaises(RuntimeError):
                router._csv_once(root, name, [dict(step=2)])
            path = root / "receipt.json"
            data = dict(identity=dict(seed=2), files=router._stamps(root, [name]))
            router.atomic_json(path, data)
            self.assertEqual(router._checked(path, dict(seed=2), [name]), data)
            with self.assertRaises(ValueError):
                router._checked(path, dict(seed=1), [name])
            (root / name).write_text("changed")
            with self.assertRaises(ValueError):
                router._checked(path, dict(seed=2), [name])


if __name__ == "__main__":
    unittest.main()
