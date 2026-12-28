"""Offline, standard-library checks only. No models, training graphs or CUDA."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from common import atomic_json, sha256
import executor as ex


class TestExecutorProtocol(unittest.TestCase):
    def test_budgets_and_split(self):
        self.assertEqual(ex._snapshots("smoke", 2), [0, 2])
        for n in (93, 500, 1000):
            self.assertEqual(ex._snapshots("train", n), [s for s in (0, 93, 500, 1000) if s <= n])
        for mode, steps in (("train", 2), ("train", 94), ("smoke", 93), ("eval", 1000)):
            with self.assertRaises(ValueError):
                ex._snapshots(mode, steps)
        for depth in (3, 8, 11, 12, 24):
            with self.assertRaises(ValueError):
                ex.run(None, {}, 0, 93, "train", depth)

    def test_raw_ties_and_sign(self):
        labels = (0, 1, 0, 1)
        scores = ex._core_scores(labels, (1., 2., 1., 2.))
        self.assertEqual((scores["robust_order"], scores["accuracy"], scores["accuracy_all_four"]),
                         (1, .5, 0))
        scores = ex._core_scores(labels, (0., -1., 0., -1.))
        self.assertEqual((scores["robust_reverse"], scores["correct"]), (1, 0))
        scores = ex._core_scores(labels, (0., ex.EPS, 0., ex.EPS))
        self.assertEqual(scores["robust_order"], 0)
        self.assertEqual(ex._core_scores(labels, (0.,)*4)["bce"], math.log(2.))
        with self.assertRaises(ValueError):
            ex._core_scores(labels, (math.nan, 1., 2., 3.))

    def test_factorial_and_pairing(self):
        rows = []
        for variant, value in zip(ex.VARIANTS, (1., 3., 4., 8.)):
            for step in (0, 2):
                for goal in ex.GOALS:
                    score = value if step and goal == "true" else 0.
                    rows.append(dict(step=step, variant=variant, goal=goal,
                                     **dict.fromkeys(ex.METRICS, score)))
        paired, factorial = ex._contrasts(rows, [0, 2], {})
        self.assertEqual(paired[-1]["true_minus_half"], 8.)
        self.assertEqual(factorial[-1]["interaction"], 2.)
        rows[0][ex.METRICS[0]] = 1.
        with self.assertRaises(ValueError):
            ex._contrasts(rows, [0, 2], {})

    def test_arm_receipt(self):
        spec = dict(stage="smoke", seed=0, D=4, variant="Q", goal="true",
                    snapshots=[0, 2], steps=2, protocol_sha256="mock")
        tables = {name: [] for name in ("summary", "graphs", "transport", "checks")}
        for s in spec["snapshots"]:
            row = dict(spec, step=s)
            tables["summary"].append(dict(row, graphs=3, covered=3, calls=3, blocked=0, edges=12))
            for j in range(2, 5):
                for table in ("graphs", "checks"):
                    tables[table].append(dict(row, j=j))
                for t in range(1, 5):
                    for orientation in ("fwd", "rev"):
                        tables["transport"].append(dict(row, j=j, t=t, orientation=orientation))
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            atomic_json(folder / "metrics.json", tables)
            for name in ("step_0.pt", "step_2.pt", "updates.csv"):
                (folder / name).write_text("mock", encoding="utf-8")
            files = {p.name: sha256(p) for p in folder.iterdir()}
            atomic_json(folder / "receipt.json", dict(spec=spec, files=files))
            self.assertEqual(ex._arm(folder, {}, spec, None, None, None), (tables, True))
            with self.assertRaises(ValueError):
                ex._arm(folder, {}, dict(spec, seed=1), None, None, None)
            (folder / "updates.csv").write_text("changed", encoding="utf-8")
            with self.assertRaises(ValueError):
                ex._arm(folder, {}, spec, None, None, None)
        tables["transport"].pop()
        with self.assertRaises(ValueError):
            ex._validate_tables(tables, spec)


if __name__ == "__main__":
    unittest.main()
