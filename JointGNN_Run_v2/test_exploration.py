"""Exact counts and artificial P5-C steps only. No model or graph construction."""
from fractions import Fraction
from itertools import product
import unittest

from exploration import summarize


def batch(step, d, draws, method="online_pg"):
    return dict(step=step, seed=7, method=method, D=d, draws=len(draws),
                sample_keys=" ".join(f"d{d}-a{j}-base" for j, _ in draws),
                executed=" ".join(word for _, word in draws))


class Exploration(unittest.TestCase):
    def test_half_probability_exact_enumeration(self):
        # t=1 is fixed W. With iid fair requests at 2..10, the cap blocks
        # every F after the first. Enumerate all equally likely request words.
        draws = []
        for requests in product("WF", repeat=9):
            word = ["W"]*10
            if "F" in requests:
                word[1 + requests.index("F")] = "F"
            draws.append((10, "".join(word)))
        history = [batch(i//16+1, 10, draws[i:i+16]) for i in range(0, len(draws), 16)]
        cell, = summarize(history, 7, "online_pg")
        self.assertEqual([cell[f"first_F_{t}"] for t in range(2, 11)],
                         [256, 128, 64, 32, 16, 8, 4, 2, 1])
        self.assertEqual((cell["draws"], cell["reached"], cell["hit"], cell["unused"]),
                         (512, 2, 1, 1))
        self.assertEqual((cell["reach_rate"], cell["hit_rate"], cell["hit_given_reached"]),
                         (1/256, 1/512, .5))

        # D is shared by a batch, uniform on 4..10. Each draw has j uniform
        # on 2..D. These are expectations per fit under a constant fair policy.
        n_d10 = Fraction(1000, 7) * 16
        n_j10 = n_d10 / 9
        self.assertEqual(n_j10, Fraction(16000, 63))
        reach10 = Fraction(cell["reached"], cell["draws"])
        first10 = Fraction(cell["first_F_10"], cell["draws"])
        self.assertEqual(n_d10 * reach10, Fraction(125, 14))
        self.assertEqual(n_d10 * first10, Fraction(125, 28))
        self.assertEqual(n_j10 * reach10, Fraction(125, 126))
        self.assertEqual(n_j10 * first10, Fraction(125, 252))
        # A first F at t=10 is a hit only if j=10. Condition on the
        # common D before multiplying probabilities across the 16 draws.
        no_hit_in_batch = Fraction(6, 7) + (1 - first10 / 9)**16 / 7
        self.assertAlmostEqual(float(no_hit_in_batch**1000), .6093588840608)

    def test_partition_blocks_denominators_and_mixed_batches(self):
        row = batch(100, 4, [(3, "WFWW"), (3, "WWFW"), (3, "WWWF"), (3, "WWWW"),
                             (2, "WWWW"), (4, "WWFW")])
        row.update(hits=1, pg_mixed=1)
        history = [row, batch(99, 4, [(3, "WWWW")]), batch(101, 4, [(3, "WWFW")]),
                   batch(102, 5, [(3, "WWFWW")])]
        early, mid, end, next_block, deeper = summarize(history, 7, "online_pg")
        self.assertEqual((early["j"], early["reached"], early["hit_given_reached"]), (2, 1, 0))
        self.assertEqual((mid["block_start"], mid["block_end"], mid["D"], mid["j"]),
                         (1, 100, 4, 3))
        self.assertEqual((mid["draws"], mid["reached"], mid["premature"], mid["hit"],
                          mid["late"], mid["unused"]), (5, 4, 1, 1, 1, 2))
        self.assertEqual((mid["reach_rate"], mid["hit_rate"], mid["hit_given_reached"]),
                         (.8, .2, .25))
        self.assertEqual((mid["batches"], mid["pg_mixed_batches"]), (2, 1))
        self.assertEqual((end["reached"], end["pg_mixed_batches"]), (0, 1))
        self.assertIsNone(end["hit_given_reached"])
        self.assertEqual((next_block["block_start"], next_block["block_end"],
                          next_block["hit"], deeper["D"]), (101, 102, 1, 5))
        self.assertEqual(set(mid), set(deeper))
        self.assertNotIn("sample_keys", mid)
        self.assertNotIn("executed", mid)
        self.assertNotIn("d4-a", str(mid))

    def test_same_budget_definition_for_all_heads(self):
        for method in ("preview_sup", "preview_pg", "online_sup", "online_pg"):
            with self.subTest(method=method):
                row = batch(1, 4, [(4, "WWFW"), (4, "WWWF")], method)
                cell, = summarize([row], 7, method)
                self.assertEqual((cell["method"], cell["reached"], cell["hit"]), (method, 1, 1))
                self.assertEqual(cell["pg_mixed_batches"], 1 if method.endswith("_pg") else None)

    def test_reject_malformed_histories(self):
        row = batch(1, 4, [(2, "WFWW")])
        for change in (dict(step=0), dict(draws=2), dict(seed=0), dict(method="online_sup"),
                       dict(sample_keys="d4-a1-base"), dict(sample_keys="d4-a2-3-base"),
                       dict(sample_keys="d6-a2-base"), dict(executed="WFWWW"),
                       dict(executed="FWWW"), dict(executed="WFFW"), dict(executed="WXWW"),
                       dict(hits=0), dict(pg_mixed=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize([{**row, **change}], 7, "online_pg")
        for rows in ([], [row, row]):
            with self.assertRaises(ValueError):
                summarize(rows, 7, "online_pg")


if __name__ == "__main__":
    unittest.main()
