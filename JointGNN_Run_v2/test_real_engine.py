"""Offline synthetic controls. Run python3 -B -m unittest -v test_real_engine."""
import json
import unittest
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from unittest.mock import patch

from jointgnn.core import Pairs, edges, graph
from jointgnn.graphs import sample
from real_engine import analyze


def terminal(depth, slot):
    s = sample(depth, (slot,))
    labels = dict(zip(s.queries, s.labels))
    es = edges(s.g)
    return dict(id=s.key, n=len(s.g), edges=es, labels=[labels.get(e) for e in es],
                topology=slot)


def brute(graphs, depth):
    """Direct all-word scores, common disjoint-union colours, exhaustive policies.

    Assign one final word to every record. Two different choices must separate
    by the earlier call decision or by the deadline, whichever comes first.
    Enumerating all assignments is deliberately limited to the tiny tests.
    """
    table = Pairs([graph(g["n"], g["edges"]) for g in graphs])
    ids = range(len(graphs))
    pairs = list(combinations(ids, 2))
    slots = [depth + 1] + list(range(2, depth + 1))  # D+1 denotes no call.
    words = ["".join("F" if t == slot else "W" for t in range(1, depth + 1))
             for slot in slots]
    histories = []
    c = table.base
    for t in range(depth):
        if t:
            c = table.step(c, "W")
        histories.append([Counter(c[a:b]) for a, b in zip([0] + table.end, table.end)])
    unlike = []
    for i, g in enumerate(graphs):
        queries = [(table.index[i][tuple(e)], y) for e, y in zip(g["edges"], g["labels"])
                   if y is not None]
        unlike.append([(a, b) for (a, u), (b, v) in combinations(queries, 2) if u != v])
    numerators = [{} for _ in graphs]
    for w in words:
        end = table.execute(w)
        for i in ids:
            numerators[i][w] = sum(table.key(end, a) != table.key(end, b) for a, b in unlike[i])
    values = [[Fraction(nums[w], len(q)) for w in words] for nums, q in zip(numerators, unlike)]
    best = dict.fromkeys("BSITG", Fraction(0))
    curve = [Fraction(0)] * (depth - 1)
    for choice in product(range(depth), repeat=len(graphs)):
        score = sum(values[i][choice[i]] for i in ids) / len(graphs)
        diff = [(i, j) for i, j in pairs if choice[i] != choice[j]]
        if not any(choice):
            best["B"] = score
        if not diff:
            best["S"] = max(best["S"], score)
        if all(histories[0][i] != histories[0][j] for i, j in diff):
            best["I"] = max(best["I"], score)
        if all(graphs[i]["topology"] != graphs[j]["topology"] for i, j in diff):
            best["T"] = max(best["T"], score)
        best["G"] = max(best["G"], score)
        for deadline in range(1, depth):
            for i, j in diff:
                t = min(deadline, slots[choice[i]] - 1, slots[choice[j]] - 1)
                if histories[t][i] == histories[t][j]:
                    break
            else:
                curve[deadline - 1] = max(curve[deadline - 1], score)
    best.update(P=curve[0], O=curve[-1])
    return numerators, list(map(len, unlike)), histories, best, curve


class TestRealEngine(unittest.TestCase):
    def compare_brute(self, graphs, depth):
        answer = analyze(graphs, depth)
        self.assertEqual(json.loads(json.dumps(answer, allow_nan=False)), answer)
        nums, qs, hist, bounds, curve = brute(graphs, depth)
        self.assertEqual([r["separated"] for r in answer["rows"]], nums)
        self.assertEqual([r["q"] for r in answer["rows"]], qs)
        self.assertEqual(answer["curve"], list(map(str, curve)))
        for k, v in bounds.items():
            self.assertEqual(answer[k], str(v), k)
        for t in range(1, depth):
            for i, j in combinations(range(len(graphs)), 2):
                a, b = (answer["rows"][k]["history"] for k in (i, j))
                if a is not None and b is not None:
                    self.assertEqual(a[t - 1] == b[t - 1], hist[t][i] == hist[t][j])
        return answer

    def test_full_position_controls(self):
        for d in (8, 12):
            with self.subTest(depth=d):
                result = analyze([terminal(d, j) for j in range(2, d + 1)], d)
                self.assertEqual(result["graphs"], d - 1)
                self.assertEqual(result["topology_groups"], d - 1)
                self.assertEqual(result["q_total"], 4 * (d - 1))
                self.assertEqual(result["graphs_with_position_effect"], d - 1)
                self.assertEqual(result["graphs_with_joint_gain"], d - 1)
                self.assertEqual(result["best_word_count_histogram"], {"1": d - 1})
                self.assertEqual(result["B"], "0")
                self.assertEqual(result["S"], f"1/{d - 1}")
                self.assertEqual(result["I"], f"3/{d - 1}")
                self.assertEqual(result["delta"], f"{d - 2}/{d - 1}")
                self.assertEqual(result["P"], "1" if d == 8 else "7/11")
                self.assertEqual(result["online_minus_first"], "0" if d == 8 else "4/11")
                self.assertEqual(result["curve"], [result["P"]] + ["1"] * (d - 2))
                for name in "OTG":
                    self.assertEqual(result[name], "1")
                for row in result["rows"]:
                    self.assertEqual((row["scored_edges"], row["q"]), (4, 4))
                    for w, numerator in row["separated"].items():
                        self.assertEqual(numerator, 4 * int(w[row["topology"] - 1] == "F"))
                for w, info in result["per_word"].items():
                    self.assertEqual(info["separated"], 4 * int("F" in w))
                h = result["histories"]
                self.assertEqual(h["graphs_by_I_eq_T"], 1)
                self.assertEqual(h["rounds"][0]["graph_pairs"], 10 if d == 12 else 0)

    def test_brute_nontrivial_histories_and_duplicate_topology(self):
        a, b = terminal(9, 5), terminal(9, 6)
        n = a["n"]
        # Reverse the vertex numbering, keep topology, and change the mask.
        es = [(n - 1 - v, n - 1 - u) for u, v in a["edges"]]
        labels = a["labels"][:]
        labels[labels.index(None)] = 2
        ordered = sorted(zip(es, labels))
        copy = dict(a, id="relabelled", edges=[e for e, _ in ordered], labels=[y for _, y in ordered])
        result = self.compare_brute([copy, b, a], 9)
        self.assertEqual(result["histories"]["rounds"][0]["representatives_refined"], 2)
        self.assertEqual(result["collisions"]["topology"]["graph_pairs"], 1)
        self.assertEqual(result["collisions"]["H0"]["mixed_topology_pairs"], 2)
        self.assertLess(Fraction(result["P"]), Fraction(result["O"]))

    def test_equal_graph_weight_and_no_imputed_histories(self):
        path = dict(id="p4", n=4, edges=[(0, 1), (1, 2), (2, 3)], labels=[0, 1, 1], topology=0)
        graphs = [path, dict(path, id="partial", labels=[0, None, 1]),
                  dict(id="p5", n=5, edges=path["edges"] + [(3, 4)], labels=[0, 1, 1, 0], topology=1),
                  dict(id="k4", n=4, edges=list(combinations(range(4), 2)),
                       labels=list(range(6)), topology=2)]
        with patch("real_engine._histories", side_effect=AssertionError("redundant history")):
            result = self.compare_brute(graphs, 3)
        self.assertEqual(result["B"], "3/8")
        self.assertEqual(result["q_total"], 22)
        self.assertEqual(result["per_word"]["WWW"]["separated"], 5)
        self.assertEqual(result["histories"]["rounds"], [])
        self.assertTrue(all(row["history"] is None for row in result["rows"]))

    def test_depth_two_disconnected_and_isolates(self):
        panel = [dict(id="s", n=8, edges=[(0, 2), (0, 3), (1, 4), (2, 6)],
                      labels=[-3, 7, None, -3], topology="one")]
        result = self.compare_brute(panel, 2)
        self.assertEqual(result["graphs_with_position_effect"], 0)
        self.assertEqual(len(result["curve"]), 1)

    def test_preflight_limits_before_pairs(self):
        k6 = dict(id="dense", n=6, edges=list(combinations(range(6), 2)),
                  labels=list(range(15)), topology=0)
        path = dict(id="sparse", n=4, edges=[(0, 1), (1, 2), (2, 3)], labels=[0, 1, 1], topology=1)
        with patch("real_engine.Pairs", side_effect=AssertionError("materialized over budget")):
            with self.assertRaisesRegex(ValueError, "max_pairs"):
                analyze([path], 3, max_pairs=13)
            with self.assertRaisesRegex(ValueError, "max_rows"):
                analyze([k6], 3, max_rows=215)
        result = analyze([k6], 3, max_pairs=36, max_rows=216)
        self.assertEqual(result["rows"][0]["ordered_triples"], 216)

    def test_invalid_panel_fails_as_a_unit(self):
        ok = dict(id="ok", n=3, edges=[(0, 2), (1, 2)], labels=[1, 2], topology="p3")
        for bad in [dict(ok, labels=[0, None]), dict(ok, labels=[True, 2]),
                    dict(ok, labels=[0]), dict(ok, edges=[(0, 2), (0, 2)])]:
            with self.assertRaises(ValueError):
                analyze([ok, dict(bad, id="bad")], 3)
        with self.assertRaises(ValueError):
            analyze([ok, ok], 3)


if __name__ == "__main__":
    unittest.main()
