"""Проверки на учебной выборке. Запуск: python3 -m unittest -v."""
import unittest
from math import dist, hypot
from tempfile import TemporaryDirectory
from pathlib import Path

from main import BASE, compare, load_sessions, recommend, stability
from kohonen import cluster_scores, normalize, train, training_plan


def partition(labels):
    return {tuple(i for i, t in enumerate(labels) if t == j) for j in set(labels)}


class TestLab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_sessions(BASE / "sessions.csv")
        cls.result = compare(cls.raw, 4, 150, 2026, 1)

    def test_scale_and_choice(self):
        z, scale = normalize(self.raw)
        self.assertAlmostEqual(max(hypot(*p) for p in z), 1)
        self.assertAlmostEqual(scale, hypot(91, 84))
        scores = cluster_scores(self.raw)
        self.assertEqual(max(scores, key=scores.get), 4)

    def test_first_update(self):
        initial, plan = training_plan(24, 4, 150, 2026)
        for w in initial:
            self.assertAlmostEqual(hypot(*w), 1)
        z = self.result["normalized_points"]
        self.assertEqual(plan[0][2][0], 6)
        for flag in (False, True):
            model = train(z, initial, [(0.5, 0.6, (6,))], fatigue=flag)
            self.assertEqual(model.wins, (0, 0, 0, 1))
            self.assertEqual(model.weights[:3], initial[:3])
            self.assertAlmostEqual(model.weights[3][0], (z[6][0] + initial[3][0])/2)

    def test_metrics_and_projection(self):
        for mode, model in self.result["methods"].items():
            neurons = model["neurons"]
            self.assertEqual(sum(n["wins"] for n in neurons), 3600)
            self.assertEqual([n["assigned"] for n in neurons],
                             [0, 12, 0, 12] if mode == "wta" else [6]*4)
            mse = sum(min(dist(z, n["weight"]) for n in neurons)**2
                      for z in self.result["normalized_points"]) / len(self.raw)
            self.assertAlmostEqual(mse, model["mse"])
            for n in neurons:
                if n["assigned"]:
                    delta = [c-q for c, q in zip(n["centroid"], n["endpoint"])]
                    self.assertAlmostEqual(sum(x*y for x, y in zip(delta, n["weight"])), 0)
                else:
                    self.assertIsNone(n["endpoint"])

    def test_control(self):
        target = partition(self.result["methods"]["fatigue"]["labels"])
        for positive in (False, True):
            for row in stability(self.raw, 4, 150, positive=positive):
                if positive or row["mode"] == "fatigue":
                    self.assertEqual(partition(row["labels"]), target)
                else:
                    self.assertLess(row["active"], 4)

    def test_query(self):
        self.assertEqual(recommend((82, 68), self.result)["neuron"], 2)
        self.assertEqual(recommend((20, 15), self.result)["neuron"], 4)

    def test_invalid_data(self):
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "bad.csv"
            f.write_text("energy,novelty\n1,2\n3,4\n5,105\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_sessions(f)


class TestMatrix(unittest.TestCase):
    def test_variant_13(self):
        from main import load_variant
        raw = load_variant(BASE / "variant_13.csv", 13)
        self.assertEqual(raw, [(-20,-17), (-18,-17), (5,-1), (4,0), (5,0), (-16,-16),
                               (-15,-14), (-14,-12), (-16,-15), (-15,-11), (-16,-12), (-17,-14)])
        scores = cluster_scores(raw)
        self.assertEqual(max(scores, key=scores.get), 2)
        self.assertAlmostEqual(scores[2], 0.8810766015)
        model = compare(raw, 2, 150, 2026, 1)
        self.assertAlmostEqual(model["scale"], hypot(20, 17))
        for mode in model["methods"].values():
            self.assertEqual(mode["labels"], [1,1,2,2,2,1,1,1,1,1,1,1])
            self.assertEqual(sum(n["wins"] for n in mode["neurons"]), 1800)
            self.assertAlmostEqual(mode["rms"], 0.08994555)
            for n in mode["neurons"]:
                self.assertLess(dist(n["centroid"], n["endpoint"]), 0.007)

    def test_variant_13_stability(self):
        from main import load_variant
        raw = load_variant(BASE / "variant_13.csv", 13)
        target = partition([1,1,2,2,2,1,1,1,1,1,1,1])
        runs = stability(raw, 2, 150)
        for mode, count in (("wta", 15), ("fatigue", 20)):
            self.assertEqual(sum(partition(r["labels"]) == target
                                 for r in runs if r["mode"] == mode), count)

    def test_variant_file(self):
        from main import load_variant
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "variants.csv"
            file.write_text("variant,x1,x2\n1,-3,2\n2,1,-1\n1,0,1\n1,2,-3\n1,2,-3\n", encoding="utf-8")
            self.assertEqual(load_variant(file, 1), [(-3, 2), (0, 1), (2, -3), (2, -3)])
            with self.assertRaises(ValueError):
                load_variant(file, 13)

    def test_matrix_charts(self):
        from main import save
        from xml.etree import ElementTree
        points = [(-12, 14), (3, -6), (-11, 12), (1, -8)]
        result = compare(points, 2, 20, 42, 1)
        result["variant"] = 1
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            save(folder, points, result)
            for name in ("points", "normalized", "scaled"):
                tree = ElementTree.parse(folder / (name + ".svg"))
                self.assertIn("x₁", "".join(tree.getroot().itertext()))
            header = (folder / "assignments.csv").read_text(encoding="utf-8-sig").splitlines()[0]
            self.assertEqual(header, "id,x1,x2,z1,z2,wta,fatigue")


if __name__ == "__main__":
    unittest.main()
