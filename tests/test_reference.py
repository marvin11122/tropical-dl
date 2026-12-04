import math
import unittest

from tropicaldl import NEG_INF, TropicalLinear, logsumexp, max_plus_matvec
from tropicaldl.algebra import logsumexp_weights
from tropicaldl.ir import Graph, Node, Op


class AlgebraTests(unittest.TestCase):
    def test_max_plus_matvec_and_first_tie(self):
        y, arg = max_plus_matvec([[1, 1], [-2, 4]], [3, 3])
        self.assertEqual(y, [4, 7])
        self.assertEqual(arg, [0, 1])

    def test_empty_and_negative_infinity(self):
        self.assertEqual(logsumexp([], 0.5), NEG_INF)
        self.assertEqual(logsumexp([NEG_INF, NEG_INF], 1.0), NEG_INF)

    def test_softmax_weights_sum_to_one(self):
        p = logsumexp_weights([1000.0, 999.0, NEG_INF], 0.7)
        self.assertAlmostEqual(sum(p), 1.0)
        self.assertEqual(p[2], 0.0)

    def test_temperature_validation(self):
        with self.assertRaises(ValueError):
            logsumexp([1.0], 0.0)


class LayerTests(unittest.TestCase):
    def test_hard_forward_backward(self):
        layer = TropicalLinear([[1, 1], [0, 2]])
        y, cache = layer.forward([2, 2])
        self.assertEqual(y, [3, 4])
        gx, gw = layer.backward([1, 2], cache)
        self.assertEqual(gx, [1, 2])
        self.assertEqual(gw, [[1, 0], [0, 2]])

    def test_soft_forward_backward(self):
        layer = TropicalLinear([[0, 0]])
        y, cache = layer.forward([0, 0], tau=1.0)
        self.assertAlmostEqual(y[0], math.log(2.0))
        gx, gw = layer.backward([2.0], cache)
        self.assertAlmostEqual(gx[0], 1.0)
        self.assertAlmostEqual(gx[1], 1.0)


class IRTests(unittest.TestCase):
    def test_topological_order(self):
        graph = Graph()
        graph.add(Node("x", Op.INPUT, shape=(4,)))
        graph.add(Node("layer", Op.MAX_PLUS, ("x",), shape=(8,)))
        plan = graph.compile(("layer",))
        self.assertEqual([n.name for n in plan.nodes], ["x", "layer"])

    def test_cycle_rejected(self):
        graph = Graph()
        graph.add(Node("a", Op.MAX_PLUS, ("b",)))
        graph.add(Node("b", Op.MAX_PLUS, ("a",)))
        with self.assertRaises(ValueError):
            graph.compile(("a",))


if __name__ == "__main__":
    unittest.main()
