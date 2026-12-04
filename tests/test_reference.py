import math
import unittest
from tropicaldl import NEG_INF, TropicalLinear, logsumexp, max_plus_matvec
from tropicaldl.algebra import logsumexp_weights
from tropicaldl.ir import Graph, Node, Op
from tropicaldl.runtime import execute

class AlgebraTests(unittest.TestCase):
    def test_max_plus_matvec_and_first_tie(self):
        y, arg = max_plus_matvec([[1, 1], [-2, 4]], [3, 3])
        self.assertEqual(y, [4, 7]); self.assertEqual(arg, [0, 1])
    def test_empty_and_negative_infinity(self):
        self.assertEqual(logsumexp([], 0.5), NEG_INF)
        self.assertEqual(logsumexp([NEG_INF, NEG_INF], 1.0), NEG_INF)
    def test_softmax_weights_sum_to_one(self):
        p = logsumexp_weights([1000.0, 999.0, NEG_INF], 0.7)
        self.assertAlmostEqual(sum(p), 1.0); self.assertEqual(p[2], 0.0)
    def test_temperature_validation(self):
        with self.assertRaises(ValueError): logsumexp([1.0], 0.0)

class LayerTests(unittest.TestCase):
    def test_hard_forward_backward(self):
        layer = TropicalLinear([[1, 1], [0, 2]])
        y, cache = layer.forward([2, 2]); self.assertEqual(y, [3, 4])
        gx, gw = layer.backward([1, 2], cache)
        self.assertEqual(gx, [1, 2]); self.assertEqual(gw, [[1, 0], [0, 2]])
    def test_soft_forward_backward(self):
        layer = TropicalLinear([[0, 0]])
        y, cache = layer.forward([0, 0], tau=1.0)
        self.assertAlmostEqual(y[0], math.log(2.0))
        gx, gw = layer.backward([2.0], cache)
        self.assertAlmostEqual(gx[0], 1.0); self.assertAlmostEqual(gx[1], 1.0)
    def test_soft_gradient_matches_central_difference(self):
        layer = TropicalLinear([[0.2, -0.4]])
        x, tau, upstream, eps = [0.1, 0.3], 0.8, 1.7, 1e-6
        _, cache = layer.forward(x, tau=tau)
        grad_x, _ = layer.backward([upstream], cache)
        plus, minus = x.copy(), x.copy()
        plus[0] += eps; minus[0] -= eps
        y_plus, _ = layer.forward(plus, tau=tau)
        y_minus, _ = layer.forward(minus, tau=tau)
        numeric = upstream * (y_plus[0] - y_minus[0]) / (2 * eps)
        self.assertAlmostEqual(grad_x[0], numeric, places=7)

class IRTests(unittest.TestCase):
    def test_topological_order(self):
        g=Graph(); g.add(Node("w",Op.INPUT,shape=(2,2))); g.add(Node("x",Op.INPUT,shape=(2,)))
        g.add(Node("y",Op.MAX_PLUS,("w","x"),shape=(2,)))
        self.assertEqual([n.name for n in g.compile(("y",)).nodes],["w","x","y"])
    def test_cycle_rejected(self):
        g=Graph(); g.add(Node("x",Op.INPUT)); g.add(Node("a",Op.MAX_PLUS,("b","x"))); g.add(Node("b",Op.MAX_PLUS,("a","x")))
        with self.assertRaises(ValueError): g.compile(("a",))
    def test_reference_execution(self):
        g=Graph(); g.add(Node("w",Op.INPUT,shape=(2,2))); g.add(Node("x",Op.INPUT,shape=(2,)))
        g.add(Node("y",Op.MAX_PLUS,("w","x"),shape=(2,)))
        self.assertEqual(execute(g.compile(("y",)),{"w":[[1,0],[0,2]],"x":[2,3]})["y"],[3,5])
    def test_logsumexp_execution(self):
        g=Graph(); g.add(Node("x",Op.INPUT,shape=(2,))); g.add(Node("s",Op.LOGSUMEXP,("x",),tau=1.0))
        self.assertAlmostEqual(execute(g.compile(("s",)),{"x":[0.0,0.0]})["s"],math.log(2))
    def test_feed_and_shape_errors(self):
        g=Graph(); g.add(Node("x",Op.INPUT,shape=(2,))); p=g.compile(("x",))
        with self.assertRaises(ValueError): execute(p,{})
        with self.assertRaises(ValueError): execute(p,{"x":[1.0]})
    def test_backend_not_yet_executable(self):
        g=Graph(); g.add(Node("x",Op.INPUT)); p=g.compile(("x",),backend="cuda")
        with self.assertRaises(NotImplementedError): execute(p,{"x":1})
if __name__ == "__main__": unittest.main()
