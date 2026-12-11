import unittest
import numpy as np
from public_benchmark import tensors
class Fixture:
    imgs=np.zeros((4,28,28),dtype=np.uint8)
    labels=np.array([[0],[1],[0],[1]])
class TestBenchmark(unittest.TestCase):
    def test_shapes(self):
        x,y=tensors(Fixture());self.assertEqual(tuple(x.shape),(4,1,28,28));self.assertEqual(y.tolist(),[0,1,0,1])
