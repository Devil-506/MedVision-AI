import unittest
import numpy as np
from public_benchmark import tensors
class Fixture:
    imgs=np.zeros((4,28,28),dtype=np.uint8)
    labels=np.array([[0],[1],[0],[1]])
class TestBenchmark(unittest.TestCase):
    def test_shapes(self):
        x,y=tensors(Fixture());self.assertEqual(tuple(x.shape),(4,1,28,28));self.assertEqual(y.tolist(),[0,1,0,1])

    def test_spatial_model_and_augmentation(self):
        import torch
        from public_benchmark import SpatialNet, augment
        x=torch.rand(4,1,28,28); original=x.clone()
        a=augment(x)
        self.assertEqual(tuple(a.shape),tuple(x.shape))
        self.assertTrue(torch.equal(x,original))
        self.assertTrue(torch.isfinite(a).all())
        self.assertGreaterEqual(float(a.min()),0)
        self.assertLessEqual(float(a.max()),1)
        self.assertEqual(tuple(SpatialNet()(a).shape),(4,2))
