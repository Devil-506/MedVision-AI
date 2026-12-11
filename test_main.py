import unittest,torch
from main import dataset,Net,gradcam,train,evaluate
class TestVision(unittest.TestCase):
    def test_data(self): self.assertEqual(dataset(8,1)[0].shape,(8,1,32,32))
    def test_cam(self):
        h=gradcam(Net(),dataset(4,2)[0][1:2]);self.assertEqual(h.shape,(32,32));self.assertTrue((h>=0).all() and (h<=1.001).all())
    def test_training(self): self.assertGreaterEqual(evaluate(train())['accuracy'],.8)
