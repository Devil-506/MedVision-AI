import unittest
from validation import evaluate
class TestValidation(unittest.TestCase):
    def test_calibration_report(self):
        r=evaluate();self.assertEqual(r['gradcam']['shape'],[32,32])
        for sample in r['held_out']:
            self.assertEqual(sum(map(sum,sample['confusion_matrix'])),120)
            self.assertTrue(0<=sample['brier_score']<=1)
            self.assertTrue(0<=sample['ece_10_bins']<=1)
