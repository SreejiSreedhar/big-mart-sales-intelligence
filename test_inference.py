import unittest
import numpy as np
from inference import train_demo, predict_sales, OUTLETS

class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.metrics = train_demo()
    def test_finite_nonnegative(self):
        for o in OUTLETS:
            self.assertTrue(np.isfinite(predict_sales(self.model,100,.1,o)))
            self.assertGreaterEqual(predict_sales(self.model,100,.1,o),0)
    def test_boundaries(self):
        for p,v in [(20,0),(250,.2)]:
            self.assertGreaterEqual(predict_sales(self.model,p,v,OUTLETS[0]),0)
    def test_invalid_numeric(self):
        for p,v in [(19,.1),(251,.1),(100,-.1),(100,.21),(float('nan'),.1),(100,float('inf')),('bad',.1),(True,.1)]:
            with self.assertRaises(ValueError): predict_sales(self.model,p,v,OUTLETS[0])
    def test_invalid_outlet(self):
        with self.assertRaises(ValueError): predict_sales(self.model,100,.1,'Unknown')
    def test_reproducible(self):
        model,metrics=train_demo()
        self.assertEqual(metrics,self.metrics)
        self.assertEqual(predict_sales(model,100,.1,OUTLETS[0]),predict_sales(self.model,100,.1,OUTLETS[0]))
    def test_holdout(self):
        self.assertEqual(self.metrics['Holdout records'],400)
        self.assertEqual(self.metrics['Training records'],1600)
        self.assertLess(self.metrics['RMSE'],self.metrics['Baseline RMSE'])
    def test_scenario_response(self):
        self.assertNotEqual(predict_sales(self.model,40,.1,OUTLETS[0]),predict_sales(self.model,200,.1,OUTLETS[2]))

if __name__ == '__main__': unittest.main()
