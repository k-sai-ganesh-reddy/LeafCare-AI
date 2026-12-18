import unittest
import numpy as np
from severity import estimate
class TestSeverity(unittest.TestCase):
    def test_blank(self):
        self.assertIsNone(estimate(np.zeros((100,100,3),np.uint8))[0])
    def test_synthetic(self):
        x=np.zeros((100,100,3),np.uint8)
        x[10:90,10:90]=[0,180,0]
        x[30:50,30:50]=[160,100,20]
        p,_=estimate(x)
        self.assertAlmostEqual(p,6.25,delta=1)
if __name__=='__main__': unittest.main()
