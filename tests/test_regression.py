import unittest
import numpy as np
from demo import fit,design,vif


class Tests(unittest.TestCase):
    def test_reference(self):
        row = dict(role='operations',tenure=0,education_years=12)
        np.testing.assert_equal(design([row]),[[1,0,0,0,0]])

    def test_singular(self):
        with self.assertRaises(ValueError):
            fit(np.ones((5,2)),np.arange(5))

    def test_line(self):
        x = np.column_stack((np.ones(10),np.arange(10)))
        coef,se = fit(x,5+3*np.arange(10))
        np.testing.assert_allclose(coef,[5,3])
        self.assertTrue((se<1e-10).all())
        self.assertAlmostEqual(vif(x,1),1)

    def test_bad_role(self):
        with self.assertRaises(ValueError):
            design([{'role':'other'}])
