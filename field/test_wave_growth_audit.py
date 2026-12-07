import unittest

import numpy as np

from .echo_live import OBSERVED
from .wave_echo_cascade import build, child_addresses
from .wave_echo_fast import backprop_gradient
from .wave_growth_audit import interval


class GrowthAuditTests(unittest.TestCase):
    def test_backprop_matches_echo_on_signed_new_topology(self):
        rng=np.random.default_rng(14943)
        f=rng.uniform(.41,.82,7)
        model,_=build(f,[(1,0,-1),(7,0,1)])
        x=rng.normal(0.,.24,(18,2,9))
        w=rng.uniform(.45,.75,6)
        target=model.emit(x,w+.21,.20)
        reference=backprop_gradient(model,x,target,w,.20,OBSERVED)
        np.testing.assert_allclose(model.gradient(x,target,w,.20,OBSERVED),
                                   reference,atol=1e-12,rtol=1e-10)

    def test_next_addresses_only_use_available_parent(self):
        candidate=child_addresses([(0,1,1)])
        self.assertEqual(len(candidate),6)
        self.assertTrue(all(parent==7 and root in (0,1,2) for parent,root,_ in candidate))

    def test_zero_observed_is_not_zero_upper_bound(self):
        low,high=interval(0,60)
        self.assertEqual(low,0)
        self.assertAlmostEqual(high,.0596294923,places=9)
