import unittest
from itertools import combinations

import numpy as np

from .wave_compositional import CERTIFY, FIT, SELECT, Medium, create, grow, unrank_combination
from .wave_phase_power import subgraph
from .wave_resonant_expansion import PERIOD, Site, propagate


class ResonantDevelopmentTests(unittest.TestCase):
    def test_reserve_is_bounded_and_a_future_port_cannot_be_a_parent(self):
        m=Medium(4,reserve=2)
        self.assertFalse(m.register((0,4),0,(0,1)))
        self.assertTrue(m.register((0,1),0,(0,1)))
        self.assertTrue(m.register((4,2),1,(0,1,2)))
        self.assertFalse(m.register((5,3),2,(0,1,2,3)))
        self.assertEqual(len(m.ports),2)

    def test_live_new_port_locally_spends_a_finite_pump_and_obeys_its_parent(self):
        m=Medium(4,pump=.25)
        m.register((0,1),0,(0,1))
        m.register((4,2),1,(0,1,2))
        wave=np.random.default_rng(4).uniform(.65,.92,size=(200,4))
        intact,meter=m.forward(wave)
        disconnected,_=m.forward(wave,muted=0)
        self.assertGreater(np.linalg.norm(intact[:,5]),0)
        np.testing.assert_equal(disconnected[:,5],0)
        self.assertLess(meter['residual'],1e-12)
        self.assertLessEqual(meter['pump_sum'],len(wave)*m.pump+1e-10)

    def test_degree_sampling_reproduces_lexicographic_combinations(self):
        expected=list(combinations(range(8),4))
        self.assertEqual([unrank_combination(8,4,i) for i in range(len(expected))],expected)

    def test_held_out_sensor_values_cannot_decide_admission(self):
        raw,y,_ = create(44984,10,'tree','intermediates')
        altered=y.copy()
        altered[FIT+SELECT+CERTIFY:]*=80
        first=grow(raw,y,True)
        second=grow(raw,altered,True)
        for left,right in zip(first['logs'],second['logs'],strict=True):
            self.assertEqual({k:v for k,v in left.items() if k!='score'},
                             {k:v for k,v in right.items() if k!='score'})
            self.assertAlmostEqual(left['score'],right['score'],places=12)
        np.testing.assert_allclose(first['est'],second['est'],atol=1e-12,rtol=0)

    def test_equal_amplitude_detuned_carrier_does_not_release_a_site(self):
        t=np.arange(PERIOD)
        matched=.7*np.exp(2j*np.pi*53*t/PERIOD)
        unmatched=.7*np.exp(2j*np.pi*72*t/PERIOD)
        one=Site(0,23,(0,1,2),(53,))
        two=Site(0,23,(0,1,2),(53,))
        self.assertTrue(propagate([(53,matched)],one,1))
        self.assertFalse(propagate([(72,unmatched)],two,1))
        self.assertIsNone(two.opened_at)

    def test_address_control_retains_ancestors_and_saves_pump(self):
        cells=[dict(parents=(0,1),leaves=(0,1),sensor=0),
               dict(parents=(4,2),leaves=(0,1,2),sensor=1),
               dict(parents=(4,3),leaves=(0,1,3),sensor=1)]
        model,mapping=subgraph(cells,[5],4,2.6)
        both,_=subgraph(cells,[5,6],4,2.6)
        self.assertEqual(set(mapping),{0,1,2,3,4,5})
        feature=np.full((100,4),.9)
        _,local=model.forward(feature)
        _,complete=both.forward(feature)
        self.assertLess(local['pump_sum'],complete['pump_sum'])


if __name__=='__main__':
    unittest.main()
