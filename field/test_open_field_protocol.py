import unittest

import numpy as np

from .wave_endogenous_growth import PUMP, dynamics, initialize, prepared
from .wave_operator_transfer import Port
from .wave_phase_scale import example, features
from .wave_vibration_transfer import PULSE, contrast
from .active_wave import SIGNS


class OpenFieldProtocolTests(unittest.TestCase):
    def test_compound_delay_and_phase_agrees_with_ordered_waves(self):
        rng=np.random.default_rng(33)
        wave=rng.normal(size=144)+1j*rng.normal(size=144)
        a,b=Port(5,2,.2),Port(7,-3,.4)
        combined=a.followed_by(b).emit(wave)
        np.testing.assert_allclose(combined,b.emit(a.emit(wave)),atol=1e-12)
        self.assertGreater(np.linalg.norm(combined-a.emit(b.emit(wave))),.1)

    def test_closed_reservoir_pays_for_each_step(self):
        rng=np.random.default_rng(44)
        f=initialize(rng)
        compiled=prepared(f)
        total=f.initial+f.remaining
        for _ in range(20):
            f.z=dynamics(f,compiled,rng)
        np.testing.assert_allclose(f.remaining+f.heat+np.sum(abs(f.z)**2),total,atol=1e-11,rtol=0)
        self.assertAlmostEqual(total-f.initial-f.remaining,20*PUMP,places=9)
        self.assertLess(f.numeric,1e-12)

    def test_equal_probe_work_counts_all_four_delay_banks(self):
        wave,_=example(55,24,True)
        a,_,a_cost=features(wave,32,'equal_probe_work')
        b,_,b_cost=features(wave,512,'equal_probe_work')
        self.assertEqual(a.shape,b.shape)
        self.assertEqual(a_cost,b_cost)

    def test_four_phase_contrast_removes_both_linear_responses(self):
        rng=np.random.default_rng(55)
        a,b,c=rng.normal(size=(3,144))
        signal=SIGNS[:,0,None]*a+SIGNS[:,1,None]*b
        signal+=SIGNS[:,0,None]*SIGNS[:,1,None]*PULSE**2*c
        np.testing.assert_allclose(contrast(signal[None])[0],c,atol=1e-12)


if __name__=='__main__':
    unittest.main()
