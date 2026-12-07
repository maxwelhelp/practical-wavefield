import unittest

import numpy as np
from copy import deepcopy

from . import wave_endogenous_growth as wave
from .live_causal import advance, effects, power_plan


class LiveCausalTest(unittest.TestCase):
    def test_compiled_field_matches_old_dynamics(self):
        old_rng = np.random.default_rng(81240)
        a = wave.initialize(old_rng)
        b = deepcopy(a)
        new_rng = deepcopy(old_rng)
        old_plan = wave.prepared(a)
        new_plan = power_plan(b)
        for tick in range(44):
            variation = np.roll(np.linspace(-.08,.07,len(a.z)),tick)
            a.z = wave.dynamics(a,old_plan,old_rng,scaled=True,variation=variation)
            b.z = advance(b,new_plan,new_rng,variation)
        np.testing.assert_allclose(b.z,a.z,atol=2e-12)
        self.assertAlmostEqual(a.external,b.external,places=10)
        self.assertAlmostEqual(a.heat,b.heat,places=10)

    def test_live_checks_are_the_same_counterfactual(self):
        rng = np.random.default_rng(81241)
        f = wave.initialize(rng)
        self.assertTrue(wave.add(f, (0,1,2,.04,.01,.03), 1, rng))
        p = len(f.z)-1
        np.testing.assert_allclose(effects(f,[p]),
                                   [min(wave.fork_error(f,p,.38),wave.fork_error(f,p,-.38))],
                                   atol=1e-12)
