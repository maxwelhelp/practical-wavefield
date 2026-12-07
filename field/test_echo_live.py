import unittest

import numpy as np

from .echo_live import OBSERVED, acceptance, mode_effects
from .wave_echo import TRIADS, batch, chain_rule, forward, operators
from .wave_echo_fast import FastField
from .wave_echo_growth import construction, eligible


class EchoLiveTest(unittest.TestCase):
    def test_compiled_echo_agrees_with_reference_on_four_outputs(self):
        rng=np.random.default_rng(221)
        x=batch(rng,12)
        g=np.array([.42,.51,.62,.57])
        tones=np.linspace(.4,.9,7)
        plan=operators(TRIADS)
        compiled=FastField(tones,plan)
        y=forward(x,g+.19,tones,plan,.20)
        np.testing.assert_allclose(compiled.emit(x,g,.2),forward(x,g,tones,plan,.2),atol=1e-12)
        np.testing.assert_allclose(compiled.gradient(x,y,g,.2,OBSERVED),
                                   chain_rule(x,y,g,tones,plan,.2,OBSERVED)[0],atol=1e-12)
        self.assertTrue(all(v['gain']>0 for v in mode_effects(compiled,g+.19,.2,(x,y))))

    def test_admission_requires_multiple_shifts_and_old_response(self):
        scores=dict.fromkeys(('familiar','phase','amplitude','combined'),.20)
        held={k:dict(skill=v) for k,v in scores.items()}
        self.assertTrue(acceptance(held,held))
        self.assertTrue(eligible(scores))
        self.assertFalse(eligible(dict(scores,familiar=-.025)))
        self.assertFalse(eligible(dict(scores,phase=.05)))
        self.assertFalse(acceptance(held,dict(held,combined=dict(skill=.01))))

    def test_added_mode_uses_generated_signed_frequency(self):
        tones=np.linspace(.51,.91,7)
        for sign in (-1,1):
            branch=construction(tones,(0,2,sign))
            self.assertAlmostEqual(branch.frequency[-1],tones[0]+sign*tones[2])
