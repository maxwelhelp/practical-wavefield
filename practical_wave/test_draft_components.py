import unittest

import numpy as np
import torch

from .components import physical
from .draft_loop import projected_draft
from .model import WaveField
from .sparse_polynomial import sparse_path,terms,stream
from .streaming import FieldRunner
from .benchmark import polynomial


class DraftAndCarrierTest(unittest.TestCase):
    def test_lattice_has_four_active_mechanisms(self):
        result=physical()
        self.assertLess(result['end_after_pulses']['0.2'],.01)
        self.assertGreater(result['end_after_pulses']['0.6'],.98)
        self.assertEqual(result['free_propagation_ticks'],[4])
        self.assertGreater(result['daughter_live'],.30)
        self.assertEqual(result['daughter_no_product'],0.)
        self.assertEqual(result['daughter_zero_conductance'],0.)
        self.assertGreater(result['gain_coactive'],0.)
        self.assertLess(result['gain_idle'],0.)

    def test_draft_keeps_old_response_while_writing_new_direction(self):
        rng=np.random.default_rng(11)
        old_x=np.column_stack((rng.normal(size=96),np.zeros(96)))
        old_y=old_x@np.ones(2)+.07*np.sin(np.arange(len(old_x)))
        def bank():
            x=rng.normal(size=(120,2))
            return x,x@np.array([1.,1.45])
        train=bank()
        part=list(zip(*[np.array_split(v,4) for v in train]))
        validation,confirm=bank(),bank()
        initial=np.ones(2)
        loop=projected_draft(initial,part,validation,confirm,[old_x],[(old_x,old_y)])
        once=projected_draft(initial,[train],validation,confirm,[old_x],[(old_x,old_y)])
        self.assertTrue(loop.accepted)
        self.assertAlmostEqual(loop.values[0],1.,delta=.002)
        self.assertGreater(loop.values[1],1.40)
        self.assertLessEqual(loop.old_shift,.02)
        np.testing.assert_allclose(loop.values,once.values,atol=1e-12)

    def test_sparse_polynomial_runs_only_selected_products(self):
        rng=np.random.default_rng(12)
        x=np.ascontiguousarray((rng.normal(size=250)+1j*rng.normal(size=250))*.2,
                               dtype=np.complex64)
        config=(5,2,1)
        design=polynomial(x,config)
        true=np.array([0,11])
        y=design[:,true]@np.array([.65,.21j])
        g=design.conj().T@design
        b=design.conj().T@y
        stat=(g,b,float(np.vdot(y,y).real))
        _,indices,weights=sparse_path(stat,stat,2)[-1]
        out=stream(x,terms(config)[indices],weights.astype(np.complex64))
        np.testing.assert_allclose(out,y,atol=3e-6)

    def test_wider_field_uses_actual_neighbor_count(self):
        torch.manual_seed(41)
        model=WaveField(9)
        x=torch.complex(torch.randn(1,63),torch.randn(1,63))
        y=model(x).detach().numpy()[0]
        np.testing.assert_allclose(FieldRunner(model).run(x.numpy()[0]),y,atol=2e-6)


if __name__=='__main__':
    unittest.main()
