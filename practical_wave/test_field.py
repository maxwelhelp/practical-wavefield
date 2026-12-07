import unittest

import numpy as np
import torch

from .benchmark import polynomial
from .delta import guarded_delta
from .model import WaveField
from .streaming import FieldRunner, polynomial_fast


class PracticalFieldTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(43)
        self.model=WaveField()
        self.x=torch.complex(torch.randn(1,96),torch.randn(1,96))

    def test_synapses_have_a_derivative_and_change_propagating_state(self):
        original=self.model(self.x,field_only=True)[1]
        muted=self.model(self.x,mute=True,field_only=True)[1]
        self.assertGreater((original-muted).abs().mean().item(),.01)
        original.abs().square().mean().backward()
        self.assertGreater(self.model.coupling.grad.abs().max().item(),1e-4)

    def test_causal_and_phase_equivariant(self):
        a=self.model(self.x)
        edited=self.x.clone();edited[:,40:]*=1.91
        torch.testing.assert_close(self.model(edited)[:,:40],a[:,:40])
        rotation=torch.exp(torch.tensor(.71j))
        torch.testing.assert_close(self.model(self.x*rotation),a*rotation)

    def test_port_calibration_is_the_existing_field(self):
        w=torch.cat((torch.view_as_complex(self.model.direct),
                     torch.view_as_complex(self.model.coupling).reshape(-1)))
        torch.testing.assert_close(self.model.port_design(self.x)@w,self.model(self.x))

    def test_recurrence_matches_backprop_model_across_chunk_boundaries(self):
        wave=self.x.numpy()[0]
        expected=self.model(self.x).detach().numpy()[0]
        run=FieldRunner(self.model)
        for stops in ((27,69),(0,96),(4,6)):
            y=np.concatenate([run.run(chunk) for chunk in np.split(wave,stops)])
            np.testing.assert_allclose(y,expected,atol=1e-6,rtol=1e-5)
            run=FieldRunner(self.model)

    def test_sparse_runner_skips_disconnected_modes_exactly(self):
        with torch.no_grad():
            self.model.coupling[2:]=0
        expected=self.model(self.x).detach().numpy()[0]
        run=FieldRunner(self.model)
        self.assertEqual(len(run.active),2)
        self.assertEqual(len(run.sources),4)
        np.testing.assert_allclose(run.run(self.x.numpy()[0]),expected,atol=1e-6,rtol=1e-5)

    def test_optimized_polynomial_matches_matrix_baseline(self):
        x=self.x.numpy()[0]*.3
        cfg=(6,3,2)
        design=polynomial(x,cfg)
        w=np.random.default_rng(4).normal(size=design.shape[-1])*.05
        np.testing.assert_allclose(polynomial_fast(x,w,cfg),design@w,atol=1e-6)

    def test_delta_rejects_forgetting_and_accepts_residual(self):
        a=np.array([[1.,0.],[2.,0.],[3.,0.]])
        b=np.roll(a,1,axis=1)
        initial=np.ones(2)
        harmful=guarded_delta(initial,(a,2*a[:,0]),(a,2*a[:,0]),(a,2*a[:,0]),[(a,a[:,0])])
        useful=guarded_delta(initial,(b,1.25*b[:,1]),(b,1.25*b[:,1]),(b,1.25*b[:,1]),[(a,a[:,0])])
        self.assertFalse(harmful.accepted)
        self.assertTrue(useful.accepted)
        self.assertEqual(useful.delta[0],0.)

if __name__=='__main__':
    unittest.main()
