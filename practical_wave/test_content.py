import unittest

import numpy as np

from .core.content import COSTS, ContentConfig, run_content
from .experiments.content_routing import PROFILES


class ContentRoutingTests(unittest.TestCase):
    def test_same_key_has_distinct_answers_from_temporal_profile(self):
        levels = np.array([1.,1.,1.,1.,1.])[:,None]
        targets = np.array([[1.],[2.],[90.],[90.],[90.]])
        signals = PROFILES[[0,1,0,1,0]] * np.exp(1j*.7)
        actions = [1,1,2,2,2]
        config = ContentConfig(retention=1.,gain=1.)
        output,_,chosen,_,_,_ = run_content(signals,PROFILES,levels,targets,actions,config=config)
        np.testing.assert_array_equal(chosen[:,0],[0,1,0,1,0])
        np.testing.assert_array_equal(output[:,0],[0.,0.,1.,2.,1.])
        targets[2:] = 0.
        repeat,*_ = run_content(signals,PROFILES,levels,targets,actions,config=config)
        np.testing.assert_array_equal(repeat,output)

    def test_early_probe_cannot_see_later_wave_samples(self):
        waves = PROFILES[[0,0]].copy()
        keys = np.ones((2,1))
        values = np.ones((2,1))
        cfg = ContentConfig(probe='progressive')
        output,writes,routes,used,*_ = run_content(waves,PROFILES,keys,values,[1,2],config=cfg)
        self.assertEqual(used[1],6)
        changed = waves.copy()
        changed[1,6:] *= -17
        af,wr,ro,after,*_ = run_content(changed,PROFILES,keys,values,[1,2],config=cfg)
        np.testing.assert_array_equal(output,af)
        np.testing.assert_array_equal(used,after)
        np.testing.assert_array_equal(routes,ro)
        np.testing.assert_array_equal(writes,wr)

    def test_ambiguous_write_is_repeated_before_it_commits(self):
        waves = PROFILES[[0,1,1,0,0,1,0,0]].astype(complex)
        waves[2] = (PROFILES[0]+1j*PROFILES[1])/np.sqrt(2.)
        keys = np.ones((8,1))
        targets = np.array([[1.],[2.],[3.],[0.],[3.],[0.],[0.],[0.]])
        actions = [1,1,1,2,1,2,2,2]
        config = ContentConfig(protect=True, retention=1.,gain=1.)
        response,writes,_,_,_,stats = run_content(waves,PROFILES,keys,targets,actions,config=config)
        self.assertEqual(writes[2],-1)
        self.assertEqual(response[3,0],1.)
        self.assertEqual(response[5,0],2.)
        self.assertEqual(response[6,0],3.)
        counts = dict(zip(COSTS,stats))
        self.assertEqual(counts['deferred'],1)
        self.assertEqual(counts['confirmed'],1)
        self.assertEqual(counts['confirmation_sample_wait'],16)
        self.assertEqual(counts['dropped'],0)

    def test_full_and_sparse_read_agree_and_diffusion_is_counted(self):
        waves = PROFILES[[0,1,0,1]].astype(complex)
        waves[3] = (PROFILES[0]+1j*PROFILES[1])/np.sqrt(2.)
        args = waves,PROFILES,np.ones((4,1)),np.ones((4,1)),[1,1,2,2]
        sparse = run_content(*args)
        full = run_content(*args,config=ContentConfig(reader='matched_full'))
        np.testing.assert_array_equal(sparse[0],full[0])
        self.assertLess(sparse[-1][0],full[-1][0])
        diffused = run_content(*args,config=ContentConfig(competition='diffusion'))
        local = run_content(*args,config=ContentConfig(competition='local'))
        self.assertEqual(diffused[-1][6],3*local[-1][6])

    def test_ambiguous_read_can_retain_two_paths_and_hold_can_switch(self):
        waves = PROFILES[[0,1,0,1,1,0]].astype(complex)
        waves[2] = 0.
        waves[3] = (PROFILES[0]+1j*PROFILES[1])/np.sqrt(2.)
        waves[5] = 0.
        keys = np.ones((6,1))
        values = np.ones((6,1))
        out,_,routes,_,confidence,_ = run_content(waves,PROFILES,keys,values,[1,1,2,2,2,2])
        self.assertEqual(routes[2,0],1)
        self.assertEqual(set(routes[3]),{0,1})
        self.assertFalse(confidence[3])
        self.assertTrue(confidence[4])
        self.assertEqual(routes[5,0],1)
        self.assertGreater(out[3,0].real,0.)

    def test_expired_candidate_is_counted_even_if_target_reappears(self):
        waves = PROFILES[[0,0,0]].astype(complex)
        waves[0] = (PROFILES[0]+1j*PROFILES[1])/np.sqrt(2.)
        config = ContentConfig(protect=True,defer_samples=16)
        _,written,_,_,_,stats = run_content(waves,PROFILES,np.ones((3,1)),np.ones((3,1)),
                                           [1,1,2],starts=[0,24,32],config=config)
        counts = dict(zip(COSTS,stats))
        self.assertEqual(written[0],-1)
        self.assertEqual(written[1],0)
        self.assertEqual(counts['dropped'],1)
        self.assertEqual(counts['confirmed'],0)
