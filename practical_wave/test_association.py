import unittest

import numpy as np

from .core.association import MemoryConfig, run_episode


class AssociationTests(unittest.TestCase):
    def test_delta_cancels_the_old_value_and_keeps_an_unrelated_key(self):
        keys = np.eye(2)[[0, 1, 0, 0, 1]]
        values = np.eye(3)[[0, 1, 2, 0, 0]]
        actions = np.array([1, 1, 1, 2, 2])
        output, _, _ = run_episode(keys, values, actions, config=MemoryConfig(retention=1., gain=1.))
        np.testing.assert_array_equal(output[-2:], np.eye(3)[[2, 1]])
        additive, _, _ = run_episode(keys, values, actions,
                                    config=MemoryConfig(rule='additive', retention=1., gain=1.))
        np.testing.assert_array_equal(additive[-2], [1.,0.,1.])

    def test_lazy_decay_accounts_for_idle_time_and_reading_does_not_write(self):
        keys = np.ones((4,1))
        values = np.ones((4,1))
        actions = np.array([1,2,0,2])
        output, _, _ = run_episode(keys, values, actions, ticks=[0,2,7,11],
                                   config=MemoryConfig(retention=.9,gain=1.))
        np.testing.assert_allclose(output[[1,3],0], [.9**2,.9**11])

    def test_hysteresis_keeps_route_under_weak_pilot_and_skips_bank_reads(self):
        keys = np.ones((6,1))
        values = np.array([[2.],[3.],[0.],[0.],[0.],[0.]])
        pilots = np.array([1.,-1.,-.2,1.,-.2,-1.])
        actions = np.array([1,1,2,0,2,2])
        results = {}
        for router in ('stateless','bistable','bistable_full'):
            results[router] = run_episode(keys,values,actions,branches=2,pilots=pilots,
                                          config=MemoryConfig(routing=router,retention=1.,gain=1.))
        bistable, _, cost = results['bistable']
        full, _, full_cost = results['bistable_full']
        np.testing.assert_array_equal(bistable[[2,4,5],0], [3.,2.,3.])
        np.testing.assert_array_equal(full,bistable)
        self.assertLess(cost[0],full_cost[0])
        self.assertEqual(results['stateless'][0][4,0],3.)

    def test_turning_off_pump_loses_route_after_a_gap(self):
        keys = np.ones((4,1))
        values = np.array([[2.],[3.],[0.],[0.]])
        pilots = np.array([1.,-1.,1.,-.25])
        actions = np.array([1,1,0,2])
        for routing, expected in [('bistable',2.), ('unpumped',3.)]:
            output, _, _ = run_episode(keys,values,actions,branches=2,pilots=pilots,ticks=[0,1,2,128],
                                       config=MemoryConfig(routing=routing,retention=1.,gain=1.))
            self.assertEqual(output[3,0],expected)

    def test_future_events_cannot_change_past_output(self):
        keys = np.ones((5,1))
        values = np.arange(5)[:,None]
        actions = np.array([1,2,1,2,1])
        base, _, _ = run_episode(keys,values,actions)
        altered = values.copy()
        altered[2:] += 5
        changed, _, _ = run_episode(keys,altered,actions)
        np.testing.assert_array_equal(base[:2],changed[:2])
