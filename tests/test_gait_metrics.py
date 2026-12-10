"""Gait metrics on a synthetic walker with known speed, step length, cadence, clearance and pitch."""
import unittest

import numpy as np

from ame2_mjlab import gait_metrics as gm


def walker(two_foot=False, T=200, dt=.02, S=4, v=.5, period=.4):
    """Walks along +x at v toward a goal 10 m away; each foot touches down every `period` s (feet
    alternate half a period apart, or together if two_foot); swing height 0.1 m over flat ground."""
    sub = dt/S
    t_sub = np.arange(T*S)*sub
    contact = np.zeros((T*S, 2), bool)
    feet = np.zeros((T, 2, 3))
    t = np.arange(T)*dt
    for f in range(2):
        phase = ((t_sub+(0 if two_foot or f == 0 else period/2)) % period)/period
        contact[:, f] = phase < .6                                   # 60 % stance, 40 % swing
        ph = ((t+(0 if two_foot or f == 0 else period/2)) % period)/period
        feet[:, f, 0] = v*t
        feet[:, f, 2] = .05+np.where(ph >= .6, .1*np.sin(np.pi*(ph-.6)/.4), 0.)   # ankle 0.05 m above ground
    root = np.stack((v*t, np.zeros(T), np.full(T, .8)), -1)
    vel = np.tile([v, 0.], (T, 1))
    pitch = np.full(T, np.radians(5.))
    return dict(alive=np.ones(T, bool), root=root, vel=vel, goal=np.array([100., 0, 0]), feet=feet, pitch=pitch,
                contact=contact, ground=np.zeros((T, 2)), dt=dt, sub_dt=sub)


class GaitMetricsTest(unittest.TestCase):
    def test_alternating_walker(self):
        m = gm.finish(gm.env_sums(**walker()))
        self.assertAlmostEqual(m['speed'], .5, places=6)
        self.assertAlmostEqual(m['step_length'], .5*.4, delta=.01)       # same foot: v x period
        self.assertAlmostEqual(m['cadence'], 2/.4, delta=.3)            # both feet: 5/s (the first landing has no air phase)
        self.assertAlmostEqual(m['clearance'], .1, delta=.01)
        self.assertAlmostEqual(m['torso_pitch'], 5., places=4)
        self.assertEqual(m['two_foot'], 0.)

    def test_two_foot_hops(self):
        m = gm.finish(gm.env_sums(**walker(two_foot=True)))
        self.assertEqual(m['two_foot'], 1.)

    def test_standing_is_not_moving(self):
        w = walker(); w['vel'][:] = 0.
        m = gm.finish(gm.env_sums(**w))
        self.assertTrue(np.isnan(m['speed']) and np.isnan(m['step_length']))

    def test_pooling_and_pitch(self):
        s = gm.pool([gm.env_sums(**walker()), gm.env_sums(**walker(v=.4))])
        self.assertAlmostEqual(gm.finish(s)['speed'], .45, places=6)
        q = np.array([np.cos(.1), 0, np.sin(.1), 0])                      # rotation of 0.2 rad about +y
        self.assertAlmostEqual(float(gm.torso_pitch(q)), .2, places=6)


if __name__ == '__main__':
    unittest.main()
