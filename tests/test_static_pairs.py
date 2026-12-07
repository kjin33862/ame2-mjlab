"""ame2_mjlab.static_pairs: same NXN pair table as the default put_model (CPU)."""
import unittest

import numpy as np


XML = """
<mujoco>
  <worldbody>
    <geom type="box" size="1 1 .1" pos="0 0 -.1"/>
    <geom type="box" size=".2 .2 .2" pos="1 0 .2"/>
    <geom type="sphere" size=".1" pos="-1 0 .1" contype="0" conaffinity="0"/>
    <body name="a" pos="0 0 1"><freejoint/>
      <geom type="capsule" size=".05 .2"/>
      <geom type="sphere" size=".05" pos=".1 0 0"/>
      <body name="b" pos="0 0 .3"><joint type="hinge"/>
        <geom type="box" size=".05 .05 .1"/>
      </body>
    </body>
    <geom type="box" size=".3 .3 .3" pos="2 2 .3"/>
    <body name="c" pos="1 1 1"><freejoint/><geom type="sphere" size=".1"/></body>
  </worldbody>
</mujoco>
"""


class StaticPairsTest(unittest.TestCase):
    def test_candidates_are_triu_minus_same_weld(self):
        import mujoco
        from ame2_mjlab.static_pairs import candidate_pairs
        m = mujoco.MjModel.from_xml_string(XML)
        g1, g2 = np.triu_indices(m.ngeom, k=1)
        weld = m.body_weldid[m.geom_bodyid]
        keep = weld[g1] != weld[g2]
        c1, c2 = candidate_pairs(m)
        np.testing.assert_array_equal(c1, g1[keep])
        np.testing.assert_array_equal(c2, g2[keep])

    def test_filtered_tables_match_default(self):
        import mujoco
        import warp as wp
        import mujoco_warp as mjwarp
        from mujoco_warp._src.types import BroadphaseType
        from ame2_mjlab import static_pairs
        m = mujoco.MjModel.from_xml_string(XML)
        with wp.ScopedDevice('cpu'):
            full = mjwarp.put_model(m)
            static_pairs.install()
            try:
                red = mjwarp.put_model(m)
            finally:
                static_pairs.uninstall()
        for k in ('nxn_geom_pair_filtered', 'nxn_pairid_filtered'):
            np.testing.assert_array_equal(getattr(full, k).numpy(), getattr(red, k).numpy())
        self.assertEqual(full.geom_pair_type_count, red.geom_pair_type_count)
        self.assertEqual(red.opt.broadphase, BroadphaseType.NXN)
        self.assertIs(mjwarp.put_model, mjwarp._src.io.put_model)

    def test_refuses_explicit_pairs(self):
        import mujoco
        from ame2_mjlab.static_pairs import check_supported
        xml = XML.replace('</worldbody>', '</worldbody><contact><pair geom1="g1" geom2="g2"/></contact>')
        xml = xml.replace('<geom type="box" size="1 1 .1"', '<geom name="g1" type="box" size="1 1 .1"')
        xml = xml.replace('<geom type="sphere" size=".1"/></body>', '<geom name="g2" type="sphere" size=".1"/></body>')
        with self.assertRaises(ValueError):
            check_supported(mujoco.MjModel.from_xml_string(xml))


if __name__ == '__main__':
    unittest.main()
