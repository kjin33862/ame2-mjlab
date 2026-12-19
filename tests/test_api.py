"""Stage 1: the frozen runtime and actual nominal model, CPU only."""
import importlib.util
import json
from pathlib import Path
import tomllib
import unittest


class FrozenApiTest(unittest.TestCase):
    def test_pins(self):
        import importlib.metadata as md
        import mujoco
        self.assertEqual(mujoco.mj_versionString(), "3.11.0")
        with self.assertRaises(md.PackageNotFoundError):
            md.version("mujoco-core")
        self.assertEqual(md.version("mjviser"), "0.0.14")
        lock = tomllib.loads(Path('uv.lock').read_text())
        for name, version in [('mjlab', '1.4.0'), ('mujoco', '3.11.0'), ('mujoco-warp', '3.8.0.2'), ('rsl-rl-lib', '5.4.0')]:
            self.assertEqual(md.version(name), version)
            self.assertTrue(any(p['name'] == name and p['version'] == version for p in lock['package']))

    def test_manifest(self):
        spec = importlib.util.spec_from_file_location('manifest', 'scripts/tools/robot_manifest.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        actual = module.build_manifest()
        self.assertEqual(actual, json.loads(Path('docs/robot_manifest.json').read_text()))
        self.assertEqual(len(actual['joints']), 29)
        self.assertTrue(all(j['stiffness'] > 0 and j['effort_limit'] > 0 for j in actual['joints']))
        for j in actual['joints']:
            self.assertAlmostEqual(j['action_scale'], .25*j['effort_limit']/j['stiffness'])
