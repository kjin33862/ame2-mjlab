"""One-environment backend API smoke: no robot, GPU allocation sweep or training."""
import argparse
import sys
import mujoco
import warp as wp
from mjlab.sim import SimulationCfg
from mjlab.sim.sim import Simulation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    wp.config.kernel_cache_dir = '/tmp/ame2-warp'
    xml = '<mujoco><worldbody><geom type="plane" size="1 1 .1"/><body pos="0 0 1"><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>'
    try:
        model = mujoco.MjModel.from_xml_string(xml)
        sim = Simulation(1, SimulationCfg(nconmax=32, njmax=64), model=model, device=args.device)
        sim.step()
    except Exception as error:
        print(f'BACKEND_SMOKE_FAILED: {type(error).__name__}: {error}', file=sys.stderr)
        return 1
    print('BACKEND_SMOKE_PASSED: 1 environment, 1 physics step; no training')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
