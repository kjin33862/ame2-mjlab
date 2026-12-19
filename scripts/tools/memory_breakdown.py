"""GPU memory breakdown of the lab task (measurement only; nothing is changed).

Reports the largest MuJoCo-Warp model / data arrays (per-world physics state), the
shared scan BVH, torch memory, and process VRAM (nvidia-smi) after each stage:
env build, env steps (graph capture), runner build (models + rollout storage), and
one full learning iteration (rollout + PPO update).

  .venv/bin/python scripts/tools/memory_breakdown.py --stones box --micro-batches 4 --out OUT.json
"""
import argparse
import json
import os
import subprocess
import threading
import time


def process_mib():
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        pid, mib = [x.strip() for x in line.split(',')]
        if int(pid) == os.getpid():
            return int(mib)
    return 0


class Peak:
    def __init__(self):
        self.peak = 0; self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, process_mib()); time.sleep(.2)


def arrays(obj, prefix):
    import warp as wp
    out = []
    for name in dir(obj):
        if name.startswith('__'):
            continue
        try:
            v = getattr(obj, name)
        except Exception:
            continue
        if isinstance(v, wp.array) and v.device.is_cuda:
            out.append((f'{prefix}.{name}', v.capacity if hasattr(v, 'capacity') else v.size*v.dtype._length_*4, tuple(v.shape)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stones', default='box', choices=('hfield', 'box', 'mesh'))
    ap.add_argument('--envs', type=int, default=1024)
    ap.add_argument('--micro-batches', type=int, default=4)
    ap.add_argument('--steps', type=int, default=10)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    import torch
    import warp as wp
    from ame2_mjlab.cli import configure_cache, set_stones
    configure_cache()
    from ame2_mjlab.tasks.g1.env_cfg import make_env_cfg
    from ame2_mjlab.tasks.g1.environment import Ame2Env
    from ame2_mjlab.tasks.g1.rl_cfg import run_config
    from ame2_mjlab.learning.runner import TeacherRunner
    from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
    peak = Peak()
    res = dict(stones=args.stones, envs=args.envs, micro_batches=args.micro_batches, stages={})

    def stage(name):
        torch.cuda.synchronize()
        res['stages'][name] = dict(process_mib=process_mib(), peak_process_mib=peak.peak,
                                   torch_allocated_mib=torch.cuda.memory_allocated()//2**20,
                                   torch_reserved_mib=torch.cuda.memory_reserved()//2**20,
                                   torch_max_reserved_mib=torch.cuda.max_memory_reserved()//2**20)
        print(name, json.dumps(res['stages'][name]), flush=True)

    torch.zeros(1, device='cuda'); wp.init()
    stage('cuda_init')
    cfg = make_env_cfg('lab'); cfg.scene.num_envs = args.envs
    set_stones(cfg, args.stones)
    raw = Ame2Env(cfg, device='cuda:0')
    stage('env_built')
    sim = raw.sim
    big = arrays(sim.wp_model, 'model')+arrays(sim.data.struct if hasattr(sim.data, 'struct') else sim.data, 'data')
    if getattr(raw, '_ame2_rays', None) is not None:
        big += arrays(raw._ame2_rays.rc, 'scan_rc')+arrays(raw._ame2_rays.data, 'scan_data')
    big.sort(key=lambda x: -x[1])
    groups = {}
    for name, nbytes, shape in big:
        groups[name.split('.')[0]] = groups.get(name.split('.')[0], 0)+nbytes
    res['ngeom'] = int(sim.mj_model.ngeom)
    res['array_totals_mib'] = {k: round(v/2**20, 1) for k, v in groups.items()}
    res['largest_arrays'] = [(n, round(b/2**20, 1), s) for n, b, s in big[:25]]
    for n, b, s in big[:25]:
        print(f'{b/2**20:9.1f} MiB  {n} {s}')
    env = RslRlVecEnvWrapper(raw, clip_actions=100.)
    env.reset()
    with torch.inference_mode():
        for _ in range(args.steps):
            env.step(torch.zeros(args.envs, env.num_actions, device='cuda:0'))
    stage('env_stepped')
    run = run_config('lab')
    runner = TeacherRunner(env, run.to_dict(), 'logs/diag/memory_breakdown_run', 'cuda:0',
                           micro_batches=args.micro_batches, stop_after=2)
    stage('runner_built')
    t0 = time.time()
    runner.learn(run.max_iterations, init_at_random_ep_len=True)
    res['two_iterations_s'] = time.time()-t0
    stage('after_2_iterations')
    res['peak_process_mib'] = peak.peak
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=1)
    print('RESULT', json.dumps({k: v for k, v in res.items() if k != 'largest_arrays'}), flush=True)


if __name__ == '__main__':
    main()
