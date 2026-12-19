"""Training supervisor: keeps one lab run going until its last iteration (PID-based control only).

- Starts the trainer with --resume <checkpoint> --continue-run in the run directory, from the newest
  valid checkpoint (all actor/critic tensors finite). With --fresh, a run directory without any checkpoint
  starts from scratch (no --resume); without --fresh it stops, as before.
- --extra-args (one string, shell-split) is appended to every trainer start, so options such as
  --max-init-terrain-level 3 survive restarts (:func:`trainer_command`).
- An emergency checkpoint is used only if it is
  newer than the newest regular one, was not written mid-update, and the last failure was not NaN/inf
  (after a NaN/inf stop: the last regular checkpoint).
- If the trainer exits before the last iteration (stop rule, OOM, crash), it waits 60 s and resumes.
  At most --max-restarts restarts in total. If the same failure happens twice from the same checkpoint,
  the next start uses the checkpoint before it. When the limit is reached it stops and says why.
- Keeps the CPU eval watcher running (CUDA_VISIBLE_DEVICES empty, OSMesa, nice 10); restarts it if it
  dies, with the same limit. After the trainer finishes, it waits for the eval of the final checkpoint
  and then stops the watcher by PID.
- Logs every start, exit code and restart to <run dir>/supervisor.log. Each trainer segment logs to
  <logs>/<run>_resume<it>.log and W&B run <run>_resume<it> in group <run>; <logs>/<run>_current.log
  points to the segment's log (the eval watcher's speed throttle reads it).

The supervisor itself runs at normal priority (the trainer inherits it); its only CPU work, checkpoint
validation, runs in a `nice -n 10` subprocess (`--validate <path>`).

  setsid -f python scripts/supervisor.py --run-dir <logs>/<run> --snapshot <frozen code copy> ...
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

CKPT_RE = re.compile(r'(model|emergency)_(\d+)\.pt')
NAN_RE = re.compile(r'FloatingPointError|Non-finite')


# ------------------------------------------------------------------ pure logic (unit-tested)
def failure_signature(log_tail, code):
    """The last exception line of a trainer log (digits masked), else the exit code."""
    lines = [l for l in log_tail.splitlines() if re.match(r'^[A-Za-z_.]*(Error|Exception|Interrupt)\b', l)]
    return re.sub(r'\d+(\.\d+)?', '#', lines[-1].strip())[:200] if lines else f'exit code {code}'


def is_nan_failure(signature):
    return bool(NAN_RE.search(signature))


def choose_checkpoint(infos, nan_failure=False, before=None):
    """``infos``: dicts (path, kind 'model'|'emergency', iteration, valid, phase). Returns the info to resume
    from, or None. ``before``: only checkpoints older than this iteration (same failure twice)."""
    ok = [i for i in infos if i['valid'] and (before is None or i['iteration'] < before)]
    regular = sorted((i for i in ok if i['kind'] == 'model'), key=lambda i: i['iteration'])
    emergency = sorted((i for i in ok if i['kind'] == 'emergency' and i.get('phase') != 'update'),
                       key=lambda i: i['iteration'])
    best = regular[-1] if regular else None
    if not nan_failure and emergency and (best is None or emergency[-1]['iteration'] > best['iteration']):
        best = emergency[-1]
    return best


def trainer_command(a, run_dir, name, ckpt):
    """The trainer argv for one segment: the fixed lab / exact / box / 1024-env setup, ``a.extra_args``
    (shell-split), then --resume <ckpt> --continue-run unless ``ckpt`` is None (fresh start)."""
    import shlex
    s = a.snapshot
    cmd = [a.python, f'{s}/scripts/train.py', '--profile', 'lab', '--device', 'cuda:0',
           '--micro-batches', str(a.micro_batches), '--terrain-profile', 'exact', '--stones', 'box',
           '--board-cols', '20', '--num-envs', '1024', '--max-iterations', str(a.max_iterations),
           '--save-interval', str(a.save_interval), '--diagnostics', '--stop-on-diagnostics']
    cmd += shlex.split(a.extra_args or '')
    cmd += ['--wandb-project', 'ame2-mjlab', '--wandb-group', Path(run_dir).name, '--wandb-name', name,
            '--log-dir', str(run_dir)]
    if ckpt is not None:
        cmd += ['--resume', ckpt['path'], '--continue-run']
    return cmd


# ------------------------------------------------------------------ checkpoint validation (subprocess)
def validate(path):
    import torch
    out = dict(path=str(path), valid=False)
    m = CKPT_RE.fullmatch(Path(path).name)
    out.update(kind=m.group(1), iteration=int(m.group(2)))
    try:
        state = torch.load(path, map_location='cpu', weights_only=False)
        alg = state['algorithm']
        finite = all(torch.isfinite(v).all().item() for part in ('actor', 'critic')
                     for v in alg[part].values() if torch.is_tensor(v) and v.is_floating_point())
        em = state.get('emergency') or {}
        out.update(valid=bool(finite), iteration=int(state['iteration']), phase=em.get('phase'),
                   reason=em.get('reason'), finite=bool(finite))
    except Exception as exc:
        out['error'] = f'{type(exc).__name__}: {exc}'[:300]
    return out


class Supervisor:
    def __init__(self, args):
        self.a = args
        self.run_dir = Path(args.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.run = self.run_dir.name
        self.logs = self.run_dir.parent
        self.log_path = self.run_dir/'supervisor.log'
        self.restarts = 0
        self.eval_restarts = 0
        self.eval_proc = None
        self.history = []            # (checkpoint path, failure signature) per failed attempt
        self.before = None           # resume only from checkpoints older than this (same failure twice)
        self.nan_failure = False

    def log(self, msg):
        line = f'{time.strftime("%Y-%m-%d %H:%M:%S %Z")} {msg}'
        with open(self.log_path, 'a') as f:
            f.write(line+'\n')

    def checkpoints(self):
        infos = []
        for f in sorted(self.run_dir.iterdir()):
            if CKPT_RE.fullmatch(f.name):
                r = subprocess.run(['nice', '-n', '10', sys.executable, __file__, '--validate', str(f)],
                                   capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
                try:
                    infos.append(json.loads(r.stdout.strip().splitlines()[-1]))
                except Exception:
                    infos.append(dict(path=str(f), kind='?', iteration=-1, valid=False, error=r.stderr[-300:]))
        return infos

    def finished(self):
        return (self.run_dir/f'model_{self.a.max_iterations}.pt').exists()

    # -- processes ---------------------------------------------------------------------
    def start_trainer(self, ckpt):
        it = 0 if ckpt is None else ckpt['iteration']
        name = f'{self.run}_fresh' if ckpt is None else f'{self.run}_resume{it}'
        log = self.logs/f'{name}.log'
        k = 1
        while log.exists():
            k += 1; name = f'{self.run}_resume{it}_{k}'; log = self.logs/f'{name}.log'
        current = self.logs/f'{self.run}_current.log'
        if current.is_symlink() or current.exists():
            current.unlink()
        current.symlink_to(log.name)
        s = self.a.snapshot
        cmd = trainer_command(self.a, self.run_dir, name, ckpt)
        env = {k: v for k, v in os.environ.items() if k != 'CUDA_VISIBLE_DEVICES'}
        env.update(PYTHONPATH=f'{s}/src', PYTHONUNBUFFERED='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
        f = open(log, 'a')
        p = subprocess.Popen(cmd, cwd=s, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
        f.close()
        src = 'scratch (fresh)' if ckpt is None else f'{ckpt["path"]} (iteration {it}, {ckpt["kind"]})'
        self.log(f'START trainer pid {p.pid} from {src} log {log} wandb name {name}')
        return p, log

    def eval_alive(self):
        return self.eval_proc is not None and self.eval_proc.poll() is None

    def ensure_eval(self):
        if self.eval_alive():
            return
        if self.eval_proc is not None:
            code = self.eval_proc.returncode
            if self.eval_restarts >= self.a.max_restarts:
                if not getattr(self, '_eval_given_up', False):
                    self.log(f'EVAL watcher exited (code {code}); restart limit {self.a.max_restarts} reached, '
                             'not restarting')
                    self._eval_given_up = True
                return
            self.eval_restarts += 1
            self.log(f'EVAL watcher exited (code {code}); restart {self.eval_restarts}/{self.a.max_restarts}')
        s = self.a.snapshot
        cmd = ['nice', '-n', '10', self.a.python, f'{s}/scripts/eval_watcher.py', '--run-dir', str(self.run_dir),
               '--train-log', str(self.logs/f'{self.run}_current.log'), '--terrain-profile', 'exact',
               '--stones', 'box', '--per-tile', '8', '--wandb-project', 'ame2-mjlab', '--wandb-group', self.run,
               '--wandb-name', f'{self.run}_eval']
        if self.a.eval_wandb_id:
            cmd += ['--wandb-id', self.a.eval_wandb_id]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', MUJOCO_GL='osmesa', PYTHONPATH=f'{s}/src',
                   PYTHONUNBUFFERED='1')
        f = open(self.logs/f'{self.run}_eval.log', 'a')
        self.eval_proc = subprocess.Popen(cmd, cwd=s, env=env, stdin=subprocess.DEVNULL, stdout=f,
                                          stderr=subprocess.STDOUT)
        f.close()
        self.log(f'START eval watcher pid {self.eval_proc.pid} (CPU only)')

    def stop_eval(self, why):
        if self.eval_alive():
            pid = self.eval_proc.pid
            os.kill(pid, signal.SIGTERM)
            try:
                self.eval_proc.wait(60)
            except subprocess.TimeoutExpired:
                os.kill(pid, signal.SIGKILL)
            self.log(f'STOP eval watcher pid {pid}: {why}')

    def evaluated(self, name):
        try:
            return name in json.loads((self.run_dir/'eval'/'evaluated.json').read_text())
        except Exception:
            return False

    # -- main loop ---------------------------------------------------------------------
    def run_loop(self):
        self.log(f'SUPERVISOR pid {os.getpid()} start: run {self.run}, snapshot {self.a.snapshot}, '
                 f'micro-batches {self.a.micro_batches}, max iterations {self.a.max_iterations}, '
                 f'max restarts {self.a.max_restarts}, '
                 f'extra args {self.a.extra_args!r}, fresh {self.a.fresh}')
        self.ensure_eval()
        while not self.finished():
            infos = self.checkpoints()
            ckpt = choose_checkpoint(infos, self.nan_failure, self.before)
            fresh = ckpt is None and not infos and self.a.fresh
            if ckpt is None and not fresh:
                self.log(f'STOP: no valid checkpoint to resume from (nan_failure {self.nan_failure}, '
                         f'before {self.before}); checkpoints: {json.dumps(infos)[:1500]}')
                break
            trainer, log = self.start_trainer(ckpt)
            while trainer.poll() is None:
                self.ensure_eval()
                time.sleep(30)
            code = trainer.returncode
            tail = log.read_text(errors='ignore')[-20000:]
            its = re.findall(r'^iteration (\d+) ', tail, re.M)
            sig = failure_signature(tail, code)
            self.log(f'EXIT trainer pid {trainer.pid} code {code} last iteration {its[-1] if its else "none"}'
                     + ('' if code == 0 else f' failure: {sig}'))
            if code == 0 and self.finished():
                break
            if self.restarts >= self.a.max_restarts:
                self.log(f'STOP: restart limit {self.a.max_restarts} reached; last failure: {sig} '
                         f'(from {"scratch" if ckpt is None else ckpt["path"]})')
                self.stop_eval('supervisor stopped (restart limit)')
                return
            self.nan_failure = is_nan_failure(sig)
            if ckpt is not None and self.history and self.history[-1] == (ckpt['path'], sig):
                self.before = ckpt['iteration']
                self.log(f'same failure twice from {ckpt["path"]}: next start from a checkpoint before '
                         f'iteration {self.before}')
            else:
                self.before = None
            self.history.append((None if ckpt is None else ckpt['path'], sig))
            self.restarts += 1
            self.log(f'RESTART {self.restarts}/{self.a.max_restarts} in 60 s'
                     + (' (NaN/inf: last regular checkpoint)' if self.nan_failure else ''))
            for _ in range(2):
                self.ensure_eval()
                time.sleep(30)
        if self.finished():
            final = f'model_{self.a.max_iterations}.pt'
            self.log(f'FINISHED: {final} saved; waiting for its eval')
            deadline = time.time()+6*3600
            while time.time() < deadline and not self.evaluated(final):
                self.ensure_eval()
                time.sleep(60)
            self.stop_eval(f'{final} evaluated' if self.evaluated(final) else 'final eval timed out (6 h)')
        self.log('SUPERVISOR exit')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--validate', default=None)
    ap.add_argument('--run-dir')
    ap.add_argument('--snapshot')
    ap.add_argument('--python', default=sys.executable)
    ap.add_argument('--micro-batches', type=int, default=4)
    ap.add_argument('--max-iterations', type=int, default=10000)
    ap.add_argument('--save-interval', type=int, default=250)
    ap.add_argument('--max-restarts', type=int, default=4)
    ap.add_argument('--eval-wandb-id', default=None)
    ap.add_argument('--extra-args', default='',
                    help='extra trainer options, one shell-quoted string, appended to every start')
    ap.add_argument('--fresh', action='store_true',
                    help='start from scratch when the run directory has no checkpoint yet')
    args = ap.parse_args()
    if args.validate:
        print(json.dumps(validate(args.validate)))
        return
    Supervisor(args).run_loop()


if __name__ == '__main__':
    main()
