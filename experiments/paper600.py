"""The equal-budget comparison: bmf, the compact integer program (CIP, written
by `bmf --mip`, solved by Gurobi), CP-SAT and RC2, each with the same time
limit per case (600 s by default), from the stored factorization when the
method accepts one (RC2 does not).

Five suites:
  bench  the 32 cases of the benchmark; bmf, CIP and CP-SAT one run at a time
         on 16 threads, then RC2, which is single threaded, four runs at a time
  synth  the synthetic family (run experiments/generate_synth.py first); four
         runs at a time on four threads each, twelve at a time for RC2
  long   bmf alone on the cases the bench suite leaves open, with a longer
         limit given on the command line, in seconds, and optionally only
         up to a given rank
  ablation  bmf with one component switched off at a time, on ranks 2, 5 and
         10 of the eight instances; the method column holds the component,
         and the complete solver is the bmf row of the bench suite
  scaling  bmf on the planted matrices of experiments/generate_scaling.py
         (run it first), from the planted factorization. Along the columns
         and noise axes a point is skipped when no instance of the previous
         point of the same rank was proven

Every line a solver prints is stamped with the time it arrived and kept in
<results>/logs/, so that the bounds over time can be read back afterwards.
The machine speed is probed before each suite (experiments/probe.sh); a
throttled machine delays the suite.

Stopping and resuming. A row is written to the CSV only when its run ended by
itself, and a row already in the CSV is never replayed, so the same command
resumes where the previous one stopped. Two ways to stop:
  now    Ctrl+C, or `kill $(cat <results>/paper600.pid)`: the solvers running
         are killed and their cases are replayed at the next launch
  after  `touch <results>/STOP`: the runs in progress end and are recorded,
         no new one starts (at most LIMIT seconds); the file is removed at the
         next launch
Never `kill -9` the harness: it could not stop its solvers. A run that failed
is listed in <results>/errors.log, has no row, and is replayed too.

Needs: target/release/bmf, gurobi_cl on PATH (or in GUROBI_CL), Python 3 with
OR-tools and PySAT (pip install ortools python-sat).
usage, from the repository root:
    python experiments/paper600.py bench [methods]
    python experiments/paper600.py synth [methods]
    python experiments/paper600.py long <seconds> [max rank]
    python experiments/paper600.py ablation
    python experiments/paper600.py scaling
methods is a comma separated subset of bmf,cip,cpsat,rc2 (default: all).
Environment: LIMIT (seconds, default 600), RESULTS (default
experiments/results/paper600), NOPROBE=1 to skip the probe, PROBE (seconds, default 13) the slowest probe
accepted.
Writes <results>/<suite>.csv (instance,r,method,lb,ub,proven,time).
"""
import csv
import glob
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

EXE = os.environ.get('EXE', 'target/release/bmf')
GUROBI = os.environ.get('GUROBI_CL', 'gurobi_cl')
LIMIT = int(os.environ.get('LIMIT', '600'))
D = os.environ.get('RESULTS', 'experiments/results/paper600')
PROBE = float(os.environ.get('PROBE', '13'))
LOGS = os.path.join(D, 'logs')
TMP = os.path.join(D, 'tmp')
METHODS = ['bmf', 'cip', 'cpsat', 'rc2']
BENCH = [('zoo', (1, 2, 3, 4, 5, 10)), ('heart', (1, 2, 5, 10)), ('lymp', (1, 2, 5, 10)),
         ('apb', (1, 2, 5, 10)), ('tumor_w_missing', (2, 3, 5, 10)),
         ('hepatitis_w_missing', (2, 5, 10)), ('audio_w_missing', (2, 5, 10)),
         ('votes_w_missing', (2, 3, 5, 10))]
lock = threading.Lock()
stopping = threading.Event()
children = set()


def kill(proc):
    """Kills a solver with everything it started."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def spawn(args, env=None):
    """Starts a solver in its own session, so that a Ctrl+C in the terminal
    reaches the harness alone, and registers it to be killed on a stop."""
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            bufsize=1, env=env, start_new_session=True)
    children.add(proc)
    if stopping.is_set():
        kill(proc)
    return proc


def halt(signum, frame):
    stopping.set()
    for proc in list(children):
        kill(proc)


def halted():
    return stopping.is_set() or os.path.exists(os.path.join(D, 'STOP'))


def stamped(args, log, limit=None, env=None):
    """Runs a command, writes its output to `log` with arrival times, and
    returns (lines, seconds). Past `limit` seconds the process is killed."""
    start = time.perf_counter()
    proc = spawn(args, env)
    timer = None
    if limit is not None:
        timer = threading.Timer(limit, kill, [proc])
        timer.start()
    lines = []
    with open(log, 'w') as f:
        for line in proc.stdout:
            line = line.rstrip()
            lines.append(line)
            f.write(f'{time.perf_counter() - start:9.2f} {line}\n')
    proc.wait()
    children.discard(proc)
    if timer:
        timer.cancel()
    return lines, time.perf_counter() - start


def quiet(args):
    """A short helper command (model export), outside the terminal's Ctrl+C."""
    subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
                   start_new_session=True)


def run_bmf(data, sol, r, tag, threads, limit, extra=()):
    args = [EXE, '-i', data, '-r', str(r), '-t', str(limit), '--bb-time', '0',
            '--threads', str(threads), '--init', sol, '-v', *extra]
    # No --json: it silences the progress lines, which the log must keep.
    lines, _ = stamped(args, os.path.join(LOGS, tag + '.log'))
    text = '\n'.join(lines)
    last = lambda key: re.findall(r'^' + key + r' *: *(\S+)', text, re.M)[-1]
    return (int(last('LB')), int(last('UB')), 'OPTIMAL, proven' in text,
            float(last('time').rstrip('s')))


def run_cip(data, sol, r, tag, threads, limit):
    lp, mst = os.path.join(TMP, tag + '.lp'), os.path.join(TMP, tag + '.mst')
    quiet([EXE, '-i', data, '-r', str(r), '--mip', lp, '--init', sol, '--mst', mst])
    args = [GUROBI, f'TimeLimit={limit}', f'Threads={threads}', f'InputFile={mst}', 'LogFile=', lp]
    lines, secs = stamped(args, os.path.join(LOGS, tag + '.log'))
    for p in (lp, mst):
        os.remove(p)
    text = '\n'.join(lines)
    obj = re.search(r'Best objective ([-0-9.e+]+)', text)
    bound = re.search(r'best bound ([-0-9.e+]+)', text)
    took = re.findall(r'in ([0-9.]+) seconds', text)
    # The objective is an integer, so a fractional bound rounds up.
    return (math.ceil(float(bound.group(1)) - 1e-6) if bound else '',
            round(float(obj.group(1))) if obj else '',
            'Optimal solution found' in text, took[-1] if took else f'{secs:.1f}')


def run_cpsat(data, sol, r, tag, threads, limit):
    args = [sys.executable, '-u', 'experiments/cpsat.py', data, str(r), str(limit), str(threads), sol]
    lines, _ = stamped(args, os.path.join(LOGS, tag + '.log'), env=dict(os.environ, CPSAT_LOG='1'))
    last = [l for l in lines if l][-1]
    _, _, status, obj, bound, took = last.split(',')
    return bound, obj, status == 'optimal', took


def run_rc2(data, sol, r, tag, threads, limit):
    wcnf = os.path.join(TMP, tag + '.wcnf')
    quiet([EXE, '-i', data, '-r', str(r), '--wcnf', wcnf])
    args = [sys.executable, '-u', 'experiments/rc2.py', wcnf]
    # RC2 has no time limit of its own: `timeout` ends it even if the harness died.
    if shutil.which('timeout'):
        args = ['timeout', '-s', 'KILL', str(limit + 60)] + args
    lines, secs = stamped(args, os.path.join(LOGS, tag + '.log'), limit)
    os.remove(wcnf)
    if not any(l.startswith('c PySAT') for l in lines):
        raise RuntimeError(f'RC2 did not start, see the log of {tag}')
    costs =[int(m.group(1)) for l in lines if (m := re.match(r'c cost: (\d+)', l))]
    end = [m for l in lines if (m := re.match(r'END OPTIMUM cost (\d+)', l))]
    if end:
        opt = int(end[0].group(1))
        return opt, opt, True, f'{secs:.1f}'
    # RC2 holds no solution before it ends: only its bound is reported.
    return (costs[-1] if costs else 0), '', False, f'{secs:.1f}'


def variant(extra):
    return lambda *args: run_bmf(*args, extra=extra)


# Ablation: the watcher is switched off through its margin.
VARIANTS = ['residuals', 'ladder', 'inherit', 'empty', 'grid', 'watcher']
RUN = {'bmf': run_bmf, 'cip': run_cip, 'cpsat': run_cpsat, 'rc2': run_rc2,
       'watcher': variant(['--margin', '0']),
       **{v: variant(['--without', v]) for v in VARIANTS if v != 'watcher'}}


def done(out):
    if not os.path.exists(out):
        return set()
    return {(row['instance'], row['r'], row['method']) for row in csv.DictReader(open(out))}


def probe():
    if os.environ.get('NOPROBE'):
        return
    while not halted():
        proc = spawn(['bash', 'experiments/probe.sh', EXE])
        out = proc.communicate()[0]
        children.discard(proc)
        m = re.search(r'in ([0-9.]+)s', out)
        print('probe:', out.strip(), flush=True)
        if m and float(m.group(1)) <= PROBE:
            return
        print('machine throttled, waiting 10 min', flush=True)
        stopping.wait(600)


def sweep(out, tasks, workers, threads, limit):
    """tasks: (instance, r, method, data, solution)."""
    seen = done(out)
    tasks = [t for t in tasks if (t[0], str(t[1]), t[2]) not in seen]
    if not tasks:
        return

    def one(task):
        name, r, method, data, sol = task
        if halted():
            return
        tag = f'{os.path.basename(out)[:-4]}_{name}_r{r}_{method}'
        try:
            lb, ub, proven, took = RUN[method](data, sol, r, tag, threads, limit)
        except Exception as e:
            if not stopping.is_set():
                with lock, open(os.path.join(D, 'errors.log'), 'a') as f:
                    f.write(f'{time.strftime("%m-%d %H:%M:%S")} {tag}: {e!r}\n')
                print('FAILED', tag, repr(e), flush=True)
            return
        # A run cut by a stop is not a result: it is replayed at the next launch.
        if stopping.is_set():
            return
        with lock:
            new = not os.path.exists(out)
            with open(out, 'a', newline='') as f:
                w = csv.writer(f)
                if new:
                    w.writerow(['instance', 'r', 'method', 'lb', 'ub', 'proven', 'time'])
                w.writerow([name, r, method, lb, ub, str(bool(proven)).lower(), took])
            print(os.path.basename(out), name, r, method, lb, ub, proven, took, flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, tasks))


def bench_cases():
    return [(name, r, f'data/{name}.txt', f'solutions/{name}_r{r}.txt') for name, ranks in BENCH for r in ranks]


def scaling(out):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import generate_scaling as g
    # Rank first, so that an interrupted campaign has covered every axis.
    for r in g.RANKS:
        for axis, points in g.axes().items():
            probe()
            previous = None
            for m, n, e in points:
                if halted():
                    return
                names = [g.name(m, n, r, e, k) for k in range(1, g.INSTANCES + 1)]
                if axis != 'rows' and previous is not None:
                    proven = {row['instance'] for row in csv.DictReader(open(out))
                              if row['proven'] == 'true'} if os.path.exists(out) else set()
                    if not proven & set(previous):
                        print(f'{axis} r={r}: m={m} n={n} e={e} skipped', flush=True)
                        continue
                previous = names
                sweep(out, [(b, r, 'bmf', os.path.join(g.D, b + '.txt'),
                             os.path.join(g.D, b + '.planted.txt')) for b in names], 1, 16, LIMIT)


def claim():
    """One harness at a time on a results folder, and a fresh start clears STOP."""
    pid_file = os.path.join(D, 'paper600.pid')
    if os.path.exists(pid_file):
        other = int(open(pid_file).read())
        try:
            os.kill(other, 0)
            sys.exit(f'already running (pid {other}); stop it first')
        except ProcessLookupError:
            pass
    with open(pid_file, 'w') as f:
        f.write(str(os.getpid()))
    stop = os.path.join(D, 'STOP')
    if os.path.exists(stop):
        os.remove(stop)
    signal.signal(signal.SIGINT, halt)
    signal.signal(signal.SIGTERM, halt)
    return pid_file


def main():
    suite = sys.argv[1]
    for d in (LOGS, TMP):
        os.makedirs(d, exist_ok=True)
    pid_file = claim()
    try:
        suites(suite)
    finally:
        os.remove(pid_file)
    if stopping.is_set():
        print('stopped: the runs in progress were killed and will be replayed', flush=True)
        sys.exit(130)
    if halted():
        print('stopped by the STOP file', flush=True)
    else:
        print('done', flush=True)


def suites(suite):
    if suite == 'long':
        limit = int(sys.argv[2])
        top = int(sys.argv[3]) if len(sys.argv) > 3 else None
        out = os.path.join(D, f'long{limit}.csv')
        proven = set()
        bench = os.path.join(D, 'bench.csv')
        if os.path.exists(bench):
            proven = {(row['instance'], row['r']) for row in csv.DictReader(open(bench))
                      if row['method'] == 'bmf' and row['proven'] == 'true'}
        probe()
        sweep(out, [(n, r, 'bmf', d, s) for n, r, d, s in bench_cases()
                    if (n, str(r)) not in proven and (top is None or r <= top)],
              1, 16, limit)
        return
    if suite == 'ablation':
        out = os.path.join(D, 'ablation.csv')
        for v in VARIANTS:
            if halted():
                return
            probe()
            sweep(out, [(n, r, v, d, s) for n, r, d, s in bench_cases() if r in (2, 5, 10)],
                  1, 16, LIMIT)
        return
    if suite == 'scaling':
        scaling(os.path.join(D, 'scaling.csv'))
        return
    methods = sys.argv[2].split(',') if len(sys.argv) > 2 else METHODS
    out = os.path.join(D, suite + '.csv')
    if suite == 'bench':
        cases, wide, narrow, threads = bench_cases(), 1, 4, 16
    else:
        names = sorted(os.path.basename(p)[:-4] for p in glob.glob('experiments/data/synth/*.txt'))
        cases = [(n, r, f'experiments/data/synth/{n}.txt', f'solutions/synth/{n}_r{r}.txt')
                 for r in (2, 5, 10) for n in names]
        wide, narrow, threads = 4, 12, 4
    for method in methods:
        if halted():
            return
        probe()
        sweep(out, [(n, r, method, d, s) for n, r, d, s in cases],
              narrow if method == 'rc2' else wide, threads, LIMIT)


if __name__ == '__main__':
    main()
