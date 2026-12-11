"""Generate synthetic straggler traces, run the what-if analyzer on each, and score it
against the known ground truth.

Two experiment sets:
  main      every scenario x 3 seeds; analyzer run with the released MEAN ideal and with
            a MEDIAN ideal; M_W / M_S computed for seed 0 (mean ideal)
  sampling  a 2x-slow worker that is active in 10%, 25% or 100% of 44 steps; the analyzer
            only sees n randomly chosen steps (n = 2, 5, 10, 20; 10 random draws each) or all 44

Usage (from repo root):  python synth/run_sweep.py [--jobs 2] [--only main|sampling]
Output: synth_out/results_main.csv, synth_out/results_sampling.csv
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'synth_out')
PY = sys.executable
SEEDS = [0, 1, 2]
LOCALIZED = {'worker_mag', 'worker_loc', 'multi', 'stage_mag', 'template'}


def main_experiments():
    E = []  # (group, name, template, generator args)
    E.append(('baseline', 'none', 'AR', '--scenario none'))
    for f in [1.1, 1.25, 1.5, 2.0, 3.0]:
        E.append(('worker_mag', f'worker_f{f}', 'AR', f'--scenario worker --dp 0 --stage 0 --factor {f}'))
    E.append(('worker_loc', 'worker_mid', 'AR', '--scenario worker --dp 1 --stage 2 --factor 1.5'))
    E.append(('worker_loc', 'worker_last', 'AR', '--scenario worker --dp 2 --stage 3 --factor 1.5'))
    ws = ['0:0', '2:3', '1:1', '3:2', '0:2', '2:1', '1:3', '3:0']
    for k in [1, 2, 4, 8]:
        E.append(('multi', f'multi_k{k}', 'AR', f'--scenario multi --workers {",".join(ws[:k])} --factor 1.5'))
    for f in [1.1, 1.25, 1.5, 2.0]:
        E.append(('stage_mag', f'stage3_f{f}', 'AR', f'--scenario stage --stage 3 --factor {f}'))
    E.append(('stage_mag', 'stage0_f1.5', 'AR', '--scenario stage --stage 0 --factor 1.5'))
    for f in [1.5, 2.0, 3.0]:
        E.append(('seqlen', f'seqlen_p0.1_f{f}', 'AR', f'--scenario seqlen --prob 0.1 --factor {f}'))
    for pr in [0.02, 0.05, 0.2]:
        E.append(('seqlen', f'seqlen_p{pr}_f2.0', 'AR', f'--scenario seqlen --prob {pr} --factor 2.0'))
    for pause in [0.1, 0.5, 2.0]:
        E.append(('gc', f'gc_{pause}s', 'AR', f'--scenario gc --prob 0.05 --pause {pause}'))
    E.append(('template', 'ST_worker', 'ST', '--scenario worker --dp 1 --stage 1 --factor 1.5'))
    E.append(('template', 'ST_stage3', 'ST', '--scenario stage --stage 3 --factor 1.5'))
    E.append(('template', 'SE_worker', 'SE', '--scenario worker --dp 5 --stage 1 --factor 1.5'))
    E.append(('template', 'SE_stage1', 'SE', '--scenario stage --stage 1 --factor 1.5'))
    E.append(('template_spread', 'SE_seqlen', 'SE', '--scenario seqlen --prob 0.1 --factor 2.0'))
    return [(g, f'{n}_s{s}', t, f'{a} --seed {s}', s) for g, n, t, a in E for s in SEEDS]


def sh(cmd, check=True):
    env = dict(os.environ, PYTHONPATH=ROOT)
    r = subprocess.run(cmd, shell=True, env=env, cwd=ROOT, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f'{cmd}\n{r.stderr[-2000:]}')
    return r


def top(d):
    return max(d, key=lambda k: d[k]) if d else None


def analyze(name, ideal, extra='', root=None):
    rdir = f'{OUT}/res_{ideal}'
    rootarg = f'--root {root}' if root else ''
    sh(f'{PY} synth/wia_variant.py --ideal {ideal} --metadata {OUT}/meta-{name}.yaml '
       f'--trace {OUT}/trace-{name}.parquet --dump-dir {rdir} --decompose-thres 1.0 {rootarg} {extra}')
    return json.load(open(f'{rdir}/{name}.json'))


def run_main(exp):
    group, name, template, gargs, seed = exp
    sh(f'{PY} synth/gen_trace.py --name {name} --template {template} --out {OUT} {gargs}')
    t = json.load(open(f'{OUT}/truth-{name}.json'))
    row = {'group': group, 'name': name, 'config': name.rsplit('_s', 1)[0], 'seed': seed, 'template': template,
           'args': gargs, 'true_S': t['true_S_total'], 'true_S_injected_only': t['true_S'],
           'f_compute_slowed': t['f_compute_slowed'], 'compute_mean_inflation': t['compute_mean_inflation'],
           # bias model: the mean ideal is inflated by the same factor as the mean compute duration
           'pred_err_pct': 100 * (1 / t['compute_mean_inflation'] - 1)}
    tru_dp = {int(k): v for k, v in t['true_by_dp_rank'].items()}
    tru_st = {int(k): v for k, v in t['true_by_stage'].items()}
    for ideal in ['mean', 'median']:
        root = f'{OUT}/root_{name}' if (ideal == 'mean' and seed == 0) else None
        e = analyze(name, ideal, root=root)
        S_e = e['blocking_slowdown']
        est_dp = {int(k.split(',')[0]): v for k, v in (e['blocking_decompose_by_dp_rank'] or {}).items()}
        est_st = {int(k.split(',')[0]): v for k, v in (e['blocking_decompose_by_stage'] or {}).items()}
        row[f'est_S_{ideal}'] = S_e
        row[f'err_pct_{ideal}'] = 100 * (S_e - row['true_S']) / row['true_S']
        row[f'captured_{ideal}'] = (S_e - 1) / (row['true_S'] - 1) if row['true_S'] - 1 > 1e-3 else np.nan
        row[f'replay_{ideal}'] = e['launch_slowdown']
        if group in LOCALIZED:
            row[f'top_dp_ok_{ideal}'] = top(est_dp) == top(tru_dp)
            row[f'top_stage_ok_{ideal}'] = top(est_st) == top(tru_st)
        if root:  # characterization metrics, as the paper computes them
            res = f'{OUT}/res_mean/{name}.json'
            sh(f'{PY} analyzer/compute_mw.py --trial {name} --dump-dir {root} --analysis-result {res} --root {root}')
            sh(f'{PY} analyzer/compute_ms.py --trial {name} --dump-dir {root} --analysis-result {res} --root {root}')
            row['M_W'] = json.load(open(f'{root}/mw-{name}.json'))['Mw']
            row['M_S'] = json.load(open(f'{root}/ms-{name}.json'))['Ms']
    return row


def sampling_experiments():
    E = []
    for frac in [0.1, 0.25, 1.0]:
        E.append((frac, f'samp_frac{frac}', f'--scenario worker --dp 0 --stage 0 --factor 2.0 --step-frac {frac} --seed 0'))
    return E


def run_sampling_one(job):
    name, frac, n, draw, steps = job
    tag = f'{name}_n{n}_d{draw}'
    # copy the trace under a per-job name so result files do not collide
    for kind in ['trace', 'meta']:
        ext = 'parquet' if kind == 'trace' else 'yaml'
        src, dst = f'{OUT}/{kind}-{name}.{ext}', f'{OUT}/{kind}-{tag}.{ext}'
        if not os.path.exists(dst):
            os.link(src, dst) if kind == 'trace' else open(dst, 'w').write(open(src).read().replace(name, tag))
    e = analyze(tag, 'mean', extra='--step ' + ' '.join(map(str, steps)))
    t = json.load(open(f'{OUT}/truth-{name}.json'))
    inj, free = np.array(t['step_t_injected']), np.array(t['step_t_noisefree'])
    S_full = inj.mean() / free.mean()
    S_sub = inj[steps].mean() / free[steps].mean()
    for kind, ext in [('trace', 'parquet'), ('meta', 'yaml')]:
        os.remove(f'{OUT}/{kind}-{tag}.{ext}')
    return {'name': name, 'step_frac': frac, 'n_steps': n, 'draw': draw,
            'true_S_full_run': S_full, 'true_S_profiled_steps': S_sub, 'est_S': e['blocking_slowdown'],
            'err_vs_full_pct': 100 * (e['blocking_slowdown'] - S_full) / S_full,
            'err_vs_profiled_pct': 100 * (e['blocking_slowdown'] - S_sub) / S_sub}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--only', choices=['main', 'sampling'])
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    pd.set_option('display.width', 220)

    if a.only in (None, 'main'):
        with ProcessPoolExecutor(a.jobs) as ex:
            rows = list(ex.map(run_main, main_experiments()))
        df = pd.DataFrame(rows)
        df.to_csv(f'{OUT}/results_main.csv', index=False)
        summ = df.groupby(['group', 'config'], sort=False)[['true_S', 'est_S_mean', 'err_pct_mean', 'pred_err_pct',
                                                             'est_S_median', 'err_pct_median']].mean()
        print(summ.round(3).to_string())
        print(f'\nSaved {OUT}/results_main.csv ({len(df)} traces)')

    if a.only in (None, 'sampling'):
        jobs = []
        for frac, name, gargs in sampling_experiments():
            sh(f'{PY} synth/gen_trace.py --name {name} --out {OUT} --no-group-truth {gargs}')
            n_total = len(json.load(open(f'{OUT}/truth-{name}.json'))['step_t_injected'])
            for n in [2, 5, 10, 20]:
                for d in range(10):
                    rng = np.random.default_rng(1000 * n + d)
                    jobs.append((name, frac, n, d, sorted(rng.choice(n_total, n, replace=False).tolist())))
            jobs.append((name, frac, n_total, 0, list(range(n_total))))
        with ProcessPoolExecutor(a.jobs) as ex:
            rows = list(ex.map(run_sampling_one, jobs))
        ds = pd.DataFrame(rows)
        ds.to_csv(f'{OUT}/results_sampling.csv', index=False)
        print(ds.groupby(['step_frac', 'n_steps'])[['err_vs_full_pct', 'err_vs_profiled_pct']]
              .agg(['mean', 'std', 'min', 'max']).round(2).to_string())
        print(f'\nSaved {OUT}/results_sampling.csv ({len(ds)} runs)')


if __name__ == '__main__':
    main()
