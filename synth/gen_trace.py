"""Synthetic straggler trace generator with known ground truth.

Takes a released trace as a structural template (same operations, same pipeline
schedule, same dependency graph), gives every operation a clean controlled duration,
injects stragglers of a known kind and size, and re-simulates all timestamps with the
artifact's own simulator.

Ground truth
  true_S        = T(noise + injection) / T(noise only)       slowdown caused by the injection
  true_S_total  = T(noise + injection) / T(no noise, no inj)  what the analyzer should report
  true_by_*     = T(noise + injection on that group only) / T(noise only)
  step_t_*      = per-step times, so the truth of any subset of steps can be computed

Examples (run from the repo root):
  python synth/gen_trace.py --name w1 --scenario worker --dp 0 --stage 0 --factor 1.5
  python synth/gen_trace.py --name st1 --scenario stage --stage 3 --factor 1.3
  python synth/gen_trace.py --name sq1 --scenario seqlen --prob 0.1 --factor 2.0
  python synth/gen_trace.py --name gc1 --scenario gc --prob 0.05 --pause 0.5
  python synth/gen_trace.py --name m1 --scenario multi --workers 0:0,2:3 --factor 1.5
  python synth/gen_trace.py --name n0 --scenario none
"""
import argparse
import functools
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, 'analyzer')]  # analyzer modules import each other both ways

import numpy as np
import pandas as pd
import yaml

from analyzer.metatypes import JobMeta, OpType
from analyzer.wia import parse_trace
from analyzer.simulator import simulate, compute_op2dfidx

COMPUTE = [OpType.forward_compute, OpType.backward_compute]
OUT_COLS = ['dp_rank', 'stage', 'rank', 'step', 'optype', 'start_ts', 'duration', 'seq_id', 'mc', 'mb_id', 'gmc']


def load_template(template, num_steps):
    meta = yaml.safe_load(open(os.path.join(_ROOT, f'data/meta-{template}.yaml')))
    job_meta = JobMeta(**meta)
    dep_on, comm_groups, op2gid, need_dp_sync, df = parse_trace(job_meta, os.path.join(_ROOT, f'data/trace-{template}.parquet'))
    steps = sorted(df.step.unique())
    if num_steps is not None:
        df = df[df.step.isin(steps[:num_steps])]
    df = df.sort_values(['step', 'rank', 'optype', 'seq_id']).reset_index(drop=True)
    for c in ['duration', 'transfer_duration', 'start_ts', 'end_ts']:
        df[c] = df[c].astype('float64')
    return meta, (dep_on, comm_groups, op2gid, need_dp_sync), df


def clean_durations(df, noise, rng):
    """Every op gets the template median for its type; compute ops get small lognormal noise."""
    df = df.copy()
    df['launch_delay'] = 0.0
    comm = df.is_comm.to_numpy()
    med_dur = df[~comm].groupby('optype', observed=True)['duration'].median()
    med_tr = df[comm].groupby('optype', observed=True)['transfer_duration'].median()
    df.loc[~comm, 'duration'] = df.loc[~comm, 'optype'].astype(str).map(med_dur).astype('float64')
    df.loc[comm, 'transfer_duration'] = df.loc[comm, 'optype'].astype(str).map(med_tr).astype('float64')
    is_c = df.optype.isin(COMPUTE).to_numpy()
    if noise > 0:
        df.loc[is_c, 'duration'] *= rng.lognormal(0.0, noise, is_c.sum())
    df['duration'] = df['duration'].fillna(0.0)
    df['transfer_duration'] = df['transfer_duration'].fillna(0.0)
    return df


def injection_multipliers(df, args, rng):
    """Returns (mult, add): new_duration = duration * mult + add."""
    n = len(df)
    mult = np.ones(n)
    add = np.zeros(n)
    is_c = df.optype.isin(COMPUTE).to_numpy()
    dp, st, step = df.dp_rank.to_numpy(), df.stage.to_numpy(), df.step.to_numpy()
    steps = np.array(sorted(df.step.unique()))
    if args.step_frac < 1.0:  # straggler only active in a fraction of steps
        active = rng.choice(steps, max(1, int(round(args.step_frac * len(steps)))), replace=False)
        in_step = np.isin(step, active)
    else:
        in_step = np.ones(n, bool)

    s = args.scenario
    if s == 'none':
        pass
    elif s == 'worker':
        mult[is_c & in_step & (dp == args.dp) & (st == args.stage)] = args.factor
    elif s == 'multi':
        for w in args.workers.split(','):
            d, p = map(int, w.split(':'))
            mult[is_c & in_step & (dp == d) & (st == p)] = args.factor
    elif s == 'stage':
        mult[is_c & in_step & (st == args.stage)] = args.factor
    elif s == 'seqlen':
        # a "long sequence" microbatch is slow on every stage of its DP replica
        mb = df.mb_id.to_numpy()
        keys = pd.MultiIndex.from_arrays([step, dp, mb])
        uniq = keys.unique()
        long_keys = uniq[rng.random(len(uniq)) < args.prob]
        mult[is_c & in_step & keys.isin(long_keys) & (mb >= 0)] = args.factor
    elif s == 'gc':
        # a GC pause hits a random (step, worker) and stalls that worker for `pause` seconds
        is_gc = (df.optype == OpType.gc).to_numpy()
        keys = pd.MultiIndex.from_arrays([step, dp, st])
        uniq = keys.unique()
        hit = uniq[rng.random(len(uniq)) < args.prob]
        add[is_gc & in_step & keys.isin(hit)] = args.pause
    else:
        raise ValueError(s)
    return mult, add


def make_sim(dep_model, df):
    dep_on, comm_groups, op2gid, need_dp_sync = dep_model
    zero_starts = pd.Series(0.0, index=sorted(df.step.unique()))
    return functools.partial(simulate, dep_on, comm_groups, op2gid, need_dp_sync,
                             step_starts=zero_starts, op2dfidx=compute_op2dfidx(df))


def apply(df, mult, add, mask=None):
    out = df.copy()
    m = np.ones(len(df), bool) if mask is None else mask
    out.loc[m, 'duration'] = out.loc[m, 'duration'] * mult[m] + add[m]
    return out


def step_times(sim, df):
    return sim(df, need_df=False)[1].set_index('step').step_time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--template', default='AR', choices=['AR', 'ST', 'SE'])
    p.add_argument('--scenario', required=True, choices=['none', 'worker', 'multi', 'stage', 'seqlen', 'gc'])
    p.add_argument('--dp', type=int, default=0)
    p.add_argument('--stage', type=int, default=0)
    p.add_argument('--workers', default='0:0', help='multi: comma list of dp:stage')
    p.add_argument('--factor', type=float, default=1.5, help='duration multiplier for slowed compute ops')
    p.add_argument('--prob', type=float, default=0.1, help='seqlen/gc: probability per microbatch/worker-step')
    p.add_argument('--pause', type=float, default=0.5, help='gc: pause length in seconds')
    p.add_argument('--step-frac', type=float, default=1.0, help='fraction of steps where the straggler is active')
    p.add_argument('--num-steps', type=int, default=None, help='use only the first N template steps')
    p.add_argument('--noise', type=float, default=0.02, help='lognormal sigma on clean compute durations')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='synth_out')
    p.add_argument('--no-group-truth', action='store_true', help='skip per-dp/stage/worker truth (faster)')
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    meta, dep_model, tmpl = load_template(args.template, args.num_steps)
    clean = clean_durations(tmpl, args.noise, rng)
    mult, add = injection_multipliers(clean, args, rng)
    sim = make_sim(dep_model, clean)

    # ---- the synthetic trace: simulate with injection, then lay steps back to back ----
    df_sim, st = sim(apply(clean, mult, add))
    step_t = st.set_index('step').step_time
    offsets = step_t.cumsum().shift(fill_value=0.0) + 0.05 * np.arange(len(step_t))  # 50 ms gap between steps
    out = df_sim.copy()
    out['start_ts'] = out['start_ts'] + out.step.map(offsets).to_numpy()
    step_map = {s: i for i, s in enumerate(sorted(out.step.unique()))}
    out['step'] = out['step'].map(step_map).astype('int64')
    out = out[OUT_COLS].copy()
    out['optype'] = out['optype'].astype(str).astype('category')
    out['mc'] = out['mc'].astype('int8')
    os.makedirs(args.out, exist_ok=True)
    out.to_parquet(f'{args.out}/trace-{args.name}.parquet', index=False)
    yaml.safe_dump(dict(meta, trial_name=args.name), open(f'{args.out}/meta-{args.name}.yaml', 'w'))

    # ---- ground truth ----
    st_clean = step_times(sim, clean)
    st_free = step_times(sim, clean_durations(tmpl, 0.0, rng))
    t_clean, t_free, t_inj = float(st_clean.mean()), float(st_free.mean()), float(step_t.mean())
    is_c = clean.optype.isin(COMPUTE).to_numpy()
    truth = {
        'name': args.name, 'args': vars(args),
        't_clean': t_clean, 't_noisefree': t_free, 't_injected': t_inj,
        'true_S': t_inj / t_clean,
        'true_S_total': t_inj / t_free,
        'num_ops_injected': int(((mult != 1) | (add != 0)).sum()),
        # share of compute ops slowed, and mean inflation of compute durations (for the bias model)
        'f_compute_slowed': float((mult[is_c] != 1).mean()),
        'compute_mean_inflation': float((clean.duration[is_c] * mult[is_c]).sum() / clean.duration[is_c].sum()),
        'step_t_injected': [float(step_t[s]) for s in sorted(step_t.index)],
        'step_t_noisefree': [float(st_free[s]) for s in sorted(st_free.index)],
    }
    if not args.no_group_truth:
        dp_arr, st_arr = clean.dp_rank.to_numpy(), clean.stage.to_numpy()
        g = lambda m: float(step_times(sim, apply(clean, mult, add, m)).mean()) / t_clean
        truth['true_by_dp_rank'] = {int(d): g(dp_arr == d) for d in range(meta['dp_size'])}
        truth['true_by_stage'] = {int(s): g(st_arr == s) for s in range(meta['pp_size'])}
    json.dump(truth, open(f'{args.out}/truth-{args.name}.json', 'w'), indent=1)
    print(f"[{args.name}] true_S_total={truth['true_S_total']:.4f}  true_S={truth['true_S']:.4f}  "
          f"injected_ops={truth['num_ops_injected']}  -> {args.out}/")


if __name__ == '__main__':
    main()
