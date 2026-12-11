"""Run the artifact's what-if analyzer with a different idealized-duration rule.

The released analyzer builds the straggler-free "ideal" by giving every computation
operation the MEAN duration of its type and every communication operation the MEDIAN.
This wrapper swaps that one rule at run time (no artifact file is edited) and then runs
analyzer/wia.py's normal main(), so every other step is identical.

  --ideal mean     released behaviour (same as running analyzer/wia.py directly)
  --ideal median   median for computation operations too

Usage: python synth/wia_variant.py --ideal median <all the usual wia.py arguments>
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, 'analyzer')]

import analyzer.analysis_util as au
from analyzer.metatypes import OpType


def reduce_dim_median(sim, df, reduce_dim):
    """Copy of analysis_util.simulation_analysis_reduce_dim_v4 with median for computation ops."""
    all_dims = set(['dp_rank', 'stage', 'step'])
    non_reduce_dim = list(all_dims - set(reduce_dim))
    df_nv = df.copy()
    comm_optypes = OpType.p2p_optypes() + OpType.dp_comm_optypes() + [
        OpType.layernorm_grads_all_reduce, OpType.embedding_grads_all_reduce, OpType.optimizer_clip_main_grad
    ]
    is_comm = df.optype.isin(comm_optypes)
    cols = ['duration', 'transfer_duration']
    for mask in (~is_comm, is_comm):  # median for both computation and communication
        med = df[mask].groupby(['optype'] + non_reduce_dim, observed=False)[cols].transform('median')
        df_nv.loc[mask, cols] = med.loc[mask, cols]
    df_nv, st = sim(df_nv)
    return (*au.get_step_time_ratios(df, df_nv, None, st), df_nv, st)


def main():
    ideal = 'mean'
    if '--ideal' in sys.argv:
        i = sys.argv.index('--ideal')
        ideal = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    if ideal == 'median':
        au.simulation_analysis_reduce_dim_v4 = reduce_dim_median
    elif ideal != 'mean':
        raise SystemExit(f'unknown --ideal {ideal}')
    from analyzer import wia
    wia.main()


if __name__ == '__main__':
    main()
