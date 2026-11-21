"""Conditional bootstrap interval for AFHQv2 DIAL@200k - VP-lambda@200k at 50k, 257 NFE (CPU only).

The rule is that of nfe_limit_afhq50k_eval.py, fixed on 21 November before the cells: the point and this interval are
reported whatever they are; the difference is called resolved only if the interval excludes zero; no threshold.

Method: nfe_limit_afhq_bootstrap.py unchanged, loaded as a private copy with the two 50k cells. Each cell is resampled
independently: rows with replacement from its own 50k pool_3_tweedie_xt features. Checkpoints and the AFHQv2
reference statistics are fixed. Recomputed point FIDs must match the reports within 0.001. The interval is the spread
of generated samples at fixed weights, not the spread between trainings: one training per model, one sampling seed.

Cells (lanes afhqdial and afhqvpl of nfe_limit_afhq50k_eval.py, H200): DPM++ 2M with 256 trajectory calls plus
Tweedie, sampling seed 0, window [-10; 9.115429865459795], 50k images, batch 512, 98 shards. Bootstrap seed 20261121.

Inputs under --inputs: afhqdial/, afhqvpl/ (lane folders) and reference_afhqv2.npz.
Writes --out: audit.json, draws.jsonl, summary.{json,md}; every 25 repeats and at the end. A rerun continues.
"""
import importlib.util
import json
import time
from pathlib import Path

import numpy as np


def _private_copy():
    """nfe_limit_afhq_bootstrap.py as a separate module object: its cells change here, the original does not."""
    spec = importlib.util.spec_from_file_location('_nfe_limit_afhq_bootstrap_50k',
                                                  str(Path(__file__).with_name('nfe_limit_afhq_bootstrap.py')))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ab = _private_copy()
DIAL, VPL = 'afhq_dial_nfe257_dpm_50k', 'afhq_vpl_nfe257_dpm_50k'
ab.N = 50000
ab.ROUNDS = (ab.N + ab.BATCH - 1) // ab.BATCH  # 98.
ab.SEED = 20261121
ab.CELLS = {  # name: (eval workdir, method, label)
    DIAL: ('afhq_fox', 'ode_dpmpp_2m', 'AFHQv2 DIAL@200k'),
    VPL: ('afhq_a', 'ode_dpmpp_2m', 'AFHQv2 VP-lambda@200k'),
}
ab.INDEX = {name: index for index, name in enumerate(ab.CELLS)}
ab.DIFFS = ((DIAL, VPL),)
LANE = {DIAL: 'afhqdial', VPL: 'afhqvpl'}


def paths(inputs, name):
    work, lane = ab.CELLS[name][0], LANE[name]
    d = inputs / lane / 'workdirs' / work / ('eval_nfelimit_' + name)
    return (d, d / 'report_{}.npz'.format(ab.CKPT), d / 'ckpt_{}'.format(ab.CKPT),
            inputs / lane / 'logs' / (name + '_result.json'))


def summarize(out):
    audit = json.loads((out / 'audit.json').read_text())
    sets = {s['name']: s for s in audit['sets']}
    rows = ab.pdb.read_draws(out)
    target = json.loads((out / 'target.json').read_text())['reps'] if (out / 'target.json').exists() else None
    point = sets[DIAL]['report_fid'] - sets[VPL]['report_fid']
    entry = dict(left=sets[DIAL]['label'], right=sets[VPL]['label'], point=point, repeats=len(rows),
                 sampling_gpu=dict(left=sets[DIAL]['sampling_gpu'], right=sets[VPL]['sampling_gpu']))
    interval, reading = '—', 'no repeats yet'
    if rows:
        values = np.asarray([r['fid'][DIAL] - r['fid'][VPL] for r in rows])
        low, median, high = np.quantile(values, [.025, .5, .975])
        entry.update(percentile_95=[float(low), float(high)], basic_95=[float(2 * point - high), float(2 * point - low)],
                     bootstrap_median=float(median), bootstrap_sd=float(values.std(ddof=1)) if len(values) > 1 else None)
        interval = '[{:+.3f}; {:+.3f}]'.format(low, high)
        reading = 'resolved' if high < 0 or low > 0 else 'same sign as 10k, unresolved' if point < 0 else 'unresolved'
    entry['reading'] = reading
    status = 'completed' if target is not None and len(rows) >= target else 'running'
    ab.pdb.save(out / 'summary.json', dict(status=status, repeats=len(rows), target=target, bootstrap_seed=ab.SEED,
        updated_unix=time.time(), scope=ab.pdb.SCOPE + ' One sampling seed, 50k images.',
        resampling='independent per cell', interval='95% percentile; basic also reported',
        rule='nfe_limit_afhq50k_eval.py docstring: resolved only if the interval excludes zero',
        points={k: v['report_fid'] for k, v in sets.items()}, differences={'{}_minus_{}'.format(DIAL, VPL): entry}))
    same = entry['sampling_gpu']['left'] == entry['sampling_gpu']['right']
    lines = ['# Bootstrap of AFHQv2 DIAL@200k - VP-lambda@200k at 50k, 257 NFE', '',
             'FID after Tweedie, DPM++ 2M, 257 NFE, sampling seed 0, 50k; 95% percentile interval (basic in '
             'summary.json); conditional on fixed weights and reference. Status: {}.'.format(status), '',
             '| Difference | Point | 95% percentile | Repeats | Reading | 50k GPU |', '|---|---|---|---|---|---|',
             '| {} − {} | {:+.3f} | {} | {} | {} | {} |'.format(entry['left'], entry['right'], point, interval, len(rows),
                                                            reading, 'same' if same else 'differs'),
             '', '10k at 257 NFE for comparison: -0.163 [-0.344; +0.019] (DPM++), -0.164 [-0.377; +0.023] (EDM Heun).']
    ab.pdb.write_text(out / 'summary.md', '\n'.join(lines) + '\n')
    return status


def check():
    import nfe_limit_afhq_bootstrap as original
    assert ab.N == 50000 and ab.ROUNDS == 98 and ab.STEP == 200001 and ab.CKPT == 4 and ab.CALLS == 256
    assert original.N == 10000 and len(original.CELLS) == 4, 'The original module must stay unchanged'
    assert ab.SEED != original.SEED
    for name, (work, method, _) in ab.CELLS.items():
        model = 'afhq_dial' if work == 'afhq_fox' else 'afhq_vpl'
        assert name == '{}_nfe{}_dpm_{}k'.format(model, ab.CALLS + 1, ab.N // 1000) and method == 'ode_dpmpp_2m', name
    rng = np.random.default_rng(0)
    real = rng.standard_normal((4000, 8))
    mean, cov = ab.base.moments(real)
    vals, vecs = np.linalg.eigh(cov)
    ref = (mean, cov, (vecs * np.sqrt(np.maximum(vals, 0))) @ vecs.T)
    assert abs(ab.base.fid(real, ref)) < 1e-8
    assert abs(ab.base.fid(real + 0.5, ref) - 8 * 0.25) < 1e-6
    print('nfe limit AFHQv2 50k bootstrap checks passed', flush=True)


ab.paths = paths
ab.summarize = summarize  # ab.bootstrap calls it every 25 repeats and at the end.
ab.check = check
main = ab.main

if __name__ == '__main__':
    main()
