"""AFHQv2 at 257 NFE on 50k images: DIAL@200k and VP-lambda@200k. The rule is fixed on 21 November, before these cells.

Question. In the reference solve (257 NFE) AFHQv2 has only 10k cells (nfe_limit_eval.py, lane a, H200).
DIAL@200k - VP-lambda@200k is -0.163 under DPM++ 2M and -0.164 under EDM Heun. The intervals [-0.344; +0.019] and
[-0.377; +0.023] (nfe_limit_afhq_bootstrap.py) include zero. The sign matches 35 NFE, where all four 50k intervals
lie below zero. These cells give the same contrast at 50k.

Rule.
- DIAL@200k - VP-lambda@200k at 50k, DPM++ 2M with 257 NFE, sampling seed 0. The point and its conditional 95%
  bootstrap interval (nfe_limit_afhq50k_bootstrap.py) are reported, whatever they are.
- The difference is called resolved only if the interval excludes zero. Otherwise: same sign, difference unresolved,
  as main Sec. 5.4 says for 10k. No equivalence threshold.
- EDM Heun is not run: at 10k the two solvers agree within 0.006 for both models.
- One training run per model, one sampling seed. Both cells on H200, as the 10k cells.

Cells. Window [-10; 9.115429865459795], Tweedie, sampling seed 0, 256 trajectory calls (NFE 257), 50k images. The
checkpoints are those of the 10k cells of nfe_limit_eval.py: afhq_fox and afhq_a, checkpoint 4 (200k). Lanes afhqdial
and afhqvpl, one cell each, one lane per card. Configs are those of nfe_limit_eval.py for these models
(gpu2_queue_eval.config_of at 34 calls, 50k); only eval.sampling_num_scales and eval.num_samples change. Everything
else is nfe_limit_eval.py: preflight, queue, report, summary.

Run through run_nfe_limit_afhq50k.sh from a separate worktree; NFE_LIMIT_LANE=afhqdial|afhqvpl.
`nfe_limit_afhq50k_eval.py combine DIR...` prints the point contrast and the 10k cells from lane summaries.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import nfe_limit_eval as n

DPM, TOP, TEN_K, FIFTY_K = n.DPM, n.TOP, n.TEN_K, n.FIFTY_K
LANES = ('afhqdial', 'afhqvpl')
CARD = 'H200'
DIAL, VPL = 'afhq_dial_nfe257_dpm_50k', 'afhq_vpl_nfe257_dpm_50k'
REFERENCE_10K = dict(dpm=-0.163, heun=-0.164, dpm_interval=[-0.344, 0.019], heun_interval=[-0.377, 0.023],
                     source='nfe_limit_20261116/bootstrap_afhq/summary.md')

MODELS = {
    'AFHQ_DIAL': dict(n.MODELS['AFHQ_DIAL'], lane='afhqdial'),
    'AFHQ_VPL': dict(n.MODELS['AFHQ_VPL'], lane='afhqvpl'),
}


def lane():
    value = os.environ.get('NFE_LIMIT_LANE', '')
    if value not in LANES:
        raise ValueError('NFE_LIMIT_LANE must be one of {}, not {!r}'.format(', '.join(LANES), value))
    return value


def run(name):
    spec = n.resolve(name)
    began, clock = time.time(), time.monotonic()
    result = subprocess.run([sys.executable, '-u', 'main.py', '--mode=eval',
                             '--config=nfe_limit_afhq50k_eval.py:' + name, '--workdir=workdirs/' + spec['work'],
                             '--eval_folder=' + n.eval_folder(name)], cwd=str(n.ROOT))
    n.write_json(n.LOGS / (name + '_timing.json'), dict(started_unix=began, finished_unix=time.time(),
        elapsed_seconds=time.monotonic() - clock, returncode=result.returncode))
    result.check_returncode()


# The queue machinery of nfe_limit_eval.py, on the cells of this queue.
n.MODELS = MODELS
n.CELLS = dict([n.cell('AFHQ_DIAL', TOP, DPM, FIFTY_K), n.cell('AFHQ_VPL', TOP, DPM, FIFTY_K)])
n.LANES = LANES
n.LANE_CARD = {name: CARD for name in LANES}
n.lane = lane
n.run = run
CELLS = n.CELLS


def get_config(name):
    return n.get_config(name)


def combine(directories):
    """The point contrast of the rule and the earlier 10k cells; reads summaries only, prints JSON."""
    cells, lanes = {}, {}
    for directory in directories:
        path = Path(directory) / 'summary.json'
        if not path.exists():
            continue
        summary = json.loads(path.read_text())
        lanes[summary['lane']] = '{} ({}/{})'.format(summary['status'], summary['completed_cells'],
                                                    summary['total_cells'])
        for value in summary['cells']:
            cells[value['cell']] = value

    def fid(name):
        value = cells.get(name)
        return None if value is None else value['fid_tweedie_xt']

    contrast = dict(first='AFHQv2 DIAL@200k', second='AFHQv2 VP-lambda@200k', nfe=TOP + 1, method=DPM,
                    num_samples=FIFTY_K, first_fid=fid(DIAL), second_fid=fid(VPL),
                    interval='nfe_limit_afhq50k_bootstrap.py; resolved only if it excludes zero')
    if contrast['first_fid'] is not None and contrast['second_fid'] is not None:
        contrast['difference'] = contrast['first_fid'] - contrast['second_fid']
        contrast['sign'] = 'DIAL better' if contrast['difference'] < 0 else 'VP-lambda better or equal'
        contrast['cards'] = [cells[DIAL]['gpu_name'], cells[VPL]['gpu_name']]
    out = dict(lanes=lanes, rule='nfe_limit_afhq50k_eval.py docstring (21 November)', contrast_50k=contrast,
               reference_10k=dict(REFERENCE_10K, dial_dpm_10k=fid('afhq_dial_nfe257_dpm_10k'),
                                  vpl_dpm_10k=fid('afhq_vpl_nfe257_dpm_10k')))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    if mode == 'preflight':
        sys.exit(n.preflight())
    elif mode == 'queue':
        sys.exit(n.queue())
    elif mode == 'plan':
        for cell_label, cell_spec in CELLS.items():
            print(cell_label, cell_spec)
    elif mode == 'combine':
        sys.exit(combine(sys.argv[2:]))
    else:
        raise SystemExit('Usage: NFE_LIMIT_LANE=afhqdial|afhqvpl nfe_limit_afhq50k_eval.py preflight|queue|plan; '
                         'nfe_limit_afhq50k_eval.py combine DIR...')
