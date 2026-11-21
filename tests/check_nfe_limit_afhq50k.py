"""CPU checks for the AFHQv2 50k lanes at 257 NFE (nfe_limit_afhq50k_eval.py) and their launcher."""
import importlib.util
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
if importlib.util.find_spec('tensorflow') is None:  # Outside the Docker image.
    import torch._dynamo  # noqa: F401, its import scans module specs, which stubs lack.
    for module in ('tensorflow', 'tensorflow_gan', 'tensorflow_hub', 'tensorflow_datasets',
                   'tensorflow_probability', 'tensorboard', 'torch.utils.tensorboard',
                   'torchvision', 'torchvision.utils', 'torchvision.transforms'):
        sys.modules.setdefault(module, MagicMock())

import torch

import afhq200k_eval
import afhqv2_rtx_train as afhq
import celeba_followup_eval as followup
import gpu2_a50k_grids as g
import gpu2_queue_eval as q
import nfe_limit_afhq50k_eval as x
import nfe_limit_eval as n
import ode_sampling
import run_lib
from artifact_utils import _canonicalize, build_model_manifest

DPM = 'ode_dpmpp_2m'
DIAL, VPL = 'afhq_dial_nfe257_dpm_50k', 'afhq_vpl_nfe257_dpm_50k'


def resolved_manifest(config, protocol):
    resolved = _canonicalize(config)
    resolved.pop('eval')
    resolved['device'] = 'cuda:0'
    return dict(config=resolved, model_manifest=build_model_manifest(config), training_protocol_sha256=protocol)


def plain(config):
    return json.loads(json.dumps(_canonicalize(config)))


def cpu(config):
    config.device = 'cpu' if isinstance(config.device, str) else torch.device('cpu')
    return config


class Base(unittest.TestCase):
    lane = 'afhqdial'

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, str(self.root))
        inputs = self.root / 'workdirs/_training_inputs'
        inputs.mkdir(parents=True)
        (self.root / 'logs').mkdir()
        for key, arm in (('afhq_a', 'a'), ('afhq_vp', 'vp'), ('afhq_fox', 'fox')):
            (inputs / (key + '.json')).write_text(json.dumps(resolved_manifest(afhq.get_config(arm), 'protocol-' + arm)))
        for module, target, value in ((q, 'ROOT', self.root), (q, 'LOGS', self.root / 'logs'), (q, 'INPUTS', inputs),
                                      (g, 'ROOT', self.root), (g, 'LOGS', self.root / 'logs'),
                                      (n, 'ROOT', self.root), (n, 'LOGS', self.root / 'logs'),
                                      (afhq200k_eval, 'ROOT', self.root), (afhq200k_eval, 'LOGS', self.root / 'logs'),
                                      (followup, 'TRAINING_INPUTS', inputs)):
            patcher = patch.object(module, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.dict(os.environ, NFE_LIMIT_LANE=self.lane)
        patcher.start()
        self.addCleanup(patcher.stop)


class Plan(Base):
    def test_cells_and_lanes(self):
        self.assertIs(n.CELLS, x.CELLS)
        self.assertEqual(list(n.CELLS), [DIAL, VPL])
        self.assertEqual(n.lane_cells('afhqdial'), [DIAL])
        self.assertEqual(n.lane_cells('afhqvpl'), [VPL])
        self.assertEqual(n.LANE_CARD, dict(afhqdial='H200', afhqvpl='H200'))
        expected = dict(AFHQ_DIAL=('afhq_fox', 4, 200001), AFHQ_VPL=('afhq_a', 4, 200001))
        for name in n.CELLS:
            spec = n.resolve(name)
            self.assertEqual((spec['source'], spec['ckpt'], spec['step']), expected[spec['model']])
            self.assertEqual((spec['seed'], spec['calls'], spec['count'], spec['method'], spec['dataset']),
                             (0, 256, 50000, DPM, 'AFHQV2'))
            self.assertEqual(spec['work'], spec['source'])

    def test_lane_is_required(self):
        with patch.dict(os.environ, NFE_LIMIT_LANE='a'):
            with self.assertRaisesRegex(ValueError, 'afhqdial, afhqvpl'):
                n.lane()

    def existing_50k(self, model):
        if model == 'AFHQ_DIAL':
            return q.get_config('afhq_fox_c4_m35_{}_seed0'.format(DPM))
        return afhq200k_eval.get_config('afhq_a_c4_m35_{}_seed0'.format(DPM))

    def test_config_at_34_calls_equals_the_existing_50k_cell(self):
        for name in n.CELLS:
            spec = n.resolve(name)
            mine = n.config_of(dict(spec, calls=34))
            self.assertEqual(plain(mine), plain(self.existing_50k(spec['model'])), name)

    def test_config_equals_the_10k_cell_but_for_count(self):
        for name in n.CELLS:
            spec = n.resolve(name)
            mine, ten = plain(x.get_config(name)), plain(n.config_of(dict(spec, count=10000)))
            self.assertEqual((mine['eval'].pop('num_samples'), ten['eval'].pop('num_samples')), (50000, 10000))
            self.assertEqual(mine, ten, name)
            config = x.get_config(name)
            self.assertEqual((config.sampling.method, config.eval.sampling_seed, config.eval.begin_ckpt,
                              config.eval.sampling_num_scales), (DPM, 0, 4, 256))
            self.assertEqual(config.sampling.time_grid, 'uniform_logsnr')
            self.assertEqual((config.sampling.logsnr_min, config.sampling.logsnr_max), (-10.0, 9.115429865459795))
            self.assertEqual(config.data.dataset, 'AFHQV2')


class Grids(Base):
    def test_every_cell_grid_spans_the_window(self):
        for name in n.CELLS:
            spec = n.resolve(name)
            config = cpu(x.get_config(name))
            sde, eps = run_lib.get_sde(config, n_override=256)
            followup.check_cell_grid(config, sde, eps, spec)
            self.assertEqual(int(sde.N), 256)

    def test_sampler_runs_at_256_calls(self):
        def toy_score(sde, model, train, continuous):
            return lambda value, t: -value
        with patch.object(ode_sampling, 'get_score_fn', toy_score):
            for name in n.CELLS:
                config = cpu(x.get_config(name))
                sde, eps = run_lib.get_sde(config, n_override=256)
                torch.manual_seed(0)
                outputs, used = ode_sampling.get_vp_ode_sampler(sde, (1, 3, 8, 8), lambda v: v, DPM, eps, 'cpu')(None)
                self.assertEqual(used, 257)
                self.assertTrue(all(bool(torch.isfinite(v).all()) for v in outputs.values()))


class Queue(Base):
    def test_order_blocking_and_command(self):
        (n.LOGS / 'preflight.json').write_text(json.dumps(dict(failures={})))
        order = []
        with patch.object(n, 'evaluate', lambda name: order.append(name) or True), patch.object(n, 'write_summary'):
            self.assertEqual(n.queue(), 0)
        self.assertEqual(order, [DIAL])
        (n.LOGS / 'preflight.json').write_text(json.dumps(dict(failures=dict(afhq_fox='bad'))))
        with patch.object(n, 'evaluate', lambda name: self.fail(name)), patch.object(n, 'write_summary'):
            self.assertEqual(n.queue(), 1)
        completed = MagicMock(returncode=0)
        with patch.object(x.subprocess, 'run', return_value=completed) as call:
            x.run(VPL)
        command = call.call_args[0][0]
        self.assertIn('--config=nfe_limit_afhq50k_eval.py:' + VPL, command)
        self.assertIn('--workdir=workdirs/afhq_a', command)
        self.assertIn('--eval_folder=eval_nfelimit_' + VPL, command)
        self.assertTrue((n.LOGS / (VPL + '_timing.json')).exists())


def fake(name, fid, card='NVIDIA H200 NVL'):
    return dict(cell=name, fid_tweedie_xt=fid, gpu_name=card)


class Combine(Base):
    def write(self, lane, cells):
        directory = self.root / lane
        directory.mkdir()
        (directory / 'summary.json').write_text(json.dumps(dict(lane=lane, status='completed',
            completed_cells=len(cells), total_cells=len(cells), cells=[fake(k, v) for k, v in cells.items()])))
        return str(directory)

    def run_combine(self, dirs):
        stream = io.StringIO()
        with redirect_stdout(stream):
            self.assertEqual(x.combine(dirs), 0)
        return json.loads(stream.getvalue())

    def test_contrast_and_10k_reference(self):
        dirs = [self.write('afhqdial', {DIAL: 2.40}), self.write('afhqvpl', {VPL: 2.55}),
                self.write('a', dict(afhq_dial_nfe257_dpm_10k=3.302, afhq_vpl_nfe257_dpm_10k=3.466)),
                str(self.root / 'missing')]
        out = self.run_combine(dirs)
        self.assertAlmostEqual(out['contrast_50k']['difference'], -0.15)
        self.assertEqual(out['contrast_50k']['sign'], 'DIAL better')
        self.assertEqual(out['contrast_50k']['cards'], ['NVIDIA H200 NVL'] * 2)
        self.assertEqual((out['reference_10k']['dial_dpm_10k'], out['reference_10k']['vpl_dpm_10k']), (3.302, 3.466))
        self.assertEqual(out['reference_10k']['dpm'], -0.163)

    def test_one_lane_missing(self):
        out = self.run_combine([self.write('afhqdial', {DIAL: 2.40})])
        self.assertNotIn('difference', out['contrast_50k'])
        self.assertIsNone(out['contrast_50k']['second_fid'])


DOCKER = r"""#!/usr/bin/env bash
last="${@: -1}"
case "$1" in
  image) echo sha256:image ;;
  ps) for f in "$STATE"/*.gpus; do [[ -e "$f" ]] || continue; basename "$f" .gpus; done ;;
  inspect)
    [[ -e "$STATE/$last.gpus" ]] || { echo; exit 1; }
    case "$*" in
      *DeviceIDs*) cat "$STATE/$last.gpus" ;;
      *.Name*) echo "/$last" ;;
    esac ;;
  run)
    name=""; prev=""; for arg in "$@"; do [[ "$prev" == --name ]] && name="$arg"; prev="$arg"; done
    [[ -z "$name" ]] && name=check
    printf '%s\n' "$@" > "$STATE/$name.args"; echo '{}' ;;
esac
exit 0
"""
STUBS = {
    'git': '#!/usr/bin/env bash\n[[ "$1" == rev-parse ]] && echo commit\nexit 0\n',
    'nvidia-smi': ('#!/usr/bin/env bash\nif [[ "$*" == *name* ]]; then gpu="${@: -3:1}"; v="GPU_NAME_$gpu"; '
                   'echo "${!v:-NVIDIA H200 NVL}"; else echo "${FREE_MIB:-90000}"; fi\n'),
    'df': '#!/usr/bin/env bash\necho "Filesystem 1 2 3 4"\necho "d 0 0 999999999999999 0"\n',
    'realpath': '#!/usr/bin/env bash\npython3 -c "import os, sys; print(os.path.realpath(sys.argv[-1]))" "$@"\n',
}
RUNS = {
    'afhq_fox': ('afhqv2_rtx_20261108/workdirs/afhqv2_fox_matern32_kappa1000_rtx_seed42', 4),
    'afhq_a': ('afhqv2_a400k_20261113/workdirs/afhqv2_A_vp_pvp_rtx_seed42', 4),
}
RTX = 'NVIDIA RTX PRO 6000 Blackwell Server Edition'


class Launcher(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, str(self.root))
        self.bin, self.state, self.base = self.root / 'bin', self.root / 'state', self.root / 'base'
        for path in (self.bin, self.state, self.root / 'worktree'):
            path.mkdir()
        for name, text in dict(STUBS, docker=DOCKER).items():
            (self.bin / name).write_text(text)
            (self.bin / name).chmod(0o755)
        shutil.copy(str(REPO / 'run_nfe_limit_afhq50k.sh'), str(self.root / 'worktree'))
        main = self.base / 'score_sde_pytorch'
        tfhub = self.base / 'celeba_50k_lo_20261107/gpu2/workdirs/_tfhub_modules' / q.lo.INCEPTION_MODULE
        for path in (main / 'assets/stats', main / 'datasets/afhqv2-64x64', main / 'celeba', tfhub):
            path.mkdir(parents=True, exist_ok=True)
        for path in (main / 'assets/stats/afhqv2_64_cd017afab009_stats.npz',
                     main / 'assets/stats/celeba_64_0c2d89311192_stats.npz', main / 'celeba/list_eval_partition.txt',
                     tfhub / 'saved_model.pb'):
            path.write_text('x')
        for run, ckpt in RUNS.values():
            (self.base / run / 'checkpoints').mkdir(parents=True)
            (self.base / run / 'checkpoints/checkpoint_{}.pth'.format(ckpt)).write_text('x')
            (self.base / run / 'run_manifest.json').write_text('manifest')

    def launch(self, *arguments, **env):
        environment = dict(os.environ, PATH='{}:{}'.format(self.bin, os.environ['PATH']), STATE=str(self.state),
                           NFE_LIMIT_SERVER_BASE=str(self.base), GPU_NAME_1=RTX, **env)
        return subprocess.run(['bash', str(self.root / 'worktree/run_nfe_limit_afhq50k.sh')] + list(arguments),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=environment)

    def test_two_lanes_on_two_h200(self):
        for lane, gpu, container, work in (('afhqdial', '0', 'afhqv2-nfe50k-dial', 'afhq_fox'),
                                           ('afhqvpl', '3', 'afhqv2-nfe50k-vpl', 'afhq_a')):
            result = self.launch('start', lane, gpu)
            self.assertEqual(result.returncode, 0, result.stdout)
            args = (self.state / (container + '.args')).read_text()
            for item in ('device=' + gpu, 'NFE_LIMIT_LANE=' + lane, 'TORCH_CUDA_ARCH_LIST=9.0', 'CUDA_VISIBLE_DEVICES=0',
                         'TORCH_EXTENSIONS_DIR=/workspace/score_sde_pytorch/.torch_extensions_h200',
                         'nfe_limit_afhq50k_eval.py queue',
                         'datasets/afhqv2-64x64,dst=/workspace/score_sde_pytorch/datasets/afhqv2-64x64,readonly',
                         '{}/checkpoints,dst=/workspace/score_sde_pytorch/workdirs/{}/checkpoints,readonly'.format(
                             RUNS[work][0], work)):
                self.assertIn(item, args)
            self.assertEqual(args.count('/checkpoints,readonly'), 1)
            inputs = self.base / 'nfe_limit_afhq50k_20261121' / lane / 'workdirs/_training_inputs'
            self.assertEqual([path.name for path in inputs.iterdir()], [work + '.json'])

    def test_refusals(self):
        self.assertIn(b'lane afhqdial needs H200', self.launch('start', 'afhqdial', '1').stdout)
        self.assertEqual(self.launch('start', 'a', '0').returncode, 2)
        self.assertEqual(self.launch('start', 'afhqdial').returncode, 2)
        self.assertIn(b'need 60000', self.launch('start', 'afhqdial', '0', FREE_MIB='50000').stdout)
        (self.state / 'afhqv2-other.gpus').write_text('0,')
        self.assertIn(b'runs containers: afhqv2-other', self.launch('start', 'afhqdial', '0').stdout)
        (self.base / RUNS['afhq_a'][0] / 'checkpoints/checkpoint_4.pth').unlink()
        self.assertIn(b'Missing input', self.launch('start', 'afhqdial', '3').stdout)

    def test_combine_reads_lanes_and_the_10k_lane(self):
        self.assertIn(b'No lane logs', self.launch('combine').stdout)
        for path in ('nfe_limit_afhq50k_20261121/afhqdial/logs', 'nfe_limit_20261116/a/logs'):
            (self.base / path).mkdir(parents=True)
        result = self.launch('combine')
        self.assertEqual(result.returncode, 0, result.stdout)
        args = (self.state / 'check.args').read_text()
        self.assertIn('dst=/nfe/afhqdial,readonly', args)
        self.assertIn('dst=/prev/a,readonly', args)
        self.assertNotIn('/nfe/afhqvpl', args)


if __name__ == '__main__':
    unittest.main()
