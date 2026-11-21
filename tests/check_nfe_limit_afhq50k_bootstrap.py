"""CPU checks for nfe_limit_afhq50k_bootstrap.py on synthetic shards; no server data."""
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import celeba_final_ode_bootstrap as base
import nfe_limit_afhq_bootstrap as original
import nfe_limit_afhq50k_bootstrap as xb

N, BATCH, DIM, IMAGES = 1000, 100, 8, 2000
ROUNDS = N // BATCH
DIAL, VPL = xb.DIAL, xb.VPL


class Fixture(unittest.TestCase):
    shift = {DIAL: 0.0, VPL: 0.3}

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, str(self.root))
        self.inputs, self.out = self.root / 'input', self.root / 'out'
        rng = np.random.default_rng(0)
        reference = rng.normal(size=(IMAGES, DIM)).astype(np.float32)
        buffer = io.BytesIO()
        np.savez(buffer, pool_3=reference)
        self.inputs.mkdir()
        (self.inputs / 'reference_afhqv2.npz').write_bytes(buffer.getvalue())
        sha = base.digest(self.inputs / 'reference_afhqv2.npz')
        for module, attr, value in ((xb.ab, 'N', N), (xb.ab, 'BATCH', BATCH), (xb.ab, 'DIM', DIM),
                                    (xb.ab, 'ROUNDS', ROUNDS), (xb.ab.pdb, 'AFHQ_IMAGES', IMAGES),
                                    (xb.ab.pdb, 'DIM', DIM)):
            patcher = patch.object(module, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        m, c = base.moments(reference)
        vals, vecs = np.linalg.eigh(c)
        ref = (m, c, (vecs * np.sqrt(np.maximum(vals, 0))) @ vecs.T)
        self.fids = {}
        for name, (work, method, _) in xb.ab.CELLS.items():
            d, report, rounds, result = xb.paths(self.inputs, name)
            rounds.mkdir(parents=True)
            result.parent.mkdir(parents=True, exist_ok=True)
            features = (rng.normal(size=(N, DIM)) + self.shift[name]).astype(np.float32)
            for i in range(ROUNDS):
                np.savez(str(rounds / 'statistics_{}.npz'.format(i)), round_id=i,
                         sampling_seed=base.round_seed(0, i), num_samples=BATCH, nfe=257, checkpoint_id='id-' + name,
                         checkpoint_step=200001, protocol_sha256='p', training_protocol_sha256='t',
                         **{xb.ab.FEATURES: features[i * BATCH:(i + 1) * BATCH]})
            self.fids[name] = fid = base.fid(features, ref)
            np.savez(str(report), checkpoint_id='id-' + name, checkpoint_step=200001, dataset_stats_id=sha,
                     num_samples=N, nfe=257, fid_tweedie_xt=fid, protocol_sha256='p', training_protocol_sha256='t')
            (d / 'manifest.json').write_text(json.dumps(dict(config=dict(
                eval=dict(sampling_seed=0, num_samples=N, batch_size=BATCH, sampling_num_scales=256),
                sampling=dict(method=method, logsnr_max=9.115429865459795, logsnr_min=-10.0)))))
            result.write_text(json.dumps(dict(step=200001, method=method, sampling_seed=0, num_samples=N, nfe=257,
                                              checkpoint_id='id-' + name, fid_tweedie_xt=fid,
                                              gpu_name='NVIDIA H200 NVL')))


class Synthetic(Fixture):
    def test_lane_folders(self):
        d, _, _, result = xb.paths(self.inputs, DIAL)
        self.assertEqual(d.relative_to(self.inputs).parts[:3], ('afhqdial', 'workdirs', 'afhq_fox'))
        self.assertEqual(result.relative_to(self.inputs).parts[:2], ('afhqdial', 'logs'))
        self.assertEqual(xb.paths(self.inputs, VPL)[0].relative_to(self.inputs).parts[:3],
                         ('afhqvpl', 'workdirs', 'afhq_a'))

    def test_end_to_end_and_resume(self):
        self.assertEqual(xb.ab.missing(self.inputs), {})
        xb.ab.prepare(self.inputs, self.out)
        self.assertEqual(xb.ab.bootstrap(self.out, 30), 'completed')
        summary = json.loads((self.out / 'summary.json').read_text())
        entry = summary['differences']['{}_minus_{}'.format(DIAL, VPL)]
        self.assertAlmostEqual(entry['point'], self.fids[DIAL] - self.fids[VPL])
        self.assertEqual((entry['repeats'], entry['reading']), (30, 'resolved'))
        self.assertLess(entry['percentile_95'][1], 0)
        self.assertEqual(summary['bootstrap_seed'], 20261121)
        text = (self.out / 'summary.md').read_text()
        self.assertIn('50k', text)
        self.assertNotIn('10k differences', text)
        self.assertIn('| same |', text)
        self.assertEqual(xb.ab.bootstrap(self.out, 40), 'completed')  # Continues the draws.
        self.assertEqual(len(xb.ab.pdb.read_draws(self.out)), 40)
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            xb.ab.bootstrap(self.out, 20)

    def test_audit_refuses_wrong_count(self):
        _, _, _, result = xb.paths(self.inputs, VPL)
        values = json.loads(result.read_text())
        result.write_text(json.dumps(dict(values, num_samples=10000)))
        with self.assertRaisesRegex(ValueError, 'Unexpected queue result'):
            xb.ab.prepare(self.inputs, self.out)

    def test_missing(self):
        (xb.paths(self.inputs, VPL)[2] / 'statistics_3.npz').unlink()
        self.assertEqual(list(xb.ab.missing(self.inputs)), [VPL])


class Unresolved(Fixture):
    shift = {DIAL: 0.0, VPL: 0.0}

    def test_reading_when_the_interval_includes_zero(self):
        xb.ab.prepare(self.inputs, self.out)
        xb.ab.bootstrap(self.out, 30)
        entry = json.loads((self.out / 'summary.json').read_text())['differences']['{}_minus_{}'.format(DIAL, VPL)]
        low, high = entry['percentile_95']
        self.assertTrue(low < 0 < high)
        self.assertIn('unresolved', entry['reading'])


class Module(unittest.TestCase):
    def test_original_unchanged_and_check(self):
        self.assertEqual((original.N, len(original.CELLS)), (10000, 4))
        self.assertIsNot(xb.ab, original)
        xb.check()


if __name__ == '__main__':
    unittest.main()
