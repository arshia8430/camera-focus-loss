from contextlib import nullcontext
import csv
import json
import shutil
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from eval_framework.evaluation.optimization_review import CAMERA_SHAPES, plan_review, score_review
from scripts.render_review_views import main as render_worker
from scripts.review_optimization import publish_review


def _camera_fields(prefix, position):
    matrices = {'K': np.diag([10., 10., 1.]), 'R': np.eye(3), 't': np.array([position, 0., 0.])}
    return {f'{prefix}_{name}_{i}': value for name in CAMERA_SHAPES
            for i, value in enumerate(matrices[name].flat)}


def _fixture(root):
    dataset = root / 'synth'
    archives = dataset / 'scored_views'
    archives.mkdir(parents=True)
    (root / 'resolved_config.json').write_text(json.dumps({'image_size': 4, 'dataset_options': {'synth': {'split': 'test'}}}))
    (root / 'git_revision.txt').write_text('0' * 40)
    rows, cameras = [], []
    for i, uid in enumerate(['sample-a', 'sample-b']):
        scene = '010'
        cameras.append({'scene': scene, 'sample_uid': uid, 'scene_units_per_metre': 1.,
                        **_camera_fields('target', float(i)), **_camera_fields('candidate', i + .4)})
        for method, step, position, shade in [('initial', 0, .4, 70), ('Soft', 0, .4, 70),
                                              ('MSE', 0, .4, 70), ('Soft', 1, .2, 20), ('MSE', 1, .3, 35)]:
            target, output = f'{uid}-reference.npz', f'{uid}-{method}-{step}.npz'
            np.savez(archives / target, rgb=np.zeros((4, 4, 3), dtype=np.uint8))
            np.savez(archives / output, rgb=np.full((4, 4, 3), shade, dtype=np.uint8))
            rows.append({'dataset': 'synth', 'scene': scene, 'sample_uid': uid, 'view_valid': True,
                         'optimizer': method, 'step': step, 'difficulty': 'near' if i == 0 else 'far',
                         'LPIPS': shade / 100, 'DINOv2': shade / 100 if i == 0 else 1 - shade / 100,
                         'MSE': (shade / 255) ** 2, 'rot_deg': 0., 'trans_m': position, 'logf': 0.,
                         'target_view_file': f'scored_views/{target}', 'candidate_view_file': f'scored_views/{output}',
                         **_camera_fields('camera', i + position)})
    pd.DataFrame(cameras).to_csv(dataset / 'paired_cameras.csv', index=False)
    trajectory = dataset / 'optimization_trajectory.csv'
    pd.DataFrame(rows).to_csv(trajectory, index=False)
    return trajectory


def _cli(*args):
    subprocess.run([sys.executable, '-m', 'scripts.review_optimization', *map(str, args)], check=True)


def test_archived_review_cli_blinding_export_and_decoding(tmp_path):
    trajectory = _fixture(tmp_path / 'run')
    planned, rendered, analyzed = [tmp_path / name for name in ('plan', 'rendered', 'analysis')]
    _cli('prepare', '--trajectory', trajectory, '--out', planned, '--trials-per-dataset', 2)
    with ZipFile(planned / 'review_input.zip') as archive:
        plan = json.loads(archive.read('plan.json'))
        assert len(plan['cases']) == len(plan['trials']) == 2
        assert {t['stratum'] for t in plan['trials']} == {'agreement', 'disagreement'}
        assert len([name for name in archive.namelist() if name.endswith('.png')]) == len(plan['views'])
    _cli('render', '--plan', planned / 'review_input.zip', '--archive-only', '--out', rendered)
    with ZipFile(rendered / 'blind_review.zip') as archive:
        assert archive.namelist() == ['blind.html']
        html = archive.read('blind.html').decode()
        assert all(text not in html for text in ['Soft', 'DINOv2', 'LPIPS', 'sample-a', 'trial_key'])
        assert 'dir="rtl"' in html and 'data:image/png;base64,' in html
    with (rendered / 'trial_key.csv').open() as key:
        rows = list(csv.DictReader(key))
    ratings = tmp_path / 'ratings.csv'
    with ratings.open('w') as stream:
        votes = csv.writer(stream)
        votes.writerow(['study_id', 'participant_id', 'trial_id', 'choice'])
        for row in rows:
            votes.writerow([row['study_id'], 'R1', row['trial_id'], row['LPIPS_choice']])
    _cli('analyze', '--key', rendered / 'trial_key.csv', '--ratings', ratings, '--out', analyzed)
    report = pd.read_csv(analyzed / 'agreement.csv').query("stratum == 'all'").set_index('metric')
    assert report.at['LPIPS', 'decisive_agreement'] == 1
    assert report.at['DINOv2', 'decisive_agreement'] == .5
    assert report.at['Dice', 'decisive_covered'] == 0
    with pytest.raises(ValueError, match='duplicate'):
        score_review(rendered / 'trial_key.csv', [ratings, ratings])
    trial = plan['trials'][0]
    case = next(case for case in plan['cases'] if case['id'] == trial['case'])
    step = next(step for step in case['steps'] if step['step'] == trial['step'])
    view = next(v for v in step['outputs'] if v['method'] == trial['a'])
    drifted = tmp_path / 'drifted'
    shutil.copytree(rendered / 'views', drifted / 'views')
    Image.new('RGB', (4, 4), 'white').save(drifted / 'views' / f'{view["view"]}.png')
    status = publish_review(plan, drifted, dict.fromkeys(plan['views'], 'archive'), ['synth'], .0005, {})
    assert status['blind_trials'] == 1
    coverage = pd.read_csv(drifted / 'trial_coverage.csv').set_index('trial_id')
    assert coverage.at[trial['id'], 'a_check'] == 'drift'
    assert not coverage.at[trial['id'], 'included']


def test_prepare_detects_wrong_target_and_is_seeded(tmp_path):
    trajectory = _fixture(tmp_path)
    assert plan_review([trajectory], 2, 4) == plan_review([trajectory], 2, 4)
    path = trajectory.with_name('paired_cameras.csv')
    wrong = pd.read_csv(path, dtype={'scene': str})
    wrong.loc[0, 'target_t_0'] = 1.5
    wrong.to_csv(path, index=False)
    with pytest.raises(ValueError, match='saved pose errors'):
        plan_review([trajectory], 2, 4)


def test_native_replay_uses_selected_string_scene_ids(monkeypatch, tmp_path):
    class MockScene:
        def render_rgb(self, cameras):
            assert cameras['K'].dtype == np.float32
            return np.zeros((len(cameras['K']), 4, 4, 3), dtype=np.uint8)

        def release(self):
            pass

    class NativeAdapter:
        def __init__(self, options, image_size):
            assert options.scenes == ['0001_839920']
            assert options.mode == 'live' and image_size == 4

        def check_available(self):
            return True, 'ok'

        def capabilities(self):
            return SimpleNamespace(live_render=True)

        def load_scene(self, scene):
            assert scene == '0001_839920'
            return MockScene()

    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True),
                                                              inference_mode=nullcontext))
    monkeypatch.setitem(sys.modules, 'config', SimpleNamespace(dev='cuda'))
    monkeypatch.setitem(sys.modules, 'eval_framework.datasets',
                        SimpleNamespace(InterGSDatasetAdapter=NativeAdapter, SynthDatasetAdapter=None,
                                        HSSDDatasetAdapter=None))
    job = tmp_path / 'job.json'
    camera = {'K': np.eye(3).tolist(), 'R': np.eye(3).tolist(), 't': [0, 0, 0]}
    job.write_text(json.dumps({'dataset': 'intergs', 'root': str(tmp_path), 'mode': 'live', 'split': 'test',
                               'image_size': 4, 'views': {'v00001': {'scene': '0001_839920', 'camera': camera}}}))
    render_worker(job, tmp_path, 1)
    assert (tmp_path / 'v00001.png').is_file()
