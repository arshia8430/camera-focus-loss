"""Prepare, render and analyze a blind review of saved optimization checkpoints."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from eval_framework.evaluation.optimization_review import FOCUS, METRICS, metric_preference, plan_review, score_review
from eval_framework.visualization.optimization_review import blind_html, reveal_html


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / 'scripts/render_review_views.py'


def _json(path, values):
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def _csv(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _archive_rgb(view, directory, size):
    for name in view.get('archived_views', []):
        relative = PurePosixPath(name)
        if len(relative.parts) != 2 or relative.parts[0] != 'scored_views' or relative.suffix != '.npz':
            raise ValueError(f'Invalid scored-view filename {name}')
        path = directory / relative
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as arrays:
            if 'rgb' not in arrays:
                continue
            rgb = arrays['rgb']
            if rgb.shape != (size, size, 3) or rgb.dtype != np.uint8:
                raise ValueError(f'Unexpected archived RGB {path}')
            return rgb
    return None


def prepare(args):
    plan = plan_review(args.trajectory, args.trials_per_dataset, args.seed, args.methods, args.cases_per_dataset)
    args.out.mkdir(parents=True)
    dirs = {name: Path(meta['source']).parent for name, meta in plan['datasets'].items()}
    cached = {}
    for vid, view in plan['views'].items():
        rgb = _archive_rgb(view, dirs[view['dataset']], plan['datasets'][view['dataset']]['image_size'])
        if rgb is not None:
            cached[vid] = rgb
    _json(args.out / 'plan.json', plan)
    with ZipFile(args.out / 'review_input.zip', 'w', compression=ZIP_DEFLATED) as archive:
        archive.write(args.out / 'plan.json', 'plan.json')
        for vid, rgb in cached.items():
            buffer = io.BytesIO()
            Image.fromarray(rgb).save(buffer, format='PNG')
            archive.writestr(f'archived/{vid}.png', buffer.getvalue())
    print(f'{len(plan["cases"])} starts, {len(plan["trials"])} trials, {len(plan["views"])} distinct views '
          f'({len(cached)} archived). Upload {args.out / "review_input.zip"} for replay.')


def _historical_checkout(repo, revision, temp):
    if not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError(f'Expected a full saved Git commit ID, got {revision!r}')
    target = temp / revision
    if target.is_dir():
        return target
    archive_path = temp / f'{revision}.tar'
    with archive_path.open('wb') as stream:
        subprocess.run(['git', '-C', str(repo), 'archive', '--format=tar', revision], stdout=stream, check=True)
    target.mkdir()
    with tarfile.open(archive_path) as archive:
        # Tracked sources come from this repository. Require ordinary files.
        for item in archive.getmembers():
            path = PurePosixPath(item.name)
            if path.is_absolute() or '..' in path.parts or not (item.isfile() or item.isdir()):
                raise ValueError(f'Unexpected member in historical source: {item.name}')
        archive.extractall(target)
    return target


def _restore_archived(plan, input_path, views_dir, datasets, prefix):
    ready = {}
    if input_path.suffix.lower() == '.zip':
        with ZipFile(input_path) as z:
            files = set(z.namelist())
            for vid, view in plan['views'].items():
                member = f'archived/{vid}.png'
                if view['dataset'] in datasets and member in files:
                    with Image.open(io.BytesIO(z.read(member))) as image:
                        size = plan['datasets'][view['dataset']]['image_size']
                        if image.mode != 'RGB' or image.size != (size, size):
                            raise ValueError(f'Unexpected archive image {member}')
                        image.save(views_dir / f'{vid}.png')
                    ready[vid] = 'archive'
    for vid, view in plan['views'].items():
        if vid in ready or view['dataset'] not in datasets:
            continue
        meta = plan['datasets'][view['dataset']]
        source = prefix.get(view['dataset'])
        if source is None:
            source = Path(meta['source']).parent
        rgb = _archive_rgb(view, source, meta['image_size'])
        if rgb is not None:
            Image.fromarray(rgb).save(views_dir / f'{vid}.png')
            ready[vid] = 'archive'
    return ready


def _run_replays(plan, ready, views_dir, datasets, args):
    roots = {'intergs': args.intergs_root, 'hssd': args.hssd_root}
    errors = {}
    with TemporaryDirectory(prefix='camera-historical-render-') as directory:
        temp = Path(directory)
        for dataset in datasets:
            missing = {vid: view for vid, view in plan['views'].items() if view['dataset'] == dataset and vid not in ready}
            if not missing:
                continue
            meta = plan['datasets'][dataset]
            log = views_dir.parent / f'render_{dataset}.log'
            try:
                if dataset == 'intergs' and not roots[dataset]:
                    raise ValueError('Provide --intergs-root pointing to the native evaluation scenes')
                cwd = _historical_checkout(args.source_repo, meta['revision'], temp)
                job = temp / f'{dataset}.json'
                root = roots.get(dataset)
                _json(job, {**meta, 'dataset': dataset, 'root': str(root.resolve()) if root else None,
                            'mode': 'live' if dataset == 'intergs' else meta['mode'], 'views': missing})
                command = [sys.executable, '-c', 'import runpy,sys; runpy.run_path(sys.argv.pop(1),run_name="__main__")',
                           str(WORKER), str(job), str(views_dir.resolve()), str(args.batch_size)]
                with log.open('w', encoding='utf-8') as stream:
                    subprocess.run(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, check=True)
            except (subprocess.CalledProcessError, ValueError, OSError) as exc:
                errors[dataset] = f'{type(exc).__name__}; see {log.name}' if log.is_file() else str(exc)
            for vid in missing:
                if (views_dir / f'{vid}.png').is_file():
                    ready[vid] = 'replay'
    return errors


def _pixel_check(views_dir, ready, case, frame, scores, tolerance):
    reference = case['target']
    if not frame or frame not in ready or reference not in ready:
        return 'missing', None
    old_mse = scores.get('MSE')
    if old_mse is None:
        return ('archive' if ready[frame] == ready[reference] == 'archive' else 'unchecked'), None
    with Image.open(views_dir / f'{reference}.png') as t, Image.open(views_dir / f'{frame}.png') as v:
        a = np.asarray(t, dtype=np.float64) / 255.
        b = np.asarray(v, dtype=np.float64) / 255.
        observed = float(np.mean((a - b) ** 2))
    return ('verified' if abs(observed - old_mse) <= tolerance else 'drift'), observed


def publish_review(plan, root, ready, datasets, tolerance, errors):
    """Use only matching image/score pairs in the participant package."""
    images = root / 'views'
    cases = {case['id']: case for case in plan['cases'] if case['dataset'] in datasets}
    checks = []
    for case in cases.values():
        items = [(0, None, case['initial'], case['initial_scores'])]
        items.extend((step['step'], view, view['view'], view['scores']) for step in case['steps'] for view in step['outputs'])
        for step, view, fid, scores in items:
            check, observed = _pixel_check(images, ready, case, fid, scores, tolerance)
            if view is None:
                case['initial_check'] = check
            else:
                view['check'] = check
            checks.append({'dataset': case['dataset'], 'sample_uid': case['sample_uid'], 'step': step,
                           'optimizer': view['method'] if view else 'initial', 'view_id': fid, 'status': check,
                           'target_source': ready.get(case['target']), 'candidate_source': ready.get(fid),
                           'recorded_mse': scores['MSE'], 'replay_mse': observed})
    (root / 'review.html').write_text(reveal_html(list(cases.values()), METRICS, ready), encoding='utf-8')
    _csv(root / 'view_checks.csv', checks)
    trial_coverage, retained = [], []
    for trial in plan['trials']:
        if trial['case'] not in cases:
            continue
        case = cases[trial['case']]
        step = next(s for s in case['steps'] if s['step'] == trial['step'])
        outputs = {v['method']: v for v in step['outputs']}
        a, b = outputs[trial['a']], outputs[trial['b']]
        eligible = {a['check'], b['check']} <= {'verified', 'archive'}
        trial_coverage.append({'trial_id': trial['id'], 'dataset': case['dataset'], 'sample_uid': case['sample_uid'],
                               'step': step['step'], 'stratum': trial['stratum'],
                               'a_check': a['check'], 'b_check': b['check'], 'included': eligible})
        if eligible:
            retained.append((trial, case, a, b))
    _csv(root / 'trial_coverage.csv', trial_coverage)
    summary = {'requested_trials': len(trial_coverage), 'blind_trials': len(retained), 'ready_views': len(ready),
               'max_absolute_mse_delta': tolerance, 'renderer_errors': errors}
    if retained:
        content = {vid: (images / f'{vid}.png') for _, case, a, b in retained for vid in (case['target'], a['view'], b['view'])}
        fingerprints = {vid: sha256(path.read_bytes()).hexdigest() for vid, path in content.items()}
        assignment = [(t['id'], c['id'], c['target'], a['method'], a['view'], b['method'], b['view'], t['step'])
                      for t, c, a, b in retained]
        study_id = sha256(json.dumps([assignment, fingerprints], sort_keys=True).encode()).hexdigest()[:20]
        aliases = {vid: sha256(f'{study_id}/{vid}'.encode()).hexdigest()[:16] for vid in content}
        trials, key = [], []
        for trial, case, a, b in retained:
            trials.append({'id': trial['id'], 'target': aliases[case['target']], 'A': aliases[a['view']], 'B': aliases[b['view']]})
            row = {'study_id': study_id, 'trial_id': trial['id'], 'dataset': case['dataset'], 'scene': case['scene'],
                   'sample_uid': case['sample_uid'], 'difficulty': case['difficulty'], 'step': trial['step'],
                   'stratum': trial['stratum'], 'loss_a': a['method'], 'loss_b': b['method']}
            for metric, higher in METRICS.items():
                row[f'{metric}_a'], row[f'{metric}_b'] = a['scores'][metric], b['scores'][metric]
                row[f'{metric}_choice'] = metric_preference(row[f'{metric}_a'], row[f'{metric}_b'], higher)
            key.append(row)
        _csv(root / 'trial_key.csv', key)
        page = blind_html(study_id, trials, {aliases[vid]: path for vid, path in content.items()})
        with ZipFile(root / 'blind_review.zip', 'w', compression=ZIP_DEFLATED) as z:
            z.writestr('blind.html', page)
        summary['study_id'] = study_id
    _json(root / 'review_status.json', summary)
    return summary


def render(args):
    if args.plan.suffix.lower() == '.zip':
        with ZipFile(args.plan) as z:
            plan = json.loads(z.read('plan.json'))
    else:
        plan = json.loads(args.plan.read_text())
    if plan.get('version') != 1 or any(not re.fullmatch(r'v\d{5,}', vid) for vid in plan['views']):
        raise ValueError('Invalid review plan version or view IDs')
    datasets = list(dict.fromkeys(args.datasets or plan['datasets']))
    if set(datasets) - set(plan['datasets']):
        raise ValueError('Requested dataset not present in the plan')
    root = args.out
    views = root / 'views'
    views.mkdir(parents=True)
    prefixes = {}
    for entry in args.archive:
        name, sep, path = entry.partition('=')
        if not sep or name not in plan['datasets'] or not Path(path).is_dir():
            raise ValueError('Use --archive DATASET=/path/to/extracted/dataset')
        prefixes[name] = Path(path)
    ready = _restore_archived(plan, args.plan, views, datasets, prefixes)
    errors = {} if args.archive_only else _run_replays(plan, ready, views, datasets, args)
    _json(root / 'review_plan.json', plan)
    status = publish_review(plan, root, ready, datasets, args.mse_tolerance, errors)
    print(f'{status["blind_trials"]}/{status["requested_trials"]} blind trials ready at {root}')
    if errors:
        print('Renderer errors were recorded in review_status.json.', file=sys.stderr)
    if not status['blind_trials']:
        raise SystemExit('No verified blind trials. Inspect review_status.json and view_checks.csv.')


def analyze(args):
    decoded, agreement = score_review(args.key, args.ratings)
    args.out.mkdir(parents=True)
    decoded.to_csv(args.out / 'decoded_votes.csv', index=False)
    agreement.to_csv(args.out / 'agreement_by_rater.csv', index=False)
    groups = agreement.groupby(['dataset', 'stratum', 'metric'], sort=False)
    groups.agg(participants=('participant_id', 'nunique'), participants_with_decisive_votes=('decisive_agreement', 'count'),
               votes=('n_votes', 'sum'), decisive_covered=('n_decisive_covered', 'sum'),
               decisive_agreement=('decisive_agreement', 'mean'),
               three_way_agreement=('three_way_agreement', 'mean')).to_csv(args.out / 'agreement.csv')
    pair = decoded.apply(lambda row: ' / '.join(sorted([row.loss_a, row.loss_b])), axis=1)
    decoded.assign(loss_pair=pair).groupby(['dataset', 'loss_pair', 'preferred_loss']).size().rename('votes').to_csv(
        args.out / 'human_preferences.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    build = commands.add_parser('prepare', help='Select comparable cases and export portable camera data')
    build.add_argument('--trajectory', nargs='+', required=True, type=Path)
    build.add_argument('--methods', nargs='+', default=FOCUS)
    build.add_argument('--trials-per-dataset', type=int, default=12)
    build.add_argument('--cases-per-dataset', type=int, default=4)
    build.add_argument('--seed', type=int, default=20261228)
    build.add_argument('--out', required=True, type=Path)
    play = commands.add_parser('render', help='Reuse archived images or render missing cameras')
    play.add_argument('--plan', required=True, type=Path, help='plan.json or prepared review_input.zip')
    play.add_argument('--datasets', nargs='+', choices=['synth', 'hssd', 'intergs'])
    play.add_argument('--archive', action='append', default=[], metavar='DATASET=PATH')
    play.add_argument('--archive-only', action='store_true', help='Publish with existing RGB images only (CPU)')
    play.add_argument('--source-repo', type=Path, default=ROOT)
    play.add_argument('--intergs-root', type=Path)
    play.add_argument('--hssd-root', type=Path)
    play.add_argument('--batch-size', type=int, default=2)
    play.add_argument('--mse-tolerance', type=float, default=.0005, help='Absolute replay check on RGB in [0,1]')
    play.add_argument('--out', required=True, type=Path)
    score = commands.add_parser('analyze', help='Decode saved blind votes and compare with metric preferences')
    score.add_argument('--key', required=True, type=Path)
    score.add_argument('--ratings', nargs='+', required=True, type=Path)
    score.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        if min(args.trials_per_dataset, args.cases_per_dataset) < 1 or len(set(args.methods)) != len(args.methods):
            parser.error('Use positive trial/case counts and unique optimizer names')
        prepare(args)
    elif args.command == 'render':
        if not 0 <= args.mse_tolerance < 1 or args.batch_size < 1:
            parser.error('Use a positive batch size and a finite MSE tolerance in [0,1)')
        render(args)
    else:
        analyze(args)


if __name__ == '__main__':
    main()
