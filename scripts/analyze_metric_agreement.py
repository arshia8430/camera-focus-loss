"""Compare saved view metrics on the same human-study stimuli, without using the grades."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from eval_framework.config import EvalConfig
from eval_framework.evaluation.correlation import paired_metric_agreement
from eval_framework.metrics import build_selected_metrics
from eval_framework.reporting.report import _df_to_markdown


STATISTICS = {
    'kendall_tau_b': ('Kendall τ-b', -1., 1.),
    'spearman_rho': ('Spearman ρ', -1., 1.),
    'pairwise_concordance': ('Pairwise concordance', 0., 1.),
}


def load_study(source):
    files = ['metric_scores.csv', 'validated_ratings.csv', 'score_manifest.json']
    if source.is_dir():
        scores, ratings = (pd.read_csv(source / name) for name in files[:2])
        manifest = json.loads((source / files[-1]).read_text())
    else:
        with ZipFile(source) as archive:
            scores, ratings = (pd.read_csv(archive.open(f'results/{name}')) for name in files[:2])
            manifest = json.loads(archive.read(f'results/{files[-1]}'))
    if not scores['study_fingerprint'].eq(manifest['study_fingerprint']).all():
        raise ValueError('Stored scores do not match the study manifest')
    controls = ratings[['trial', 'catch_trial']].drop_duplicates()
    if not controls['trial'].is_unique or not controls['catch_trial'].isin([True, False]).all():
        raise ValueError('Conflicting or invalid trial-control labels')
    return scores.merge(controls, on='trial', how='inner', validate='one_to_one'), manifest


def study_directions(manifest):
    cfg = EvalConfig()
    for category in ('geometric', 'image', 'perceptual', 'region'):
        setattr(cfg.metrics, category, manifest['metric_settings'][category])
    return {m.spec.name: m.spec.higher_is_better for m in build_selected_metrics(cfg)}


def _matrix(pairs, names, column):
    matrix = pd.DataFrame(np.nan, index=names, columns=names)
    for (a, b), value in pairs.set_index(['metric_a', 'metric_b'])[column].items():
        matrix.at[a, b] = matrix.at[b, a] = value
    matrix.index.name = 'metric'
    return matrix


def _heatmap(matrix, title, low, high, n_trials, out):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    n = len(matrix)
    data = matrix.to_numpy()
    fig, ax = plt.subplots(figsize=(max(7, .45 * n + 3), max(5, .42 * n + 2)), layout='constrained')
    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    norm = TwoSlopeNorm(vmin=low, vcenter=(low + high) / 2, vmax=high)
    colors = plt.get_cmap('RdBu').copy()
    colors.set_bad('#f5f6f7')
    image = ax.imshow(np.where(upper, data, np.nan), cmap=colors, norm=norm)
    for i, j in zip(*np.where(upper)):
        value = data[i, j]
        label = f'{value:.2f}' if np.isfinite(value) else '—'
        shade = norm(value)
        ax.text(j, i, label, ha='center', va='center', fontsize=7,
                color='white' if shade < .21 or shade > .80 else '#172633')
    ax.set_xticks(range(n), matrix.columns, rotation=42, ha='left', rotation_mode='anchor')
    ax.tick_params(axis='x', labeltop=True, labelbottom=False, top=False, bottom=False)
    ax.set_yticks(range(n), matrix.index)
    fig.suptitle(f'{title} across view metrics\n{n_trials} study trials · each unordered pair shown once')
    fig.colorbar(image, ax=ax, shrink=.72)
    fig.savefig(out, dpi=185, facecolor='white')
    plt.close(fig)


def _report(out, names, pairs, n_trials, include_catch):
    columns = ['metric_a', 'metric_b', 'kendall_tau_b', 'spearman_rho',
               'pairwise_concordance', 'n_shared_trials', 'n_discordant']
    ranked = pairs.dropna(subset=['kendall_tau_b']).sort_values('kendall_tau_b', ascending=False)
    lines = [
        '# شباهت دوبه‌دوی متریک‌های دوربین',
        f'روی {n_trials} نمونه، {len(names)} متریک و {len(pairs)} جفت متریک بررسی شد. '
        + ('در این اجرا کنترل‌های بدون تغییر نیز حضور دارند.' if include_catch else
           'نمونه‌های کنترلِ بدون تغییر از تحلیل کنار گذاشته شدند.'),
        'هر امتیاز طوری جهت داده شد که عدد بزرگ‌تر به معنی شباهت بیشتر باشد. برای هر جفت فقط نمونه‌هایی وارد محاسبه '
        'شدند که هر دو امتیاز متناهی داشتند. رأی انسانی در هیچ‌یک از سه سنجه به کار نرفت.',
        'سنجهٔ اصلی Kendall τ-b است و تساوی‌های هر دو متریک را لحاظ می‌کند. Spearman همبستگی رتبه‌ها با رتبهٔ '
        'میانگین برای تساوی‌هاست. توافق جفتی به ترتیب هم‌سو یک امتیاز، به ترتیب وارونه صفر و به تساوی یک‌طرفه '
        'نیم‌امتیاز می‌دهد. تساوی دوطرفه از مخرج حذف می‌شود. در CSV، نبود مقدار یعنی سنجه روی دادهٔ مشترک تعریف نشده است.',
        '[جدول همهٔ جفت‌ها](metric_pairs.csv) · [مثال‌های اختلاف](disagreement_examples.csv) · '
        '[جهت معیارها و تنظیم اجرا](coverage.json)',
        '## بالاترین توافق رتبه‌ای',
        _df_to_markdown(ranked[columns].head(6)),
        '## پایین‌ترین توافق رتبه‌ای',
        _df_to_markdown(ranked[columns].tail(6).iloc[::-1]),
        '## خواندن مثال‌های اختلاف',
        'هر ردیف نمونه‌ای است که دو متریک ترتیب دو شناسهٔ آزمون را معکوس داده‌اند. در هر جفت متریک، مثال‌ها ابتدا '
        'بر اساس فاصلهٔ رتبه‌ای کوچک‌تر از دید دو متریک و سپس مجموع آن دو فاصله مرتب شده‌اند. '
        'ستون‌های more_similar شناسهٔ نمای مشابه‌تر از دید هر متریک را نشان می‌دهند.',
        *[f'![{label}]({name}.png)' for name, (label, _, _) in STATISTICS.items()],
        'این خروجی شباهت رفتار متریک‌ها در همین مطالعهٔ تک‌اتاق را توصیف می‌کند. برای انتخاب معیار نزدیک به انسان، '
        'به تحلیل جداگانهٔ توافق با رأی انسانی مراجعه کنید.',
    ]
    (out / 'report_fa.md').write_text('\n\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True, help='Human-alignment results ZIP or output directory')
    parser.add_argument('--out', type=Path, required=True, help='Fresh output directory')
    parser.add_argument('--include-catch', action='store_true', help='Also include unchanged control views')
    parser.add_argument('--examples-per-pair', type=int, default=3)
    args = parser.parse_args()
    if args.examples_per_pair < 0:
        parser.error('Examples per pair must be nonnegative')
    scores, manifest = load_study(args.study)
    n_joined = len(scores)
    n_controls = int(scores['catch_trial'].sum())
    if not args.include_catch:
        scores = scores.loc[~scores['catch_trial'].astype(bool)]
    if len(scores) < 2:
        parser.error('At least two matching eligible study trials are needed')
    directions = study_directions(manifest)
    if len(directions) < 2:
        parser.error('At least two study metrics are needed')
    pairs, disagreements = paired_metric_agreement(scores, directions, examples_per_pair=args.examples_per_pair)
    names = list(directions)
    args.out.mkdir(parents=True)
    pairs.sort_values('kendall_tau_b', ascending=False, kind='stable').to_csv(args.out / 'metric_pairs.csv', index=False)
    disagreements.to_csv(args.out / 'disagreement_examples.csv', index=False)
    for stat, (title, low, high) in STATISTICS.items():
        matrix = _matrix(pairs, names, stat)
        matrix.to_csv(args.out / f'{stat}_matrix.csv')
        _heatmap(matrix, title, low, high, len(scores), args.out / f'{stat}.png')
    _matrix(pairs, names, 'n_shared_trials').to_csv(args.out / 'shared_trials_matrix.csv')
    metadata = {'source': str(args.study), 'study_fingerprint': manifest['study_fingerprint'],
                'joined_trials': n_joined, 'control_trials': n_controls, 'analysis_trials': len(scores),
                'include_catch': args.include_catch, 'n_metrics': len(names), 'n_metric_pairs': len(pairs),
                'metric_directions': {name: 'higher' if higher else 'lower' for name, higher in directions.items()},
                'examples_per_pair': args.examples_per_pair}
    (args.out / 'coverage.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    _report(args.out, names, pairs, len(scores), args.include_catch)
    print(f'{len(pairs)} metric pairs over {len(scores)} study trials. Results: {args.out}')


if __name__ == '__main__':
    main()
