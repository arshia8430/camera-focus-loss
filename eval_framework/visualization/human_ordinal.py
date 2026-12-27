"""Publish figures and tables for human-view ranking agreement."""
from __future__ import annotations

import numpy as np
import pandas as pd

from eval_framework.evaluation.human_ordinal import GRADE_PAIRS, RANK_STATISTICS, rank_ordinal_metrics
from eval_framework.reporting.report import _df_to_markdown


_BLUE = '#17708a'
_ORANGE = '#c3632e'
_GREY = '#677483'
_RANK_LABELS = ('Pairwise\nconcordance', 'Kendall τ-b', 'Grade pairs\n(ORC)', 'Spearman ρ', 'ROC AUC')


def _save(fig, path):
    import matplotlib.pyplot as plt
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)


def _axis(ax, values, chance=.5):
    floor = -.1 if chance == 0 else .45
    if len(values):
        floor = min(floor, max(-1 if chance == 0 else 0, np.min(values) - .04))
    ax.set_xlim(floor, 1.02)
    ax.axvline(chance, color=_GREY, linestyle=':', linewidth=1)
    ax.grid(axis='x', alpha=.2)
    ax.set_axisbelow(True)


def _rank_plot(summary, out, mode):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(RANK_STATISTICS), sharey=True,
                             figsize=(16, max(4.5, .32 * len(summary) + 2)),
                             layout='constrained', width_ratios=(1.25, 1, 1, 1, 1))
    rows = np.arange(len(summary))
    cutoff = summary['max_acceptable_rating'].iloc[0]
    for ax, column, label, chance in zip(axes, RANK_STATISTICS, _RANK_LABELS, (.5, 0, .5, 0, .5)):
        ax.scatter(summary[column], rows, color=_BLUE, s=22, zorder=3)
        values = summary[column].dropna().to_numpy()
        if column == 'pairwise_concordance':
            finite = summary['ci_low'].notna()
            ax.hlines(rows[finite], summary.loc[finite, 'ci_low'], summary.loc[finite, 'ci_high'], color=_ORANGE, lw=2)
            values = np.r_[values, summary['ci_low'].dropna().to_numpy()]
        _axis(ax, values, chance)
        ax.set_xlabel(f'{label}\nAccept grades 1–{cutoff}' if column == 'acceptability_auc' else label)
    axes[0].set_yticks(rows, summary['metric'])
    axes[0].invert_yaxis()
    scope = summary['scope'].iloc[0].replace('_', ' ')
    n_raters = summary.n_participants.iloc[0]
    rater_label = 'rater' if n_raters == 1 else 'raters'
    intervals = '\nPointwise 95% intervals from trial resampling' if summary['ci_low'].notna().any() else ''
    fig.suptitle(f'Agreement with human grades · {mode}\n'
                 f'{summary.n_common_trials.iloc[0]} shared trials · {n_raters} {rater_label} · {scope}{intervals}')
    _save(fig, out / f'ordinal_ranking_{mode}.png')


def _rank_heatmap(ranking, out, mode, *, show_scores=False):
    import matplotlib.pyplot as plt
    columns = [f'rank_{statistic}' for statistic in RANK_STATISTICS]
    matrix = ranking[columns].to_numpy(dtype=float, na_value=np.nan)
    colors = plt.get_cmap('Blues_r').copy()
    colors.set_bad('#ededed')
    width = 11 if show_scores else 8
    fig, ax = plt.subplots(figsize=(width, max(4.5, .32 * len(ranking) + 2)), layout='constrained')
    last_rank = max(2, len(ranking))
    image = ax.imshow(matrix, cmap=colors, vmin=1, vmax=last_rank, aspect='auto')
    for (row, column), rank in np.ndenumerate(matrix):
        label = '—'
        if np.isfinite(rank):
            label = f'{rank:.0f}'
            if show_scores:
                score = ranking[RANK_STATISTICS[column]].iat[row]
                label = f'{score:.4f} ({rank:.0f})'
        ax.text(column, row, label, ha='center', va='center', fontsize=9 if show_scores else 8,
                fontweight='bold' if show_scores and rank == 1 else 'normal',
                color='white' if rank <= 1 + .26 * (last_rank - 1) else '#182633')
    ax.set_xticks(np.arange(len(columns)), _RANK_LABELS)
    ax.tick_params(axis='x', labeltop=True, labelbottom=False, top=False, bottom=False)
    ax.set_yticks(np.arange(len(ranking)), ranking['metric'])
    if show_scores:
        title = 'Agreement scores and ranks'
        subtitle = f'Score (rank) · ROC AUC accepts grades 1–{ranking["max_acceptable_rating"].iloc[0]}'
        filename = f'ordinal_score_rank_table_{mode}.png'
    else:
        title = 'Ranks by agreement statistic'
        subtitle = 'Rows ordered by pairwise concordance'
        filename = f'ordinal_rank_heatmap_{mode}.png'
    ax.set_title(f'{title} · {mode}\n{subtitle}', pad=12)
    fig.colorbar(image, ax=ax, shrink=.65, label='Rank (1 is best)')
    _save(fig, out / filename)


def _heatmap(matrix, counts, out, title, labels, name, *, overall_column=False):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    fig, ax = plt.subplots(figsize=(max(7, 1.15 * len(labels) + 2), max(4.5, .34 * len(matrix) + 2)),
                           layout='constrained')
    colors = plt.get_cmap('RdBu').copy()
    colors.set_bad('#ededed')
    image = ax.imshow(matrix.to_numpy(), cmap=colors, norm=TwoSlopeNorm(vmin=0, vcenter=.5, vmax=1), aspect='auto')
    decimals = 4 if overall_column else 3
    for row in range(len(matrix)):
        for col in range(len(labels)):
            value = matrix.iat[row, col]
            annotation = f'{value:.{decimals}f}' if np.isfinite(value) else '—'
            ax.text(col, row, annotation, ha='center', va='center', fontsize=8,
                    color='white' if np.isfinite(value) and (value >= .82 or value <= .18) else '#182633')
    ax.set_xticks(np.arange(len(labels)), [f'{label}\n{count:,} pairs' for label, count in zip(labels, counts)])
    ax.tick_params(axis='x', labeltop=True, labelbottom=False, top=False, bottom=False)
    if overall_column:
        ax.axvline(len(labels) - 1.5, color='white', linewidth=2)
        ax.get_xticklabels()[-1].set_fontweight('bold')
    ax.set_yticks(np.arange(len(matrix)), matrix.index)
    ax.set_title(title, pad=12)
    fig.colorbar(image, ax=ax, shrink=.65, label='Concordance', ticks=[0, .25, .5, .75, 1])
    _save(fig, out / name)


def _sensitivity_plot(sensitivity, order, out, mode):
    import matplotlib.pyplot as plt
    columns = ('perturbed_only', 'including_controls', 'within_block', 'same_nominal_level')
    labels = ('Perturbed\nviews', 'Including\ncontrols', 'Within\nblock', 'Same nominal\nlevel')
    matrix = sensitivity.pivot(index='metric', columns='scope', values='pairwise_concordance').reindex(
        index=order, columns=columns)
    counts = sensitivity.groupby('scope')['n_comparable_pairs'].max().reindex(columns, fill_value=0)
    _heatmap(matrix, counts, out, f'Agreement under alternative trial and pair selections · {mode}', labels,
             f'ordinal_sensitivity_{mode}.png')


def _contrast_plot(contrasts, reference, out, mode):
    import matplotlib.pyplot as plt
    a = contrasts.loc[contrasts['metric_b'].eq(reference)].rename(columns={'metric_a': 'metric'})
    b = contrasts.loc[contrasts['metric_a'].eq(reference)].rename(columns={'metric_b': 'metric'})
    b = b.assign(delta=-b['delta'], ci_low=-b['ci_high'], ci_high=-b['ci_low'])
    frame = pd.concat([a, b]).dropna(subset=['delta']).sort_values('delta')
    if frame.empty:
        return False
    fig, ax = plt.subplots(figsize=(8, max(4, .30 * len(frame) + 2)), layout='constrained')
    rows = np.arange(len(frame))
    has_interval = frame['ci_low'].notna()
    ax.hlines(rows[has_interval], frame.loc[has_interval, 'ci_low'], frame.loc[has_interval, 'ci_high'],
              color=_ORANGE, lw=2)
    ax.scatter(frame['delta'], rows, color=_BLUE, s=24, zorder=3)
    ax.axvline(0, color=_GREY, linestyle=':')
    ax.set_yticks(rows, frame['metric'])
    ax.set_xlabel(f'Difference in concordance (metric minus {reference})')
    intervals = '\nPointwise 95% trial-bootstrap intervals' if has_interval.any() else ''
    ax.set_title(f'Paired metric comparisons · {mode}{intervals}')
    ax.grid(axis='x', alpha=.2)
    _save(fig, out / f'ordinal_contrasts_{mode}.png')
    return True


def _participant_plot(details, order, out, mode):
    participants = sorted(details['participant_id'].unique())
    if len(participants) < 2:
        return False
    matrix = details.pivot(index='metric', columns='participant_id', values='pairwise_concordance').reindex(
        index=order, columns=participants)
    counts = details.groupby('participant_id')['n_comparable_pairs'].max().reindex(participants)
    labels = [str(i) for i in range(1, len(participants) + 1)]
    _heatmap(matrix, counts, out, f'Pairwise concordance by participant · {mode}\n'
             'Participant columns follow the ID order in ordinal_by_participant.csv', labels,
             f'ordinal_participants_{mode}.png')
    return True


def write_ordinal_report(out, tables, reliability, human_reference, *, bootstrap_reps, seed, reference, expected_participants):
    for name, table in {**tables, 'ordinal_human_reliability': reliability,
                        'ordinal_human_reference': human_reference}.items():
        table.to_csv(out / f'{name}.csv', index=False)
    summary = rank_ordinal_metrics(tables['ordinal_summary'])
    summary.to_csv(out / 'metric_rankings.csv', index=False)
    report = [
        '# Ordinal agreement with human camera-view ratings',
        'The primary score is pairwise concordance among trials with different grades from the same participant. '
        'Metric ties receive half credit. Participant summaries are averaged with equal weights. '
        'All compared metrics use the same available trials within each presentation mode.',
        'Each of the five statistics has its own ranking. Equal scores share a rank, and unavailable scores are unranked. '
        'The overall order follows pairwise concordance. ORC gives equal weight to all six human grade pairs. '
        'ROC AUC measures agreement across the acceptance boundary within each rater and is averaged over eligible raters.',
        f'The expected panel has {expected_participants} raters. This study uses one scene and one reference view. '
        f'The {bootstrap_reps:,} bootstrap draws (seed {seed}) resample shared trials within blocks. '
        'Intervals are pointwise and conditional on the observed study and raters.',
        '[Scores and ranks across all five statistics](metric_rankings.csv) · '
        '[Metric coverage](ordinal_coverage.csv) · [Per-participant results](ordinal_by_participant.csv) · '
        '[All paired differences](ordinal_contrasts.csv) · [Human-only reliability](ordinal_human_reliability.csv) · '
        '[Weighted agreement between raters](ordinal_human_pairwise_kappa.csv) · '
        '[Agreement with the other raters](ordinal_human_reference.csv) · [Acceptance analysis](report.md)',
    ]
    if summary.empty:
        report.append('No shared scored trials are available for ordinal comparison.')
    else:
        for mode, group in summary.groupby('mode', sort=True):
            ranking = group.dropna(subset=['pairwise_concordance'])
            report.append(f'## Presentation mode {mode}')
            if ranking.empty:
                report.append('No participant assigned different grades to shared scored trials.')
                continue
            order = ranking['metric'].tolist()
            cutoff = ranking['max_acceptable_rating'].iloc[0]
            report.append(f'ROC AUC treats human grades 1–{cutoff} as acceptable.')
            fields = ['metric', *RANK_STATISTICS, 'ci_low', 'ci_high']
            report.append('### Scores')
            report.append(_df_to_markdown(ranking[fields], max_rows=len(ranking)))
            ranks = ranking[['metric', *(f'rank_{name}' for name in RANK_STATISTICS)]].rename(columns={
                f'rank_{name}': label.replace('\n', ' ') for name, label in zip(RANK_STATISTICS, _RANK_LABELS)})
            report.append('### Ranks by statistic')
            report.append(_df_to_markdown(ranks.astype(object).where(ranks.notna(), 'N/A'), max_rows=len(ranking)))
            _rank_plot(ranking, out, mode)
            _rank_heatmap(ranking, out, mode)
            _rank_heatmap(ranking, out, mode, show_scores=True)
            report.append(f'![Agreement scores across five statistics](ordinal_ranking_{mode}.png)')
            report.append(f'![Ranks across five statistics](ordinal_rank_heatmap_{mode}.png)')
            report.append(f'![Scores and ranks across five statistics](ordinal_score_rank_table_{mode}.png)')
            pairs = tables['ordinal_grade_pairs'].loc[tables['ordinal_grade_pairs']['mode'].eq(mode)]
            matrix = pairs.pivot(index='metric', columns=['grade_low', 'grade_high'],
                                 values='pairwise_concordance').reindex(index=order, columns=GRADE_PAIRS)
            counts = pairs.groupby(['grade_low', 'grade_high'])['n_pairs'].max().reindex(GRADE_PAIRS)
            matrix[('Overall', '')] = ranking.set_index('metric')['pairwise_concordance']
            _heatmap(matrix, [*counts, ranking['n_comparable_pairs'].max()], out,
                     f'Agreement by human grade pair and overall · {mode}',
                     [*(f'{low} vs {high}' for low, high in GRADE_PAIRS), 'Overall'],
                     f'ordinal_grade_pairs_{mode}.png', overall_column=True)
            report.append(f'![Agreement by grade pair and overall](ordinal_grade_pairs_{mode}.png)')
            sensitivity = tables['ordinal_sensitivity'].loc[tables['ordinal_sensitivity']['mode'].eq(mode)]
            _sensitivity_plot(sensitivity, order, out, mode)
            report.append(f'![Sensitivity to controls and trial order](ordinal_sensitivity_{mode}.png)')
            contrasts = tables['ordinal_contrasts'].loc[tables['ordinal_contrasts']['mode'].eq(mode)]
            if _contrast_plot(contrasts, reference, out, mode):
                report.append(f'![Paired differences against {reference}](ordinal_contrasts_{mode}.png)')
            details = tables['ordinal_by_participant'].loc[tables['ordinal_by_participant']['mode'].eq(mode)]
            if _participant_plot(details, order, out, mode):
                report.append(f'![Agreement by participant](ordinal_participants_{mode}.png)')
    (out / 'ordinal_report.md').write_text('\n\n'.join(report) + '\n', encoding='utf-8')
