"""Show original human-study images with metric scores on strongly reversed rankings."""
from __future__ import annotations

import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
from textwrap import fill

import pandas as pd
from PIL import Image

from eval_framework.evaluation.correlation import paired_metric_agreement
from scripts.analyze_metric_agreement import load_study, study_directions


def distinct_examples(ranked, count):
    """Keep the strongest remaining inversion whose two trials have not been shown."""
    used = set()
    indices = []
    for row in ranked.itertuples():
        if row.trial_i in used or row.trial_j in used:
            continue
        indices.append(row.Index)
        used.update((row.trial_i, row.trial_j))
        if len(indices) == count:
            break
    return ranked.loc[indices].reset_index(drop=True)


@lru_cache(maxsize=48)
def _read_view(directory, name):
    for extension in ('.ppm', '.png'):
        path = directory / (name + extension)
        if path.is_file():
            with Image.open(path) as image:
                return image.convert('RGB')
    raise FileNotFoundError(f'No saved image for {name} in {directory}')


def _draw_page(views, selected, directions, page, total, start_number):
    import matplotlib.pyplot as plt

    a, b = selected[['metric_a', 'metric_b']].iloc[0]
    fig, axes = plt.subplots(len(selected), 4, squeeze=False, figsize=(12.2, 1 + 3.2 * len(selected)),
                             layout='constrained', width_ratios=(.96, 1, 1, 1))
    fig.suptitle(f'{a} and {b} · Reversed rankings · {page}/{total}',
                 fontsize=17, weight='bold', color='#142d39')
    colors = ('#125e78', '#a04727')
    reference = _read_view(views, 'reference')
    for number, (row, panels) in enumerate(zip(selected.itertuples(), axes), start_number):
        labels, ref, left, right = panels
        labels.set_axis_off()
        labels.text(.03, .76, f'Example {number:02}', transform=labels.transAxes,
                    fontsize=12, weight='bold', color='#142d39')
        for index, (metric, winner) in enumerate(((a, row.a_more_similar), (b, row.b_more_similar))):
            message = fill(f'{metric} prefers trial {winner}', width=25)
            labels.text(.03, .59 - .22 * index, message, transform=labels.transAxes,
                        fontsize=11, weight='bold', color=colors[index], va='top')
        ref.imshow(reference)
        ref.set_title('Reference')
        for ax, side, trial in ((left, 'i', row.trial_i), (right, 'j', row.trial_j)):
            ax.imshow(_read_view(views, f'trial_{trial:03d}'))
            ax.set_title(f'Trial {trial}')
            values = []
            for name, prefix in ((a, 'a'), (b, 'b')):
                arrow = '↑' if directions[name] else '↓'
                values.append(f'{name} {arrow}  {getattr(row, f"{prefix}_score_{side}"):.4f}')
            ax.set_xlabel('\n'.join(values), fontsize=10, color='#243c49')
        for ax in panels[1:]:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True, help='Human-alignment results ZIP or output directory')
    parser.add_argument('--views', type=Path, required=True, help='Folder with the original stimuli and metadata')
    parser.add_argument('--pair', nargs=3, action='append', required=True, metavar=('METRIC_A', 'METRIC_B', 'COUNT'))
    parser.add_argument('--exclude-trials', nargs='+', type=int, default=[],
                        help='Trials already shown in another gallery')
    parser.add_argument('--out', type=Path, required=True, help='Fresh gallery directory')
    args = parser.parse_args()
    scores, manifest = load_study(args.study)
    directions = study_directions(manifest)
    metadata = json.loads((args.views / 'stimuli.json').read_text())
    fingerprint = sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    if fingerprint != manifest['study_fingerprint']:
        parser.error('Saved images do not correspond to this score table')
    scores = scores.loc[~scores['catch_trial'].astype(bool)]
    seen = set()
    selections = []
    for a, b, raw_count in args.pair:
        key = frozenset((a, b))
        if not raw_count.isdecimal() or int(raw_count) < 1:
            parser.error('COUNT must be a positive integer')
        if len(key) != 2 or not key <= directions.keys() or key in seen:
            parser.error('Choose a distinct pair of known metrics once')
        seen.add(key)
        _, ranked = paired_metric_agreement(scores, {a: directions[a], b: directions[b]},
                                             examples_per_pair=len(scores) * (len(scores) - 1) // 2)
        previously_shown = ranked['trial_i'].isin(args.exclude_trials) | ranked['trial_j'].isin(args.exclude_trials)
        selected = distinct_examples(ranked.loc[~previously_shown], int(raw_count))
        if len(selected) != int(raw_count):
            parser.error(f'Found only {len(selected)} distinct examples for {a} and {b}')
        selections.append(selected)

    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    args.out.mkdir(parents=True)
    index = ['# نماهای واقعیِ اختلاف متریک‌ها',
             'در هر ردیف همان نمای مرجع و دو نمونه از آزمایش انسانی دیده می‌شود. '
             'برای هر جفت متریک، اختلاف‌های قوی‌تر را از جدول رتبه‌ها انتخاب کرده‌ایم '
             'و از تکرار یک شناسه در همان مجموعه پرهیز کرده‌ایم.',
             'عدد کمتر برای متریک با پیکان رو به پایین و عدد بیشتر برای متریک با پیکان رو به بالا '
             'به معنی شباهت بیشتر به مرجع است. انتخاب این موارد بر اساس اختلاف متریک‌هاست.',
             '[نسخهٔ یکپارچهٔ PDF](gallery.pdf) · [امتیازهای خام و شناسه‌ها](visual_examples.csv)']
    tables = []
    with PdfPages(args.out / 'gallery.pdf') as pdf:
        for selected in selections:
            a, b = selected[['metric_a', 'metric_b']].iloc[0]
            slug = re.sub(r'[^a-z0-9]+', '-', f'{a} {b}'.lower()).strip('-')
            pages = (len(selected) + 2) // 3
            selected = selected.assign(gallery_example=range(1, len(selected) + 1), png='')
            index.append(f'## مقایسهٔ {a} و {b} با {len(selected)} مثال')
            for page, start in enumerate(range(0, len(selected), 3), 1):
                filename = f'{slug}-{page:02}.png'
                selected.loc[start:start + 2, 'png'] = filename
                fig = _draw_page(args.views, selected.iloc[start:start + 3], directions, page, pages, start + 1)
                fig.savefig(args.out / filename, dpi=177, facecolor='white')
                pdf.savefig(fig, facecolor='white')
                plt.close(fig)
                index.append(f'[تصاویر صفحهٔ {page}]({filename})')
            tables.append(selected)
    pd.concat(tables, ignore_index=True).to_csv(args.out / 'visual_examples.csv', index=False)
    (args.out / 'gallery_fa.md').write_text('\n\n'.join(index) + '\n', encoding='utf-8')
    print(f'{sum(map(len, tables))} visual examples written to {args.out}')


if __name__ == '__main__':
    main()
