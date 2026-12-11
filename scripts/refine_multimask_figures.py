"""Refine A2 figures from audited CSVs; never modify original analysis."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics as st
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/revision_a2/analysis'
DEST = ROOT / 'results/revision_a2/publication_v2'
PROTOCOL_SHA = '15117C3C1DABF3BF93F0F589349A21E0C2D3A87AB6AF32703327448C403216E9'
PINNED = {
    'summary.csv': '07C10B004A67293F90865EDE5AB5A80535749A03C46A0DEA719E3B732B2F5D08',
    'paired_gains.csv': '20F3F6A58AC354D8B78437F611E985A10493DE981C582E9370F8BFEC7C163FBB',
    'paired_summary.csv': '18FBA3DBC64DF0DE66DC4AA92E44CAFC6DB4B425A8C6E59D1883CDD7B183ADDA',
}
NAMES = {'analysis_summary.json', 'controls.csv', 'fig_multimask_nmse.pdf',
         'fig_multimask_nmse.png', 'fig_multimask_paired_gain.pdf',
         'fig_multimask_paired_gain.png', 'paired_gains.csv', 'paired_summary.csv',
         'per_mask_means.csv', 'per_seed_per_mask.csv', 'per_training_seed_means.csv', 'summary.csv'}
METHODS = ('interpolation', 'cnn', 'transformer', 'scaleformer')
LABELS = ('Interpolation', 'CNN', 'Transformer', 'SCALE-Former')
SPLITS = ('val', 'test')
SEEDS = tuple(100_000_000 + 100_000 * i for i in range(1, 21))


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def verify():
    check(sha(ROOT / 'results/revision_a2/frozen_protocol.json') == PROTOCOL_SHA,
          'Frozen protocol changed')
    manifest = json.loads((SOURCE / 'output_manifest.json').read_text(encoding='utf-8-sig'))
    check(set(manifest) == NAMES, 'Unexpected manifest inventory')
    for name, expected in manifest.items():
        check(sha(SOURCE / name) == expected, f'Original artifact changed: {name}')
    for name, expected in PINNED.items():
        check(manifest[name] == expected, f'Audited CSV fingerprint mismatch: {name}')
    print('PASS: 12 original artifacts and frozen protocol')
    return manifest


def read_rows(name):
    with (SOURCE / name).open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def select(rows, **filters):
    return [r for r in rows if all(r[k] == v for k, v in filters.items())]


def prepare(summary, paired, comparison):
    means, gains = {}, {}
    for split in SPLITS:
        for method in METHODS:
            rows = select(summary, split=split, metric='missing', method=method)
            check(len(rows) == 1, f'Invalid summary: {split}/{method}')
            r = rows[0]
            check(int(r['assignments']) == 20, 'Wrong assignment count')
            check(int(r['training_seeds']) == (0 if method == 'interpolation' else 3), 'Wrong training seed count')
            m, sd = float(r['mean_db']), float(r['mask_sd_db'])
            check(math.isfinite(m) and math.isfinite(sd) and sd >= 0, 'Invalid NMSE statistics')
            means[split, method] = (m, sd)
        rows = select(paired, split=split, metric='missing', baseline='transformer')
        by_seed = {int(r['base_seed']): float(r['gain_db']) for r in rows}
        check(len(rows) == 20 and set(by_seed) == set(SEEDS), 'Invalid paired assignment inventory')
        g = [by_seed[b] for b in SEEDS]
        check(all(math.isfinite(x) for x in g), 'Nonfinite paired gain')
        c = select(comparison, split=split, metric='missing', baseline='transformer')
        check(len(c) == 1, 'Invalid paired summary')
        c = c[0]
        for k, v in [('mean_gain_db', st.mean(g)), ('gain_sd_db', st.stdev(g)),
                     ('min_gain_db', min(g)), ('max_gain_db', max(g))]:
            check(math.isclose(float(c[k]), v, rel_tol=0, abs_tol=1e-10), f'Paired summary mismatch: {k}')
        check(math.isclose(st.mean(g), means[split, 'transformer'][0] - means[split, 'scaleformer'][0], abs_tol=1e-10), 'Paired mean mismatch')
        check([int(c[k]) for k in ('wins', 'ties', 'losses')] == [sum(x>0 for x in g), sum(x==0 for x in g), sum(x<0 for x in g)], 'Paired counts mismatch')
        gains[split] = g
    return means, gains


def render(out, means, gains):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.linewidth': .8, 'xtick.labelsize': 8, 'ytick.labelsize': 8})
    colors = ('#707070', '#377eb8', '#d95f02', '#1b7837')
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), sharex=True, sharey=True)
    for i, (ax, split) in enumerate(zip(axes, SPLITS)):
        for j, method in enumerate(METHODS):
            m, sd = means[split, method]
            ax.errorbar(m, j, xerr=sd, fmt='o', color=colors[j], ecolor='0.22',
                        markersize=2.1, elinewidth=1.1, capsize=3, capthick=1.0, zorder=3)
        ax.set_yticks(range(4), LABELS)
        ax.set_title(('(a) Validation (0056)', '(b) Final test (0057)')[i], fontsize=10)
        ax.set_xlabel('Missing-region NMSE (dB)')
        ax.grid(axis='x', alpha=.20)
        ax.set_axisbelow(True)
    lo = min(m-sd for m, sd in means.values()); hi = max(m+sd for m, sd in means.values())
    axes[0].set_xlim(math.floor(lo*2)/2-.1, math.ceil(hi*2)/2+.1)
    axes[0].set_ylim(3.45, -.45)
    fig.tight_layout(w_pad=1.0)
    for ext in ('pdf','png'):
        fig.savefig(out / f'fig_multimask_nmse_v2.{ext}', dpi=300, bbox_inches='tight', pad_inches=.06)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.1, 2.8))
    for split, color, marker, style, label in [('val','#377eb8','o','-','Validation (0056)'),
                                                ('test','#d95f02','s','--','Final test (0057)')]:
        ax.plot(range(1,21), gains[split], marker=marker, markersize=3.2,
                linewidth=1.25, linestyle=style, color=color, label=label)
    ax.axhline(0, color='0.4', linewidth=.8, linestyle=':')
    ax.set(xlabel='Predetermined mask-assignment index', ylabel='NMSE gain over Transformer (dB)',
           xticks=[1,5,10,15,20], xlim=(.5,20.5))
    bottom = min(-.05, min(min(g) for g in gains.values())-.05)
    top = max(2.05, max(max(g) for g in gains.values())+.05)
    ax.set_ylim(bottom, top)
    ax.set_yticks([0,.5,1,1.5,2])
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc='center right', fontsize=8)
    fig.tight_layout()
    for ext in ('pdf','png'):
        fig.savefig(out / f'fig_multimask_paired_gain_v2.{ext}', dpi=300, bbox_inches='tight', pad_inches=.06)
    plt.close(fig)


def main():
    check(not DEST.exists(), f'Refusing to overwrite {DEST}')
    original = verify()
    means, gains = prepare(read_rows('summary.csv'), read_rows('paired_gains.csv'), read_rows('paired_summary.csv'))
    with tempfile.TemporaryDirectory(prefix='a2_figures_', dir=DEST.parent) as temp:
        out = Path(temp) / 'publication_v2'
        out.mkdir()
        render(out, means, gains)
        check(verify() == original, 'Source manifest changed')
        files = {p.name: sha(p) for p in sorted(out.iterdir())}
        check(len(files)==4 and all(p.stat().st_size>0 for p in out.iterdir()), 'Incomplete figure output')
        (out / 'figure_manifest.json').write_text(json.dumps({'source_sha256': PINNED, 'protocol_sha256': PROTOCOL_SHA,
            'script_sha256': sha(Path(__file__)), 'output_sha256': files}, indent=2)+'\n', encoding='utf-8')
        check(not DEST.exists(), 'Output destination appeared during execution')
        out.rename(DEST)
    print(f'PASS: 4 refined figures and 1 manifest saved to {DEST}')
    print('A2.10.3 FIGURE REFINEMENT: PASSED')


if __name__ == '__main__':
    main()
