"""Read-only audit and publication analysis for frozen revision A2."""
from __future__ import annotations

import csv
import json
import math
import os
import statistics as st
import tempfile
from pathlib import Path

from scripts import evaluate_multimask as ev

ROOT = ev.ROOT
DEST = ROOT / 'results/revision_a2/analysis'
METHODS = ('interpolation', 'cnn', 'transformer', 'scaleformer')
LABELS = {'interpolation': 'Interpolation', 'cnn': 'CNN',
          'transformer': 'Transformer', 'scaleformer': 'SCALE-Former'}
EXPECTED_EVALUATOR = 'D95E8AD84503A4DA266F4D891C614AFB6D6C9B36EF32426083327D700AE83F17'


def write_csv(path, rows):
    ev.require(bool(rows), 'Empty table')
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def summarize(data):
    """Keep splits, metrics and crossed training/mask effects separate."""
    summary, per_mask, paired, comparisons, per_training = [], [], [], [], []
    for split in ev.SPLITS:
        for metric in ev.METRICS:
            col = f'{metric}_nmse_db'
            values = {}
            for method in METHODS:
                seeds = (None,) if method == 'interpolation' else ev.SEEDS
                matrix = [[data[split, base][method, seed][col] for seed in seeds]
                          for base in ev.ADDITIONAL]
                means = [st.mean(row) for row in matrix]
                seed_means = [st.mean(row[i] for row in matrix) for i in range(len(seeds))]
                values[method] = means
                summary.append(dict(split=split, metric=metric, method=method,
                    assignments=len(means), training_seeds=0 if seeds == (None,) else len(seeds),
                    mean_db=st.mean(means), mask_sd_db=st.stdev(means),
                    training_seed_sd_db=st.stdev(seed_means) if len(seeds)>1 else None,
                    best_db=min(means), best_base_seed=ev.ADDITIONAL[means.index(min(means))],
                    worst_db=max(means), worst_base_seed=ev.ADDITIONAL[means.index(max(means))]))
                per_training.extend(dict(split=split, metric=metric, method=method,
                    training_seed=seed, mean_db=avg) for seed, avg in zip(seeds, seed_means))
                per_mask.extend(dict(split=split, metric=metric, method=method,
                    base_seed=base, mean_db=avg) for base, avg in zip(ev.ADDITIONAL, means))
            for baseline in METHODS[:-1]:
                gains = [a-b for a,b in zip(values[baseline], values['scaleformer'])]
                avg = st.mean(gains)
                comparisons.append(dict(split=split, metric=metric, baseline=baseline,
                    mean_gain_db=avg, gain_sd_db=st.stdev(gains), min_gain_db=min(gains),
                    min_gain_base_seed=ev.ADDITIONAL[gains.index(min(gains))],
                    max_gain_db=max(gains), max_gain_base_seed=ev.ADDITIONAL[gains.index(max(gains))],
                    wins=sum(x>0 for x in gains), ties=sum(x==0 for x in gains), losses=sum(x<0 for x in gains),
                    geometric_mean_linear_reduction_pct=100*(1-10**(-avg/10))))
                paired.extend(dict(split=split, metric=metric, baseline=baseline,
                    base_seed=base, gain_db=gain) for base,gain in zip(ev.ADDITIONAL,gains))
    return summary, per_mask, paired, comparisons, per_training


def figures(path, summary, paired):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    colors = ['#707070', '#377eb8', '#d95f02', '#1b7837']
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0), sharex=True, sharey=True)
    for ax, split in zip(axes, ev.SPLITS):
        rows = [r for r in summary if r['split']==split and r['metric']=='missing']
        for j, r in enumerate(rows):
            ax.errorbar(r['mean_db'], j, xerr=r['mask_sd_db'], fmt='o', color=colors[j],
                        capsize=3, markersize=5)
        ax.set_yticks(range(4), [LABELS[m] for m in METHODS])
        ax.set_title('Validation (0056)' if split=='val' else 'Final test (0057)')
        ax.set_xlabel('Missing-region NMSE (dB)')
        ax.grid(axis='x', alpha=.2)
    axes[0].invert_yaxis()
    fig.tight_layout()
    for ext in ('pdf','png'):
        fig.savefig(path / f'fig_multimask_nmse.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.1, 3.0))
    for split, color, marker in [('val','#377eb8','o'),('test','#d95f02','s')]:
        rows = [r for r in paired if r['split']==split and r['metric']=='missing' and r['baseline']=='transformer']
        ax.plot(range(1,21), [r['gain_db'] for r in rows], marker=marker, markersize=3.5,
                linewidth=1.2, color=color, label='Validation (0056)' if split=='val' else 'Final test (0057)')
    ax.axhline(0, color='0.4', linewidth=.8, linestyle='--')
    ax.set(xlabel='Predetermined mask-assignment index', ylabel='NMSE gain over Transformer (dB)', xticks=range(1,21))
    ax.grid(axis='y', alpha=.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ('pdf','png'):
        fig.savefig(path / f'fig_multimask_paired_gain.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    os.chdir(ROOT)
    ev.require(not DEST.exists(), f'Refusing to overwrite analysis: {DEST}')
    protocol = ev.load_protocol()
    ev.verify_integrity(protocol)
    evaluator_sha = ev.sha256_file(Path(ev.__file__))
    ev.require(evaluator_sha == EXPECTED_EVALUATOR, 'Evaluator fingerprint mismatch')
    import torch
    from src.data.masking import make_frequency_mask
    identity = ev.read_json(ev.path_for('val','smoke',42))['payload']['runtime']
    ev.require(str(torch.__version__) == identity['torch'], 'Mask RNG environment differs from evaluation')
    data, raw, controls, manifest = {}, [], [], []
    seen_masks = {split: set() for split in ev.SPLITS}
    for split in ev.SPLITS:
        schedule = [('smoke',42), ('reproduce',42)] + [('full',b) for b in ev.ADDITIONAL]
        expected = {ev.path_for(split,mode,base) for mode,base in schedule}
        ev.require(set((ev.OUTPUT/split).glob('*.json')) == expected, f'Unexpected artifact inventory: {split}')
        for mode, base in schedule:
            path = ev.path_for(split, mode, base)
            digest = ev.expected_mask_digest(torch, make_frequency_mask, base, ev.expected_count(split,mode))
            payload = ev.read_completed(path, split=split, mode=mode, base=base, protocol=protocol,
                identity=identity, evaluator_sha=evaluator_sha, mask_sha=digest)
            manifest.append(dict(path=path.relative_to(ROOT).as_posix(), sha256=ev.sha256_file(path),
                                 bytes=path.stat().st_size, payload_sha256=ev.payload_hash(payload)))
            prefix = dict(split=split, run=payload['run'], mode=mode, base_seed=base,
                          num_samples=payload['num_samples'], mask_sha256=digest)
            if mode != 'full':
                controls.extend({**prefix, **r} for r in payload['rows'])
            else:
                ev.require(digest not in seen_masks[split], f'Duplicate assignment digest: {split}/{base}')
                seen_masks[split].add(digest)
                data[split,base] = {(r['method'],r['training_seed']):r for r in payload['rows']}
                raw.extend({**prefix, **r} for r in payload['rows'])
            print(f'PASS: {split} {mode} {base}', flush=True)
    ev.require(len(raw)==400 and len(controls)==40 and len(manifest)==44 and len(data)==40, 'Incomplete evaluation matrix')
    summary, per_mask, paired, comparisons, per_training = summarize(data)
    ev.require((len(summary),len(per_mask),len(paired),len(comparisons),len(per_training))==(16,320,240,12,40), 'Analysis cardinality mismatch')
    ev.require(all(r['wins']+r['ties']+r['losses']==20 for r in comparisons), 'Invalid comparison counts')
    # Freeze original reference comparisons separately from new-mask statistics.
    for r in summary:
        key = (r['split'],r['method'])
        vals = [x[f"{r['metric']}_nmse_db"] for x in controls if x['mode']=='reproduce' and (x['split'],x['method'])==key]
        r['reproduced_base42_mean_db'] = st.mean(vals)
        r['difference_from_base42_db'] = r['mean_db']-r['reproduced_base42_mean_db']
    ev.verify_integrity(protocol)
    # Build outputs in a temporary directory, publish only after all checks succeed.
    with tempfile.TemporaryDirectory(prefix='a2_analysis_', dir=DEST.parent) as temp:
        out = Path(temp)/'analysis'
        out.mkdir()
        for name, rows in [('per_seed_per_mask',raw),('controls',controls),('summary',summary),
                           ('per_mask_means',per_mask),('paired_gains',paired),('paired_summary',comparisons),
                           ('per_training_seed_means',per_training)]:
            write_csv(out/f'{name}.csv', rows)
        figures(out, summary, paired)
        write_json(out/'analysis_summary.json', {'protocol_sha256':ev.PROTOCOL_SHA256,
            'evaluator_sha256':evaluator_sha, 'analysis_script_sha256':ev.sha256_file(Path(__file__)),
            'runtime':identity,'full_assignments':40,'full_result_rows':400,'control_rows':40,
            'sample_level_reconstructions':2044200,'statistics':summary,'paired_comparisons':comparisons,
            'source_artifacts':manifest,'interpretation':'Descriptive crossed-design statistics; same measured samples reused across mask assignments. No independence claim. Ties use exact equality of assignment means.'})
        for record in manifest:
            ev.require(ev.sha256_file(ROOT/record['path'])==record['sha256'], 'Source result changed during analysis')
        ev.verify_integrity(protocol)
        ev.require(ev.sha256_file(Path(ev.__file__))==evaluator_sha, 'Evaluator changed during analysis')
        write_json(out/'output_manifest.json', {p.name:ev.sha256_file(p) for p in sorted(out.iterdir()) if p.is_file()})
        ev.require(not DEST.exists(), 'Analysis destination appeared during execution')
        out.rename(DEST)
    print('\n===== MISSING-REGION NMSE (dB) =====')
    for r in summary:
        if r['metric']=='missing':
            ts = 'N/A' if r['training_seed_sd_db'] is None else f"{r['training_seed_sd_db']:.6f}"
            print(f"{r['split']:4} {r['method']:14} mean={r['mean_db']:.6f} mask_sd={r['mask_sd_db']:.6f} train_sd={ts}")
    print('\n===== PAIRED MISSING-REGION GAINS (dB) =====')
    for r in comparisons:
        if r['metric']=='missing':
            print(f"{r['split']:4} {r['baseline']:14} mean={r['mean_gain_db']:.6f} sd={r['gain_sd_db']:.6f} min={r['min_gain_db']:.6f} max={r['max_gain_db']:.6f} W/T/L={r['wins']}/{r['ties']}/{r['losses']}")
    print('PASS: 44 validated artifacts; 400 full result rows; 40 control rows')
    print(f'Outputs: {DEST}')
    print('REVISION A2.9 ANALYSIS: PASSED')


if __name__ == '__main__':
    main()
