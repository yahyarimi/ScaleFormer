"""A5.10.1: consolidate immutable external campaign evidence; no training/inference."""
from __future__ import annotations
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/revision_a5'
REL = 'scripts/consolidate_external_evidence.py'
OUT = BASE / 'closure/01_evidence_inventory.json'
FIG = BASE / 'publication/figures/01_figures_manifest.json'
TAB = BASE / 'publication/tables/01_tables_manifest.json'
AUD = BASE / 'analysis/05_independent_verification.json'
FIG_SHA = '0BBACA46624B1492837FC137B2439EA127C5DC76F323DCD6C2D4D1907DB905E9'
TAB_SHA = '0096610E644BCF57057B8AA541B6F9FE1337FED8209C40983CBDE316BAFF1E8A'
AUD_SHA = 'BFAE9ABA0C2FDDF322B42483CC134F81AC610473387B793101210DABC3D1180D'
PARENT = '0b7cbd032b18484f13730f0e4f5fca48ea32b895'


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(raw):
    return hashlib.sha256(raw).hexdigest().upper()


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def git_text(*args):
    return git(*args).decode('utf-8').strip()


def rel(path):
    return path.relative_to(ROOT).as_posix()


def check(path, expected):
    require(sha(path.read_bytes()) == expected, f'Working bytes changed: {rel(path)}')
    require(sha(git('cat-file', 'blob', f'HEAD:{rel(path)}')) == expected,
            f'Committed bytes changed: {rel(path)}')


def envelope(path):
    obj = json.loads(path.read_bytes())
    p = obj['payload']
    digest = sha(json.dumps(p, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())
    require(digest == obj['payload_sha256'], f'Invalid payload: {rel(path)}')
    return p, digest


def main():
    head = git_text('rev-parse', 'HEAD')
    require(head.startswith('25c8255') and git_text('rev-parse', 'HEAD^') == PARENT
            and head == git_text('rev-parse', 'origin/main'), 'Unexpected repository baseline')
    require(git_text('status', '--porcelain', '--untracked-files=all') == f'?? {REL}',
            'Unexpected working tree state')
    require(not OUT.exists() and not OUT.with_suffix('.json.tmp').exists(), 'Output already exists')
    own_sha = sha((ROOT / REL).read_bytes())
    for path, digest in [(FIG, FIG_SHA), (TAB, TAB_SHA), (AUD, AUD_SHA)]:
        check(path, digest)
    f, fh = envelope(FIG); t, th = envelope(TAB); q, qh = envelope(AUD)
    require(fh == 'C106A949BEC019BB679781FC52578F2BD9353A764C1D2A70FBC84515E21A2B63'
            and f['table_manifest_payload_sha256'] == th and f['audit_payload_sha256'] == t['audit_payload_sha256'] == qh,
            'Broken publication provenance chain')
    require((q['revision'], t['revision'], f['revision']) == ('A5.8.5','A5.9.1','A5.9.2')
            and all(x['status']=='PASS' for x in (q,t,f)), 'Invalid stage status')
    require((q['num_runs'],q['num_samples'],q['normal_prediction_count'],q['statistical_groups_verified'],
             q['statistical_rows_verified'],q['synthetic_checks_passed']) == (6,86805,868050,18,318,10), 'Audit counts mismatch')
    require(all(x['training_performed'] is False and x['inference_performed'] is False
                and x['external_normalization_fitted'] is False for x in (q,t,f)), 'Unexpected computation')
    require(len(q['source_hashes']) == 25 and len(t['source_hashes']) == 27 and len(f['source_hashes']) == 35,
            'Unexpected source counts')
    require(t['source_hashes'] == {**q['source_hashes'], rel(AUD):AUD_SHA,
            'scripts/verify_external_statistics.py':f['source_hashes']['scripts/verify_external_statistics.py']}, 'Audit/table chain mismatch')
    tab_pins = {**t['source_hashes'], rel(TAB):TAB_SHA, 'scripts/build_external_tables.py':t['script_sha256'],
                **{rel(TAB.parent/name):digest for name,digest in t['outputs'].items()}}
    require(f['source_hashes'] == tab_pins and len(t['outputs']) == 6, 'Table/figure chain mismatch')
    pins = {**f['source_hashes'], rel(FIG):FIG_SHA, 'scripts/build_external_figures.py':f['script_sha256'],
            **{rel(FIG.parent/name):digest for name,digest in f['outputs'].items()}}
    require(len(f['outputs']) == 13 and len(pins) == 50, 'Consolidated inventory mismatch')
    for name,digest in sorted(pins.items()):
        check(ROOT/name,digest)
    require(set(git_text('diff','--name-only','HEAD^','HEAD').splitlines()) ==
            set(pins)-set(f['source_hashes']), 'Unexpected A5.9.2 commit contents')
    print('PASS: 50 working-tree and committed artifact fingerprints')
    from scripts import evaluate_external_campaign as e
    from scripts import verify_external_statistics as v
    p=e.load_protocol(); e.verify_protected(p)
    require(q['source_hashes']==v.PINNED and len(q['source_payload_hashes'])==17, 'Independent audit source mismatch')
    for name,digest in q['source_payload_hashes'].items():
        require(e.payload_hash(e.read_envelope(ROOT/name,committed=True))==digest, f'Source payload changed: {name}')
    runs=tuple(x['run'] for x in p['dataset']['runs'])
    require(runs==('0152','0153','0154','0155','0157','0158') and runs==tuple(v.RUNS), 'Run inventory mismatch')
    reports={run:e.read_envelope(e.result_path('full',run),committed=True) for run in runs}
    counts={run:reports[run]['num_samples'] for run in runs}
    require(counts=={x['run']:x['records'] for x in p['dataset']['runs']} and sum(counts.values())==86805
            and sum(x['normal_prediction_count'] for x in reports.values())==868050, 'Campaign count mismatch')
    analyses=[e.read_envelope(ROOT/name,committed=True) for name in v.REPORTS]
    ref=e.read_envelope(ROOT/v.REF,committed=True)
    require(v.selftest()==10, 'Independent selftest failed')
    groups=v.audit(reports,ref,analyses)
    require(groups==q['verified_groups'] and len(groups)==18 and sum(x['rows'] for x in groups)==318, 'Independent audit mismatch')
    pooled, variability, gains, shift=analyses
    # Record exact values rather than retyping rounded publication numbers.
    require(sum(x['missing']['wins'] for x in gains['all_run_seed_summary'])==54
            and sum(x['missing']['wins'] for x in gains['pooled_baseline_summary'])==9, 'Unexpected paired results')
    require(f['figure_rows']=={'01_pooled_architecture':4,'02_per_run_architecture':24,'03_pooled_paired_gains':12,'04_cross_campaign_shift':8}
            and t['table_rows']=={'pooled_architecture':4,'pooled_checkpoints':10,'pooled_gains':3}, 'Publication inventory mismatch')
    for name,digest in pins.items(): check(ROOT/name,digest)
    e.verify_protected(p)
    require(sha((ROOT/REL).read_bytes())==own_sha and git_text('rev-parse','HEAD')==head
            and git_text('rev-parse','origin/main')==head and git_text('status','--porcelain','--untracked-files=all')==f'?? {REL}', 'Repository changed during consolidation')
    payload=dict(schema='scaleformer_external_evidence_inventory_v1',revision='A5.10.1',status='PASS',
                 git_baseline=head,script_sha256=own_sha,source_hashes=pins,source_artifacts_verified=50,
                 protected_fingerprints_verified=79,source_payloads_verified=17,statistical_groups_verified=18,
                 statistical_rows_verified=318,verified_groups=groups,run_counts=counts,num_samples=86805,
                 normal_prediction_count=868050,reference_records=ref['num_samples'],
                 dataset=p['dataset']['name'],dataset_doi=p['dataset']['doi'],mask=p['mask'],
                 training_seeds=p['models']['training_seeds'],restrictions=p['restrictions'],
                 interpretation=p['analysis']['interpretation'],pooled_architecture=pooled['architecture_summary'],
                 per_run_architecture=variability['per_run_architecture'],pooled_gains=gains['pooled_baseline_summary'],
                 run_seed_gains=gains['all_run_seed_summary'],domain_shift=shift['pooled_architecture_shift'],
                 publication_table_rows=t['table_rows'],publication_figure_rows=f['figure_rows'],
                 audit_payload_sha256=qh,table_manifest_payload_sha256=th,figure_manifest_payload_sha256=fh,
                 visual_audit_note='Preview audit documented in A5.9.2 commit; small error bars partly obscured. Original manifest records generation-time state.',
                 training_performed=False,inference_performed=False,external_normalization_fitted=False,
                 raw_external_files_rehashed=False,scientific_claim_audit_completed=False)
    e.publish(OUT,payload)
    require(envelope(OUT)[0]==payload, 'Published inventory mismatch')
    require(set(git_text('status','--porcelain','--untracked-files=all').splitlines())=={f'?? {REL}',f'?? {rel(OUT)}'}, 'Unexpected final artifact inventory')
    print('PASS: 79 protected fingerprints; 17 source payloads; 318 statistical rows')
    print('PASS: 54/54 run-seed gains and 9/9 pooled gains (descriptive)')
    for row in gains['pooled_baseline_summary']:
        x=row['missing']; print(f"{row['baseline']:14s} gain={x['mean_gain_db']:.6f} dB | reduction={x['geometric_mean_linear_nmse_reduction_percent']:.6f}%")
    print('Inventory SHA-256:',sha(OUT.read_bytes()))
    print('Inventory payload SHA-256:',e.payload_hash(payload))
    print('A5.10.1 EVIDENCE CONSOLIDATION: PASSED')


if __name__=='__main__': main()
