"""A5.10.4: final evidence closure; no training, inference or raw-data reread."""
from __future__ import annotations
import hashlib
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
REL = 'scripts/finalize_external_revision.py'
LIMIT = 'results/revision_a5/closure/03_scientific_limitations.json'
ASSESS = 'scripts/assess_external_limitations.py'
OUT = ROOT / 'results/revision_a5/closure/04_final_revision_closure.json'
LIMIT_SHA = 'E65A96E791E236ACC626CE719454E0CC09371FC895609744D54FAE429847619B'
ASSESS_SHA = 'D6B46C22C2E2A2CBE39ABDF604E99E2A716678C2134D47741BCCDFD345DFCB51'
LIMIT_PAYLOAD = 'A2EB922F70B9BCBBA67311AF1D8646781ECB511666B0A6EF6B3A2FDD32DB2ED6'
PARENT = '7d7f46bfa3cded1490921ad14cb935b492f8bb16'
PINNED_IMPORTS = {
    ASSESS: ASSESS_SHA,
    'scripts/consolidate_external_evidence.py': 'B85A04C954B06139619D58266B777C3EF73B1205978810A1739F0559B4F8F12C',
    'scripts/audit_external_claims.py': '6C7DC2B870FF78E8E66D805E9667ECB8EED8B0B045AF0FA72D9E175086D3D3DC',
    'scripts/evaluate_external_campaign.py': '59ED45A4586F864BFB3D0341CDFA25DA5CD6425F1745E3B018EFDD6DF5C14F25',
    'scripts/verify_external_statistics.py': 'BB04A91EA05D21F3BDE746C322A14EFB67D3219F8EEFC9EEACC5AF5F7DB5F1DB',
}
FLAGS = ('training_performed','inference_performed','external_normalization_fitted','raw_external_files_rehashed')
ORIGINAL = ('src/data/dichasus.py','src/data/masking.py','src/models/','src/metrics/',
            'scripts/evaluate_multimask.py','results/csv/training_normalization.json',
            'results/revision_a2/','results/paper/')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def verify_evidence():
    for path,digest in {**PINNED_IMPORTS,LIMIT:LIMIT_SHA}.items():
        require(sha(ROOT/path)==digest, f'Pinned input changed: {path}')
    from scripts import consolidate_external_evidence as c
    from scripts import audit_external_claims as a
    from scripts import assess_external_limitations as l
    c.check(ROOT/LIMIT,LIMIT_SHA)
    for path,digest in PINNED_IMPORTS.items(): c.check(ROOT/path,digest)
    r,rh=c.envelope(ROOT/LIMIT)
    require(rh==LIMIT_PAYLOAD and r['revision']=='A5.10.3' and r['status']=='PASS'
            and r['git_baseline']==PARENT and r['script_sha256']==ASSESS_SHA
            and r['final_revision_closure_completed'] is False, 'Invalid limitations identity')
    c.check(ROOT/l.CLAIM,l.CLAIM_SHA); c.check(ROOT/l.AUDITOR,l.AUDITOR_SHA)
    c.check(ROOT/a.INV,a.INV_SHA); c.check(ROOT/a.CON,a.CON_SHA)
    q,qh=c.envelope(ROOT/l.CLAIM); m,mh=c.envelope(ROOT/a.INV)
    require(qh==l.CLAIM_PAYLOAD==r['claim_audit_payload_sha256']
            and mh==a.INV_PAYLOAD==q['evidence_inventory_payload_sha256']==r['evidence_inventory_payload_sha256'], 'Closure payload chain mismatch')
    require((m['revision'],q['revision'])==('A5.10.1','A5.10.2') and m['status']==q['status']=='PASS', 'Invalid prior closure')
    require(q['source_hashes']=={**m['source_hashes'],a.INV:a.INV_SHA,a.CON:a.CON_SHA}
            and r['source_hashes']=={**q['source_hashes'],l.CLAIM:l.CLAIM_SHA,l.AUDITOR:l.AUDITOR_SHA}, 'Closure source chain mismatch')
    require((len(m['source_hashes']),len(q['source_hashes']),len(r['source_hashes']))==(50,52,54), 'Prior source count mismatch')
    pins={**r['source_hashes'],LIMIT:LIMIT_SHA,ASSESS:ASSESS_SHA}
    require(len(pins)==56, 'Final source inventory mismatch')
    for path,digest in sorted(pins.items()): c.check(ROOT/path,digest)
    print('PASS: 56 working-tree and committed artifact fingerprints')
    f,fh=c.envelope(c.FIG); t,th=c.envelope(c.TAB); u,uh=c.envelope(c.AUD)
    require((f['revision'],t['revision'],u['revision'])==('A5.9.2','A5.9.1','A5.8.5')
            and all(x['status']=='PASS' for x in (f,t,u)), 'Publication or audit stage mismatch')
    require(fh==m['figure_manifest_payload_sha256'] and th==m['table_manifest_payload_sha256']==f['table_manifest_payload_sha256']
            and uh==m['audit_payload_sha256']==t['audit_payload_sha256']==f['audit_payload_sha256'], 'Publication payload chain mismatch')
    require(t['source_hashes']=={**u['source_hashes'],c.rel(c.AUD):c.AUD_SHA,
            'scripts/verify_external_statistics.py':PINNED_IMPORTS['scripts/verify_external_statistics.py']}, 'Audit/table provenance mismatch')
    require(f['source_hashes']=={**t['source_hashes'],c.rel(c.TAB):c.TAB_SHA,
            'scripts/build_external_tables.py':t['script_sha256'],
            **{c.rel(c.TAB.parent/name):h for name,h in t['outputs'].items()}}, 'Table/figure provenance mismatch')
    require(m['source_hashes']=={**f['source_hashes'],c.rel(c.FIG):c.FIG_SHA,
            'scripts/build_external_figures.py':f['script_sha256'],
            **{c.rel(c.FIG.parent/name):h for name,h in f['outputs'].items()}}, 'Figure/inventory provenance mismatch')
    require(t['table_rows']==m['publication_table_rows']=={'pooled_architecture':4,'pooled_checkpoints':10,'pooled_gains':3}
            and f['figure_rows']==m['publication_figure_rows']=={'01_pooled_architecture':4,'02_per_run_architecture':24,'03_pooled_paired_gains':12,'04_cross_campaign_shift':8}, 'Publication row mismatch')
    require(len(t['outputs'])==6 and len(f['outputs'])==13, 'Publication output count mismatch')
    require(all(x[k] is False for x in (m,q,r,u,t,f) for k in FLAGS), 'Unexpected computation scope')
    from scripts import evaluate_external_campaign as e
    from scripts import verify_external_statistics as v
    p=e.load_protocol(); e.verify_protected(p)
    require(u['source_hashes']==v.PINNED and len(u['source_payload_hashes'])==17, 'Independent audit source mismatch')
    for path,digest in u['source_payload_hashes'].items():
        require(e.payload_hash(e.read_envelope(ROOT/path,committed=True))==digest, f'Invalid source payload: {path}')
    reports={run:e.read_envelope(e.result_path('full',run),committed=True) for run in v.RUNS}
    reference=e.read_envelope(ROOT/v.REF,committed=True)
    analyses=[e.read_envelope(ROOT/name,committed=True) for name in v.REPORTS]
    require(v.selftest()==10, 'Independent synthetic checks failed')
    groups=v.audit(reports,reference,analyses)
    require(groups==u['verified_groups']==m['verified_groups'] and len(groups)==18 and sum(x['rows'] for x in groups)==318, 'Statistical reproduction mismatch')
    pooled,variability,gains,shift=analyses
    require(m['pooled_architecture']==pooled['architecture_summary'] and m['per_run_architecture']==variability['per_run_architecture']
            and m['pooled_gains']==gains['pooled_baseline_summary'] and m['run_seed_gains']==gains['all_run_seed_summary']
            and m['domain_shift']==shift['pooled_architecture_shift'], 'Consolidated numerical evidence mismatch')
    counts={run:x['num_samples'] for run,x in reports.items()}
    require(counts==m['run_counts']=={x['run']:x['records'] for x in p['dataset']['runs']} and len(counts)==6
            and sum(counts.values())==m['num_samples']==86805
            and sum(x['normal_prediction_count'] for x in reports.values())==m['normal_prediction_count']==868050
            and reference['num_samples']==m['reference_records']==5001, 'Campaign inventory mismatch')
    require(m['mask']==p['mask'] and m['training_seeds']==p['models']['training_seeds'] and m['restrictions']==p['restrictions'], 'Protocol mismatch')
    claims,means=a.audit(m,p); limitations=l.assess(m,q,p)
    require(claims==q['claims'] and means==q['scaleformer_run_missing_mean_db'] and limitations==r['limitations'], 'Claims or limitations reproduction mismatch')
    totals=dict(Counter(x['status'] for x in claims))
    require(len(claims)==15 and len(limitations)==8 and totals==q['claim_counts']==r['claim_counts']=={'SUPPORTED':6,'CONDITIONALLY_SUPPORTED':3,'UNSUPPORTED':6}, 'Claim classification mismatch')
    require(set().union(*(set(x['claim_ids']) for x in limitations))=={x['id'] for x in claims}
            and all(x['disclosure_required'] and x['manuscript_disclosure'] and x['future_extension'] for x in limitations), 'Incomplete limitation coverage')
    require(r['interpretation']==q['interpretation']==m['interpretation']==p['analysis']['interpretation'], 'Interpretation mismatch')
    require(r['scientific_claim_audit_completed'] is True and r['limitations_assessment_completed'] is True, 'Previous stages incomplete')
    require(not c.git_text('diff','--name-only','d1f5884','--',*ORIGINAL), 'Original experiment changed')
    for path,digest in pins.items(): c.check(ROOT/path,digest)
    e.verify_protected(p)
    print('PASS: 17 source payloads, 18 statistical groups, 318 independently reproduced rows')
    print('PASS: 15 claims, eight limitations, complete publication provenance')
    return dict(source_hashes=pins,source_artifacts_verified=len(pins),protected_fingerprints_verified=79,
                source_payloads_verified=17,statistical_groups_verified=18,statistical_rows_verified=318,
                verified_groups=groups,num_runs=len(counts),run_counts=counts,num_samples=m['num_samples'],
                normal_prediction_count=m['normal_prediction_count'],reference_records=m['reference_records'],
                dataset=m['dataset'],dataset_doi=m['dataset_doi'],mask=m['mask'],training_seeds=m['training_seeds'],
                restrictions=m['restrictions'],num_frozen_learned_checkpoints=len(p['models']['checkpoints']),
                num_antennas=p['dataset']['num_antennas'],num_subcarriers=p['dataset']['num_subcarriers'],
                pooled_architecture=m['pooled_architecture'],per_run_architecture=m['per_run_architecture'],
                pooled_gains=m['pooled_gains'],run_seed_gains=m['run_seed_gains'],domain_shift=m['domain_shift'],
                publication_table_rows=t['table_rows'],publication_figure_rows=f['figure_rows'],
                audit_payload_sha256=uh,table_manifest_payload_sha256=th,figure_manifest_payload_sha256=fh,
                evidence_inventory_payload_sha256=mh,claim_audit_payload_sha256=qh,limitations_payload_sha256=rh,
                num_claims=len(claims),claims=claims,claim_counts=totals,num_limitations=len(limitations),limitations=limitations,
                interpretation=m['interpretation'],visual_audit_note=m['visual_audit_note'],
                scientific_claim_audit_completed=True,limitations_assessment_completed=True,
                final_revision_evidence_verification_completed=True,
                manuscript_integration_completed=False,submission_readiness_verified=False,
                verification_scope='Independent arithmetic from stored aggregate evidence, not fresh inference or independent end-to-end replication.',
                manuscript_integration_requirements=[
                    'Integrate the frozen external evaluation protocol and verified results with clear metric definitions.',
                    'Use only supported claims or conditional claims with their qualifications; disclose all eight limitations.',
                    'Check the full manuscript against original and revision evidence, including tables, captions and references.',
                    'Inspect original vector figures at final journal-column size and address small SD marker occlusion if necessary.',
                    'Verify target journal requirements before submission.'
                ],**{k:False for k in FLAGS})


def main():
    # The local repository is authoritative; all writes follow successful verification.
    import subprocess
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=ROOT,encoding='utf-8').strip()
    head=git('rev-parse','HEAD'); own=sha(ROOT/REL)
    require(head.startswith('9166d4d') and git('rev-parse','HEAD^')==PARENT and head==git('rev-parse','origin/main'), 'Expected synchronized A5.10.3 closure')
    require(set(git('diff','--name-only','HEAD^','HEAD').splitlines())=={LIMIT,ASSESS}, 'Unexpected prior commit contents')
    require(git('status','--porcelain','--untracked-files=all')==f'?? {REL}', 'Unexpected working tree state')
    require(not OUT.exists() and not OUT.with_suffix('.json.tmp').exists(), 'Closure report already exists')
    data=verify_evidence()
    require(sha(ROOT/REL)==own and git('rev-parse','HEAD')==head and git('rev-parse','origin/main')==head
            and git('status','--porcelain','--untracked-files=all')==f'?? {REL}', 'Repository changed during verification')
    from scripts import evaluate_external_campaign as e
    from scripts import consolidate_external_evidence as c
    payload=dict(schema='scaleformer_external_final_revision_closure_v1',revision='A5.10.4',status='PASS',git_baseline=head,script_sha256=own,**data)
    e.publish(OUT,payload)
    require(c.envelope(OUT)[0]==payload,'Published closure payload mismatch')
    require(set(git('status','--porcelain','--untracked-files=all').splitlines())=={f'?? {REL}',f'?? {c.rel(OUT)}'}, 'Unexpected final artifact inventory')
    print('PASS: Original experiment and previously committed evidence preserved')
    print('Claim counts:',payload['claim_counts'])
    print('Closure report SHA-256:',sha(OUT))
    print('Closure payload SHA-256:',e.payload_hash(payload))
    print('A5.10.4 FINAL EVIDENCE VERIFICATION: PASSED (Git closure pending)')

if __name__=='__main__': main()
