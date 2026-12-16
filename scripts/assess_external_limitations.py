"""A5.10.3: evidence-linked limitations of the external campaign, CPU only."""
from __future__ import annotations
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REL = 'scripts/assess_external_limitations.py'
CLAIM = 'results/revision_a5/closure/02_scientific_claim_audit.json'
AUDITOR = 'scripts/audit_external_claims.py'
OUT = ROOT / 'results/revision_a5/closure/03_scientific_limitations.json'
CLAIM_SHA = 'A7C7C16E746EC8D822CCCEE694F3203D6D527D0A1525D6266E1B649DB77A14B1'
AUDITOR_SHA = '6C7DC2B870FF78E8E66D805E9667ECB8EED8B0B045AF0FA72D9E175086D3D3DC'
CLAIM_PAYLOAD = '92626A6E8102912EEB1D863496117160DD93A9CAF34FFE84273127EB0D30B4A0'
PARENT = 'dfc086a1df4ccb471680e96796f77f4268ad7ed4'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def assess(m, q, p):
    claims = {r['id']: r for r in q['claims']}
    require(len(q['claims']) == len(claims) == 15 and set(claims) == {f'C{i:02d}' for i in range(1,16)}, 'Claim inventory mismatch')
    require(q['claim_counts'] == {'SUPPORTED':6,'CONDITIONALLY_SUPPORTED':3,'UNSUPPORTED':6}, 'Claim counts mismatch')
    require(all(claims[f'C{i:02d}']['status'] == ('SUPPORTED' if i <= 6 else 'CONDITIONALLY_SUPPORTED' if i <= 9 else 'UNSUPPORTED') for i in range(1,16)), 'Claim labels mismatch')
    require(m['dataset'] == 'DICHASUS-015x' and len(m['run_counts']) == 6 and sum(m['run_counts'].values()) == m['num_samples'] == 86805 and m['reference_records'] == 5001, 'Campaign scope mismatch')
    require(m['mask'] == p['mask'] and m['training_seeds'] == [7,42,123] and m['restrictions'] == p['restrictions'], 'Protocol mismatch')
    mask = m['mask']
    require(mask['pattern'] == 'random' and mask['observed_subcarriers'] == 51 and mask['base_seed'] == 42 and not mask['additional_mask_seeds'] and mask['sequence_restarts_each_run'] and mask['shared_across_antennas'] and mask['shared_across_methods_and_training_seeds'], 'Mask scope mismatch')
    require(p['dataset']['num_antennas'] == 32 and p['dataset']['num_subcarriers'] == 1024 and p['dataset']['selection'] == 'all six published runs; no exclusions', 'Dataset configuration mismatch')
    require(p['models']['methods'] == ['interpolation','cnn','transformer','scaleformer'] and len(p['models']['checkpoints']) == 9, 'Model scope mismatch')
    require(all(m['restrictions'][k] is False for k in ('training','fine_tuning','external_normalization_fitting','hyperparameter_tuning','checkpoint_selection','performance_based_exclusion')), 'Adaptation restrictions changed')
    require(q['interpretation'] == m['interpretation'] == p['analysis']['interpretation'], 'Interpretation mismatch')
    require(all(q[k] is False and m[k] is False for k in ('training_performed','inference_performed','external_normalization_fitted','raw_external_files_rehashed')), 'Audit computation scope changed')
    rows = []
    def add(id, topic, evidence, ids, disclosure, future):
        require(all(k in m for k in evidence) and all(k in claims for k in ids), 'Invalid evidence link')
        rows.append(dict(id=id,topic=topic,inventory_fields=evidence,claim_ids=ids,disclosure_required=True,manuscript_disclosure=disclosure,future_extension=future))
    add('L01','External campaign coverage',['dataset','run_counts','reference_records'],['C04','C07','C12'],
        'A5 evaluates all six published DICHASUS-015x runs (86,805 records) against one reproduced DICHASUS-0057 reference (5,001 records); this is one external campaign, not evidence of universal generalization.',
        'Evaluate additional independently collected campaigns, environments and measurement systems.')
    add('L02','Observation and mask diversity',['mask'],['C01','C07','C12'],
        'External tests use one frozen random mask assignment with 51 of 1,024 subcarriers observed (4.98%); masks vary by run-local record index, are shared across antennas and methods, and the sequence restarts each run. A5 does not test additional external mask seeds, densities or structured patterns.',
        'Evaluate multiple predeclared external mask seeds, pilot patterns and observation densities.')
    add('L03','Hardware and task scope',['dataset','mask'],['C07','C12'],
        'The tested data use 32 antennas and 1,024 subcarriers. Reconstruction NMSE under simulated subcarrier masking does not establish performance for arbitrary array sizes, physical pilot acquisition or downstream link-level metrics.',
        'Test other array sizes, acquisition schemes and downstream communication metrics.')
    add('L04','Dependence and inferential uncertainty',['training_seeds','run_seed_gains','pooled_gains','interpretation'],['C05','C08','C10'],
        'Three training seeds are evaluated. Sample SD is descriptive; 54 run-seed-baseline comparisons and nine pooled comparisons share runs, checkpoints and masks, and deterministic interpolation is reused. Neither these counts nor the 86,805 records justify independent-trial p-values or confidence intervals.',
        'Predefine a dependence-aware inferential design with additional independent measurement campaigns and training replications.')
    add('L05','Aggregation and individual records',['pooled_architecture','pooled_gains','run_seed_gains','per_run_architecture'],['C02','C03','C04','C11'],
        'Pooled NMSE is formed from summed error and reference energies before dB conversion per checkpoint, then summarized across seeds. The reduction is a transformed mean dB gain, not an arithmetic mean of per-record reductions. Aggregate wins do not establish individual-record wins.',
        'Report predeclared record-level error distributions and failure cases in a separate analysis.')
    add('L06','Baseline coverage and adaptation',['pooled_architecture','restrictions'],['C01','C07','C14'],
        'Comparisons are restricted to interpolation, CNN and full-attention Transformer under the frozen protocol. No external training, fine-tuning, normalization fitting, hyperparameter tuning or checkpoint selection was allowed. A5 does not establish superiority over all published methods or adapted baselines.',
        'Benchmark additional relevant methods and separately evaluate adaptation under a leakage-controlled protocol.')
    add('L07','Domain shift and causal interpretation',['domain_shift','interpretation'],['C06','C09','C13','C15'],
        'Internal and external scores refer to different measurement populations, not matched records. SCALE-Former has smaller mean degradation than the evaluated learned baselines, but interpolation has the smallest degradation overall. No causal attribution to LoS or individual architecture components is established by A5.',
        'Use controlled measurements and component-level interventions to investigate mechanisms of domain shift.')
    add('L08','Reproducibility and verification scope',['source_artifacts_verified','protected_fingerprints_verified','statistical_rows_verified','raw_external_files_rehashed','inference_performed','visual_audit_note'],['C01','C05','C07'],
        'Closure verifies saved artifacts and independently reproduces statistical arithmetic from stored aggregate evidence; it does not repeat inference or rehash raw external files. Frozen runtime, checkpoint and mask provenance must accompany results. Visual audit used resized previews; small SD bars can be partly obscured by markers.',
        'Perform independent end-to-end replication from raw data and verify original vector figure readability at final journal-column size.')
    require(len(rows)==8 and len({x['id'] for x in rows})==8, 'Limitations inventory mismatch')
    require(set().union(*(set(x['claim_ids']) for x in rows))==set(claims), 'Incomplete claim coverage')
    return rows


def main():
    require(sha(ROOT/CLAIM)==CLAIM_SHA and sha(ROOT/AUDITOR)==AUDITOR_SHA, 'Claim closure artifact changed')
    from scripts import consolidate_external_evidence as c
    from scripts import audit_external_claims as a
    head = c.git_text('rev-parse','HEAD')
    require(head.startswith('7d7f46b') and c.git_text('rev-parse','HEAD^')==PARENT and head==c.git_text('rev-parse','origin/main'), 'A5.10.2 closure required')
    require(set(c.git_text('diff','--name-only','HEAD^','HEAD').splitlines())=={CLAIM,AUDITOR}, 'Unexpected closure commit')
    require(c.git_text('status','--porcelain','--untracked-files=all')==f'?? {REL}', 'Unexpected working tree')
    require(not OUT.exists() and not OUT.with_suffix('.json.tmp').exists(), 'Limitations output already exists')
    own = sha(ROOT/REL)
    c.check(ROOT/CLAIM,CLAIM_SHA); c.check(ROOT/AUDITOR,AUDITOR_SHA)
    q,qh = c.envelope(ROOT/CLAIM)
    require(qh==CLAIM_PAYLOAD and q['revision']=='A5.10.2' and q['status']=='PASS' and q['script_sha256']==AUDITOR_SHA and q['scientific_claim_audit_completed'] is True and q['limitations_assessment_completed'] is False, 'Claim audit identity mismatch')
    c.check(ROOT/a.INV,a.INV_SHA); c.check(ROOT/a.CON,a.CON_SHA)
    m,mh = c.envelope(ROOT/a.INV)
    require(mh==a.INV_PAYLOAD==q['evidence_inventory_payload_sha256'] and m['revision']=='A5.10.1' and m['status']=='PASS', 'Inventory identity mismatch')
    require(q['source_hashes']=={**m['source_hashes'],a.INV:a.INV_SHA,a.CON:a.CON_SHA} and len(q['source_hashes'])==52, 'Source chain mismatch')
    pins = {**q['source_hashes'],CLAIM:CLAIM_SHA,AUDITOR:AUDITOR_SHA}
    require(len(pins)==54, 'Unexpected source count')
    for name,digest in sorted(pins.items()): c.check(ROOT/name,digest)
    print('PASS: 54 working-tree and committed artifact fingerprints')
    from scripts import evaluate_external_campaign as e
    p=e.load_protocol(); e.verify_protected(p)
    claims,runmeans=a.audit(m,p)
    require(claims==q['claims'] and runmeans==q['scaleformer_run_missing_mean_db'], 'Claim reproduction mismatch')
    require((m['source_artifacts_verified'],m['protected_fingerprints_verified'],m['statistical_rows_verified'])==(50,79,318) and (q['source_artifacts_verified'],q['protected_fingerprints_verified'],q['statistical_rows_previously_verified'])==(52,79,318),'Evidence counts mismatch')
    rows=assess(m,q,p)
    for name,digest in pins.items(): c.check(ROOT/name,digest)
    e.verify_protected(p)
    require(sha(ROOT/REL)==own and c.git_text('rev-parse','HEAD')==head and c.git_text('rev-parse','origin/main')==head and c.git_text('status','--porcelain','--untracked-files=all')==f'?? {REL}', 'Repository changed during assessment')
    payload=dict(schema='scaleformer_external_scientific_limitations_v1',revision='A5.10.3',status='PASS',git_baseline=head,script_sha256=own,claim_audit_payload_sha256=qh,evidence_inventory_payload_sha256=mh,source_hashes=pins,source_artifacts_verified=54,protected_fingerprints_verified=79,statistical_rows_previously_verified=318,num_claims=15,claim_counts=q['claim_counts'],num_limitations=len(rows),limitations=rows,interpretation=m['interpretation'],scientific_claim_audit_completed=True,limitations_assessment_completed=True,final_revision_closure_completed=False,training_performed=False,inference_performed=False,external_normalization_fitted=False,raw_external_files_rehashed=False)
    e.publish(OUT,payload)
    require(c.envelope(OUT)[0]==payload,'Published assessment mismatch')
    require(set(c.git_text('status','--porcelain','--untracked-files=all').splitlines())=={f'?? {REL}',f'?? {c.rel(OUT)}'},'Unexpected final artifact inventory')
    for row in rows: print(f"{row['id']} | {row['topic']} | claims: {', '.join(row['claim_ids'])}")
    print('PASS: 8 limitations, all 15 claims covered')
    print('Report SHA-256:',sha(OUT))
    print('Report payload SHA-256:',e.payload_hash(payload))
    print('A5.10.3 SCIENTIFIC LIMITATIONS ASSESSMENT: PASSED')


if __name__=='__main__': main()
