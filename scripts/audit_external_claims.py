"""A5.10.2: scope and numerical support of candidate manuscript claims."""
from __future__ import annotations
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REL = 'scripts/audit_external_claims.py'
INV = 'results/revision_a5/closure/01_evidence_inventory.json'
CON = 'scripts/consolidate_external_evidence.py'
OUT = ROOT / 'results/revision_a5/closure/02_scientific_claim_audit.json'
INV_SHA = 'B7E212A05BD95CC09616D240EBBA0B548A4EF2CF22059C19D762701A5ED5847C'
CON_SHA = 'B85A04C954B06139619D58266B777C3EF73B1205978810A1739F0559B4F8F12C'
INV_PAYLOAD = 'E75EE45AB158FB3DF2A5C09CB3EF4CFC2D5BA9FD2F546A8BA754A21F831711BF'
PARENT = '25c82553b752ae41d963da41b07a2b7f3a219bd6'
METHODS = ('interpolation','cnn','transformer','scaleformer')
RUNS = ('0152','0153','0154','0155','0157','0158')


def require(ok, msg):
    if not ok: raise RuntimeError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def close(a,b):
    return math.isclose(a,b,rel_tol=0.,abs_tol=1e-9)


def index(rows,key,keys):
    result={r[key]:r for r in rows}
    require(len(rows)==len(result)==len(keys) and set(result)==set(keys),f'Invalid {key} inventory')
    return result


def audit(m,p):
    require(m['dataset']=='DICHASUS-015x' and tuple(m['run_counts'])==RUNS
            and sum(m['run_counts'].values())==m['num_samples']==86805
            and m['normal_prediction_count']==10*m['num_samples']==868050
            and m['reference_records']==5001, 'Dataset scope mismatch')
    require(m['run_counts']=={r['run']:r['records'] for r in p['dataset']['runs']}
            and m['mask']==p['mask'] and m['restrictions']==p['restrictions']
            and m['training_seeds']==p['models']['training_seeds']==[7,42,123], 'Protocol mismatch')
    mask=m['mask']; require(mask['pattern']=='random' and mask['base_seed']==42
            and mask['observed_subcarriers']==51 and close(mask['actual_density'],51/1024)
            and mask['sequence_restarts_each_run'] and mask['shared_across_methods_and_training_seeds']
            and mask['shared_across_antennas'] and not mask['additional_mask_seeds'], 'Mask scope mismatch')
    require(all(m['restrictions'][k] is False for k in ('training','fine_tuning','external_normalization_fitting','hyperparameter_tuning','checkpoint_selection','performance_based_exclusion')), 'External adaptation restriction mismatch')
    a=index(m['pooled_architecture'],'method',METHODS)
    g=index(m['pooled_gains'],'baseline',METHODS[:-1])
    w=index(m['run_seed_gains'],'baseline',METHODS[:-1])
    d=index(m['domain_shift'],'method',METHODS)
    sf=a['scaleformer']; tr=a['transformer']; runmeans={}
    for metric in ('missing','full'):
        mean=metric+'_mean_db'; sd=metric+'_sample_sd_db'
        require(all(math.isfinite(x[mean]) for x in a.values()), 'Nonfinite NMSE')
        require(sf[mean]<min(a[b][mean] for b in METHODS[:-1]), 'Pooled ranking failed')
        for b in METHODS[:-1]:
            x=g[b][metric]; y=w[b][metric]
            require((x['wins'],x['ties'],x['losses'],x['num_comparisons'])==(3,0,0,3) and x['min_gain_db']>0, 'Pooled wins mismatch')
            require((y['wins'],y['ties'],y['losses'],y['num_comparisons'])==(18,0,0,18) and y['min_gain_db']>0,'Run-seed wins mismatch')
            require(close(x['mean_gain_db'],a[b][mean]-sf[mean]) and close(x['geometric_mean_linear_nmse_reduction_percent'],100*(1-10**(-x['mean_gain_db']/10))), 'Gain identity mismatch')
        require(a['interpolation'][sd] is None and a['interpolation']['num_checkpoints']==1 and all(a[b]['num_checkpoints']==3 and a[b][sd]>=0 for b in METHODS[1:]),'Seed summary mismatch')
        for b in METHODS:
            z=d[b][metric]
            require(close(z['external']['mean_db'],a[b][mean]) and close(z['shift']['mean_db'],z['external']['mean_db']-z['in_domain']['mean_db']), 'Domain shift identity mismatch')
        require(all(d[b][metric]['shift']['mean_db']>0 for b in METHODS), 'Expected degradation mismatch')
        require(d['interpolation'][metric]['shift']['mean_db']<d['scaleformer'][metric]['shift']['mean_db']<min(d[b][metric]['shift']['mean_db'] for b in ('cnn','transformer')), 'Shift ranking mismatch')
        require(d['scaleformer'][metric]['in_domain']['mean_db']<min(d[b][metric]['in_domain']['mean_db'] for b in METHODS[:-1]),'Internal ranking mismatch')
        require(len(m['per_run_architecture'])==24,'Run row inventory mismatch')
        for run in RUNS:
            r=index([x for x in m['per_run_architecture'] if x['run']==run],'method',METHODS)
            require(all(x['num_samples']==m['run_counts'][run] for x in r.values()), 'Run count mismatch')
            require(r['scaleformer'][metric]['mean_db']<min(r[b][metric]['mean_db'] for b in METHODS[:-1]),'Run ranking failed')
            if metric=='missing': runmeans[run]=r['scaleformer'][metric]['mean_db']
    gain=g['transformer']['missing']; s=d['scaleformer']['missing']; t=d['transformer']['missing']
    scope='DICHASUS-015x, six runs, 86,805 records, frozen checkpoints, one random mask assignment (51/1,024 subcarriers), three training seeds for learned methods.'
    rows=[]
    def add(id,status,claim,evidence,qualification):
        rows.append(dict(id=id,status=status,claim=claim,evidence=evidence,qualification=qualification))
    add('C01','SUPPORTED',f"SCALE-Former achieved the lowest pooled missing-region NMSE among the four evaluated methods ({sf['missing_mean_db']:.4f} dB; seed SD {sf['missing_sample_sd_db']:.4f} dB).",['pooled_architecture'],scope)
    add('C02','SUPPORTED',f"The pooled missing-region NMSE gain over Transformer was {gain['mean_gain_db']:.4f} dB (seed SD {gain['sample_sd_gain_db']:.4f} dB).",['pooled_gains','pooled_architecture'],scope+' Gain is baseline minus SCALE-Former.')
    add('C03','SUPPORTED',f"The Transformer comparison corresponds to a {gain['geometric_mean_linear_nmse_reduction_percent']:.2f}% reduction in the geometric-mean linear NMSE ratio.",['pooled_gains'], 'Transform mean dB gain; not mean per-record percentage reduction.')
    add('C04','SUPPORTED','SCALE-Former had the lowest mean missing-region NMSE in each of the six evaluated external runs.',['per_run_architecture'],'Descriptive run-level means, not individual-record wins.')
    add('C05','SUPPORTED','SCALE-Former had positive missing-region gains in all 54 run-seed-baseline comparisons and all nine pooled seed-baseline comparisons.',['run_seed_gains','pooled_gains'],'Dependent comparisons; interpolation reused across seeds; not independent trials.')
    add('C06','SUPPORTED',f"Mean missing-region degradation was {s['shift']['mean_db']:.4f} dB for SCALE-Former and {t['shift']['mean_db']:.4f} dB for Transformer.",['domain_shift'],'External minus internal dB; different measurement populations. Interpolation had the smallest shift overall.')
    add('C07','CONDITIONALLY_SUPPORTED','SCALE-Former demonstrates zero-shot cross-campaign generalization.',['restrictions','mask','pooled_architecture','domain_shift'],scope+' No external training, fine-tuning or normalization fitting; do not claim universal robustness.')
    add('C08','CONDITIONALLY_SUPPORTED','SCALE-Former showed consistent performance across the three evaluated training seeds.',['pooled_architecture','run_seed_gains'],'Descriptive sample SD; not a confidence interval or proof of training stability for arbitrary seeds.')
    add('C09','CONDITIONALLY_SUPPORTED','SCALE-Former was less affected by the observed cross-campaign shift than the evaluated learned baselines.',['domain_shift'],'Only for these campaigns and protocol; not a causal mechanism or a comparison with every architecture.')
    add('C10','UNSUPPORTED','SCALE-Former is statistically significantly better at a stated p-value.',['interpretation','run_seed_gains'],'No valid inferential test established here; record and seed counts cannot be used as independent trials.')
    add('C11','UNSUPPORTED','SCALE-Former wins on every individual external measurement.',['run_seed_gains'],'Aggregated checkpoint/run gains do not establish per-record wins.')
    add('C12','UNSUPPORTED','SCALE-Former generalizes to all mask densities, antenna configurations, datasets and wireless environments.',['mask','run_counts'],'Only one external campaign and one external mask assignment were evaluated in A5.')
    add('C13','UNSUPPORTED','SCALE-Former has the smallest cross-campaign degradation among all evaluated methods.',['domain_shift'],'Contradicted by interpolation having a smaller degradation.')
    add('C14','UNSUPPORTED','SCALE-Former is state of the art across all published channel reconstruction methods.',['pooled_architecture'],'Only three specified baselines compared in this campaign.')
    add('C15','UNSUPPORTED','Line-of-sight status or a specific architecture component causally explains the external performance difference.',['interpretation','domain_shift'],'Cross-campaign comparison is descriptive; causal attribution requires separate controlled evidence.')
    require(len(rows)==15 and len({x['id'] for x in rows})==15,'Claim inventory mismatch')
    for row in rows: require(all(k in m for k in row['evidence']),'Missing claim evidence')
    return rows,runmeans


def main():
    require(sha(ROOT/CON)==CON_SHA and sha(ROOT/INV)==INV_SHA,'Changed consolidation artifact')
    from scripts import consolidate_external_evidence as c
    head=c.git_text('rev-parse','HEAD')
    require(head.startswith('dfc086a') and c.git_text('rev-parse','HEAD^')==PARENT and head==c.git_text('rev-parse','origin/main'),'A5.10.1 closure required')
    require(set(c.git_text('diff','--name-only','HEAD^','HEAD').splitlines())=={CON,INV},'Unexpected closure contents')
    require(c.git_text('status','--porcelain','--untracked-files=all')==f'?? {REL}','Unexpected working tree')
    require(not OUT.exists() and not OUT.with_suffix('.json.tmp').exists(),'Claim audit already exists')
    own_sha=sha(ROOT/REL)
    m,digest=c.envelope(ROOT/INV)
    require(digest==INV_PAYLOAD and m['revision']=='A5.10.1' and m['status']=='PASS' and m['scientific_claim_audit_completed'] is False,'Inventory identity mismatch')
    require((m['source_artifacts_verified'],m['protected_fingerprints_verified'],m['source_payloads_verified'],m['statistical_groups_verified'],m['statistical_rows_verified'])==(50,79,17,18,318),'Incomplete evidence inventory')
    require(m['script_sha256']==CON_SHA and len(m['source_hashes'])==50,'Inventory source mismatch')
    pins={**m['source_hashes'],INV:INV_SHA,CON:CON_SHA}
    require(len(pins)==52,'Unexpected source count')
    for name,h in sorted(pins.items()): c.check(ROOT/name,h)
    print('PASS: 52 working-tree and committed artifact fingerprints')
    from scripts import evaluate_external_campaign as e
    p=e.load_protocol(); e.verify_protected(p)
    claims,runmeans=audit(m,p)
    totals=dict(Counter(x['status'] for x in claims))
    require(totals=={'SUPPORTED':6,'CONDITIONALLY_SUPPORTED':3,'UNSUPPORTED':6},'Claim classification inventory mismatch')
    for name,h in pins.items(): c.check(ROOT/name,h)
    e.verify_protected(p)
    require(sha(ROOT/REL)==own_sha and c.git_text('rev-parse','HEAD')==head and c.git_text('rev-parse','origin/main')==head and c.git_text('status','--porcelain','--untracked-files=all')==f'?? {REL}','Repository changed during audit')
    payload=dict(schema='scaleformer_external_scientific_claim_audit_v1',revision='A5.10.2',status='PASS',git_baseline=head,script_sha256=own_sha,evidence_inventory_payload_sha256=digest,source_hashes=pins,source_artifacts_verified=52,protected_fingerprints_verified=79,statistical_rows_previously_verified=318,claims=claims,claim_counts=totals,num_claims=len(claims),scaleformer_run_missing_mean_db=runmeans,interpretation=m['interpretation'],audit_scope='Candidate A5 external-result claims only; not a review of every sentence in the existing manuscript.',training_performed=False,inference_performed=False,external_normalization_fitted=False,raw_external_files_rehashed=False,scientific_claim_audit_completed=True,limitations_assessment_completed=False)
    e.publish(OUT,payload)
    require(c.envelope(OUT)[0]==payload,'Published audit mismatch')
    require(set(c.git_text('status','--porcelain','--untracked-files=all').splitlines())=={f'?? {REL}',f'?? {c.rel(OUT)}'},'Final artifact inventory mismatch')
    for x in claims: print(f"{x['id']} | {x['status']} | {x['claim']}")
    print('Claim counts:',totals)
    print('Report SHA-256:',sha(OUT))
    print('Report payload SHA-256:',e.payload_hash(payload))
    print('A5.10.2 SCIENTIFIC CLAIM AUDIT: PASSED')


if __name__=='__main__': main()
