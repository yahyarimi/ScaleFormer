"""A5.8.4: descriptive cross-campaign domain shift, no inference or training."""
from __future__ import annotations
import hashlib
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = "4a1fc59e8ebd245a33ffebcbe26d2a31b3954510"
PREVIOUS_SCRIPT = "scripts/analyze_external_paired_gains.py"
PREVIOUS_REPORT = "results/revision_a5/analysis/03_paired_gains.json"
PREVIOUS_SCRIPT_SHA = "3940C9F2E6AA33F826AC1897700117D70659DD031D999B838DDD025CE1874237"
PREVIOUS_REPORT_SHA = "D51BDBF77ACEA60B8F7EA999D33576BD2A5D1E6D022ECCE97EC38345E6FF4C9A"
PREVIOUS_PAYLOAD_SHA = "4A0314250ED506043CD3488D3D20986F886FF6105F4D16C590D3BE7BC314F98F"
REFERENCE_SHA = "BA9741873EEDCC9C794D64C117D5DED720C7D73E659829993ED3864DE3A4705C"
REFERENCE_PAYLOAD_SHA = "E1624D3E13BAA4B3B7E6C447EF0C6435CDA6283BB1A7ABF80CE083B9DA921A48"
SCRIPTS = {
    "scripts/evaluate_external_campaign.py": "59ED45A4586F864BFB3D0341CDFA25DA5CD6425F1745E3B018EFDD6DF5C14F25",
    "scripts/analyze_external_pooled.py": "1C1AFEA4EA0460526EBB2308D0B39A8E5E694613940E15D9CD55163FC695DD41",
    "scripts/analyze_external_run_variability.py": "5B7980CDF833EE5B3715A46BA597BBAA8D92E23E4433B96E6AB20BACA4374907",
    PREVIOUS_SCRIPT: PREVIOUS_SCRIPT_SHA,
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def shift(in_domain, external):
    require(math.isfinite(in_domain) and math.isfinite(external), "Nonfinite NMSE")
    delta = external - in_domain
    require(math.isfinite(delta), "Nonfinite shift")
    return delta


def increase(db):
    return 100.0 * math.expm1(db * math.log(10.0) / 10.0)


def describe(values):
    values = tuple(values)
    require(values and all(math.isfinite(x) for x in values), "Invalid shift group")
    return dict(mean_db=st.mean(values), sample_sd_db=st.stdev(values) if len(values)>1 else None,
                min_db=min(values), max_db=max(values))


def compare_rows(reference_rows, external_rows, e):
    e.validate_rows(reference_rows, "full")
    e.validate_rows(external_rows, "full")
    ref = {(r['method'], r['training_seed']): r for r in reference_rows}
    ext = {(r['method'], r['training_seed']): r for r in external_rows}
    output = []
    for method, seed in e.KEYS:
        row = dict(method=method, training_seed=seed)
        for metric in e.METRICS:
            x = ref[method, seed][metric+'_nmse_db']
            y = ext[method, seed][metric+'_nmse_db']
            d = shift(x,y)
            row[metric] = dict(in_domain_nmse_db=x, external_nmse_db=y, shift_db=d,
                               linear_nmse_change_percent=increase(d))
        output.append(row)
    return output


def summarize(rows,e):
    result=[]
    for method in e.METHODS:
        group=[r for r in rows if r['method']==method]
        require(len(group)==(1 if method=='interpolation' else 3), 'Seed group mismatch')
        row=dict(method=method,num_configurations=len(group))
        for metric in e.METRICS:
            x=[r[metric]['in_domain_nmse_db'] for r in group]
            y=[r[metric]['external_nmse_db'] for r in group]
            d=[r[metric]['shift_db'] for r in group]
            m=describe(d)
            require(math.isclose(m['mean_db'],st.mean(y)-st.mean(x),abs_tol=1e-10,rel_tol=0),'Shift identity failed')
            row[metric]=dict(in_domain=describe(x),external=describe(y),shift=m,
                             geometric_mean_linear_nmse_change_percent=increase(m['mean_db']),
                             deteriorations=sum(z>0 for z in d),ties=sum(z==0 for z in d),improvements=sum(z<0 for z in d))
        result.append(row)
    return result


def analyze(reference,reports,pooled_rows,e):
    require((reference['status'],reference['run'],reference['split'],reference['mode'],reference['base_seed'],reference['num_samples'],reference['observed_subcarriers'])==('PASS','0057','test','reproduce',42,5001,51),'Reference identity mismatch')
    require(tuple(reports)==e.RUNS,'Incomplete or unordered campaign')
    pooled=compare_rows(reference['rows'],pooled_rows,e)
    pooled_summary=summarize(pooled,e)
    per_run=[]; per_run_summary=[]
    for run,q in reports.items():
        require(q['num_samples']==e.COUNTS[e.RUNS.index(run)],'Wrong run count')
        r=compare_rows(reference['rows'],q['rows'],e)
        per_run.extend(dict(run=run,num_samples=q['num_samples'],**x) for x in r)
        per_run_summary.extend(dict(run=run,num_samples=q['num_samples'],**x) for x in summarize(r,e))
    # Compare baseline advantage on the reference and on the pooled external set.
    idx={(r['method'],r['training_seed']):r for r in pooled}
    gain_change=[]
    for b in ('interpolation','cnn','transformer'):
        for seed in e.SEEDS:
            x=idx[b,None if b=='interpolation' else seed]; y=idx['scaleformer',seed]
            row=dict(baseline=b,scaleformer_seed=seed)
            for m in e.METRICS:
                old=x[m]['in_domain_nmse_db']-y[m]['in_domain_nmse_db']
                new=x[m]['external_nmse_db']-y[m]['external_nmse_db']
                change=new-old
                require(math.isclose(change,x[m]['shift_db']-y[m]['shift_db'],abs_tol=1e-10,rel_tol=0),'Gain change identity failed')
                row[m]=dict(in_domain_gain_db=old,external_gain_db=new,gain_change_db=change)
            gain_change.append(row)
    gain_summary=[]
    for b in ('interpolation','cnn','transformer'):
        group=[r for r in gain_change if r['baseline']==b]
        gain_summary.append(dict(baseline=b,**{m:{k:describe(r[m][k] for r in group) for k in ('in_domain_gain_db','external_gain_db','gain_change_db')} for m in e.METRICS}))
    require(tuple(map(len,(pooled,pooled_summary,per_run,per_run_summary,gain_change,gain_summary)))==(10,4,60,24,9,3),'Output count mismatch')
    return dict(pooled_checkpoint_shift=pooled,pooled_architecture_shift=pooled_summary,per_run_checkpoint_shift=per_run,per_run_architecture_shift=per_run_summary,pooled_gain_change=gain_change,pooled_gain_change_summary=gain_summary)


def selftest():
    require(shift(-30.,-29.)==1.,'Degradation sign')
    require(shift(-29.,-30.)==-1.,'Improvement sign')
    require(shift(-29.,-29.)==0.,'Tie sign')
    require(math.isclose(increase(10.),900.,abs_tol=1e-10),'Linear increase')
    require(math.isclose(increase(-10.),-90.,abs_tol=1e-10),'Linear decrease')
    require(describe([1.])['sample_sd_db'] is None,'Singleton SD')
    require(describe([-1.,0.,1.])['sample_sd_db']==1.,'Sample SD')
    for x,y in ((math.nan,0.),(0.,math.inf)):
        try: shift(x,y)
        except RuntimeError: pass
        else: raise RuntimeError('Invalid shift accepted')
    try: describe([])
    except RuntimeError: pass
    else: raise RuntimeError('Empty group accepted')
    return 10


def main():
    for name,sha in SCRIPTS.items():
        require(hashlib.sha256((ROOT/name).read_bytes()).hexdigest().upper()==sha,f'Changed script before import: {name}')
    from scripts import evaluate_external_campaign as e
    from scripts import analyze_external_pooled as a
    from scripts import analyze_external_run_variability as v
    from scripts import analyze_external_paired_gains as g
    head=e.git('rev-parse','HEAD')
    require(e.git('rev-parse','HEAD^')==PARENT and head==e.git('rev-parse','origin/main'),'Expected synchronized A5.8.3 closure')
    require(set(e.git('diff','--name-only','HEAD^','HEAD').splitlines())=={PREVIOUS_SCRIPT,PREVIOUS_REPORT},'Wrong closure artifacts')
    own=Path(__file__).resolve(); rel=own.relative_to(e.ROOT).as_posix(); own_sha=e.sha(own)
    require(e.git('status','--porcelain','--untracked-files=all')==f'?? {rel}','Unexpected working tree changes')
    output=e.BASE/'analysis/04_domain_shift.json'
    require(not output.exists() and not output.with_suffix('.json.tmp').exists(),'Output already exists')
    p=e.load_protocol(); e.verify_protected(p)
    inputs={}
    def verify(path,sha):
        e.unchanged_tracked(path); require(e.sha(path)==sha,f'Input changed: {path}'); inputs[path]=sha
    for name,sha in SCRIPTS.items(): verify(e.ROOT/name,sha)
    verify(e.ROOT/PREVIOUS_REPORT,PREVIOUS_REPORT_SHA)
    previous=e.read_envelope(e.ROOT/PREVIOUS_REPORT,committed=True)
    require(e.payload_hash(previous)==PREVIOUS_PAYLOAD_SHA and previous['status']=='PASS' and previous['revision']=='A5.8.3','Paired report identity mismatch')
    for name,sha in previous['source_hashes'].items(): verify(e.ROOT/name,sha)
    for path,sha in ((e.PROTOCOL,e.PROTOCOL_SHA),(e.SCRIPT,a.EVALUATOR_SHA),(e.BINDING,a.BINDING_SHA),(e.PREFLIGHT,a.PREFLIGHT_SHA),(e.ROOT/v.POOLED_REL,v.POOLED_REPORT_SHA),(e.ROOT/g.PREVIOUS_REPORT,g.PREVIOUS_REPORT_SHA)):
        verify(path,sha)
    pooled=e.read_envelope(e.ROOT/v.POOLED_REL,committed=True)
    variability=e.read_envelope(e.ROOT/g.PREVIOUS_REPORT,committed=True)
    require(e.payload_hash(pooled)==v.POOLED_PAYLOAD_SHA and e.payload_hash(variability)==g.PREVIOUS_PAYLOAD_SHA,'Earlier analysis identity mismatch')
    ref_spec=p['analysis']['in_domain_reference']; ref_path=e.ROOT/ref_spec['path']
    require(ref_spec['sha256']==REFERENCE_SHA and ref_spec['records']==5001 and ref_spec['base_seed']==42 and ref_spec['run']=='0057','Frozen reference mismatch')
    verify(ref_path,REFERENCE_SHA)
    reference=e.read_envelope(ref_path,committed=True)
    require(e.payload_hash(reference)==REFERENCE_PAYLOAD_SHA and reference['runtime']==p['execution']['runtime_reference'],'Reference payload or runtime mismatch')
    reports={}
    for mode,hashes in (('qualification',a.QUAL_HASHES),('full',a.FULL_HASHES)):
        require(tuple(hashes)==e.RUNS and {x.name for x in (e.BASE/mode).iterdir()}=={f'{r}.json' for r in e.RUNS},'Unexpected source inventory')
        for run,sha in hashes.items():
            path=e.result_path(mode,run); verify(path,sha); q=e.read_envelope(path,committed=True)
            mask=a.QUAL_MASK if mode=='qualification' else e.run_entry(p,run)['ordered_binary_mask_sha256']
            e.validate_result(q,p,mode,run,a.BINDING_SHA,a.EVALUATOR_SHA,mask)
            if mode=='full': reports[run]=q
            print(f'PASS: {mode} {run}')
    counts=(sum(q['num_samples'] for q in reports.values()),sum(q['normal_prediction_count'] for q in reports.values()),sum(len(q['rows']) for q in reports.values()))
    require(counts==(86805,868050,60),'Campaign counts mismatch')
    rows,summary=a.aggregate(reports,e)
    require(v.compare(rows,pooled['pooled_rows']) and v.compare(summary,pooled['architecture_summary']),'Pooled revalidation failed')
    require(all(v.compare(x,variability[k]) for k,x in v.summarize(reports,e).items()),'Variability revalidation failed')
    require(all(v.compare(x,previous[k]) for k,x in g.analyze(reports,rows,e).items()),'Paired revalidation failed')
    tests=selftest(); result=analyze(reference,reports,rows,e)
    for path,sha in inputs.items(): verify(path,sha)
    e.verify_protected(p)
    require(e.sha(own)==own_sha and e.git('rev-parse','HEAD')==head and e.git('rev-parse','origin/main')==head and e.git('status','--porcelain','--untracked-files=all')==f'?? {rel}','Repository changed during analysis')
    payload=dict(schema='scaleformer_external_domain_shift_v1',revision='A5.8.4',status='PASS',git_baseline=head,analysis_script_sha256=own_sha,protocol_sha256=e.PROTOCOL_SHA,source_hashes={path.relative_to(e.ROOT).as_posix():sha for path,sha in inputs.items()},reference=dict(path=ref_spec['path'],file_sha256=REFERENCE_SHA,payload_sha256=REFERENCE_PAYLOAD_SHA,run='0057',num_samples=5001,base_seed=42),num_runs=6,num_samples=counts[0],normal_prediction_count=counts[1],source_result_rows=counts[2],domain_shift_rule=p['analysis']['domain_shift'],shift_definition='External minus in-domain dB; positive denotes deterioration. Percentage change = 100*(10^(shift/10)-1). Architecture percentages transform mean dB, not per-record changes.',comparison_scope='Matched method and nominal training seed, not matched measurements. Per-run shifts reuse the same reference. Pooled shifts use energy-weighted external checkpoint scores.',**result,synthetic_checks_passed=tests,training_performed=False,inference_performed=False,external_normalization_fitted=False,raw_external_files_rehashed=False,interpretation=p['analysis']['interpretation'])
    e.publish(output,payload)
    for r in result['pooled_architecture_shift']:
        m=r['missing']; print(f"{r['method']:14s} in={m['in_domain']['mean_db']:.9f} external={m['external']['mean_db']:.9f} shift={m['shift']['mean_db']:+.9f}")
    print(f'PASS: 10 pooled shifts, 60 run shifts, 9 pooled gain changes; {tests} synthetic checks')
    print('Result SHA-256:',e.sha(output)); print('Payload SHA-256:',e.payload_hash(payload))
    print('A5.8.4 DOMAIN SHIFT ANALYSIS: PASSED')

if __name__=='__main__': main()
