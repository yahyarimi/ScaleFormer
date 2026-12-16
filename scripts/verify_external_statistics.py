"""A5.8.5 independent statistical audit; CPU-only, no model imports or inference."""
from __future__ import annotations
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = 'results/revision_a5'
RUNS = ('0152','0153','0154','0155','0157','0158')
COUNTS = dict(zip(RUNS, (13496,14297,15233,16137,14511,13131)))
METHODS = ('interpolation','cnn','transformer','scaleformer')
SEEDS = (7,42,123)
KEYS = [('interpolation',None)] + [(m,s) for m in METHODS[1:] for s in SEEDS]
METRICS = ('full','missing')
PARENT = '85e8c29b549e8c0e5e8cff4642fe24c57ef548fc'
NAMES = ('pooled_campaign','run_variability','paired_gains','domain_shift')
SCRIPT_NAMES = ('pooled','run_variability','paired_gains','domain_shift')
REPORTS = [f'{BASE}/analysis/{i:02d}_{name}.json' for i,name in enumerate(NAMES,1)]
SCRIPTS = [f'scripts/analyze_external_{name}.py' for name in SCRIPT_NAMES]
OUTPUT = f'{BASE}/analysis/05_independent_verification.json'
REF = 'results/revision_a2/assignments/test/reproduce_42.json'
EVAL = 'scripts/evaluate_external_campaign.py'

def require(ok, msg):
    if not ok: raise RuntimeError(msg)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

def db(n,d):
    require(math.isfinite(n) and math.isfinite(d) and n>=0 and d>0,'Invalid moments')
    if n == 0: return -150.0
    return max(-150.0,10.0*(math.log10(n)-math.log10(max(d,1e-15))))

def index(rows):
    out={(r['method'],r['training_seed']):r for r in rows}
    require(len(rows)==len(out)==10 and set(out)==set(KEYS),'Missing or duplicate checkpoint')
    return out

def describe(values):
    values=list(values); require(values and all(math.isfinite(x) for x in values),'Invalid group')
    mean=math.fsum(values)/len(values)
    sd=math.sqrt(math.fsum((x-mean)**2 for x in values)/(len(values)-1)) if len(values)>1 else None
    return dict(mean_db=mean,sample_sd_db=sd,min_db=min(values),max_db=max(values))

def reduction(g): return 100*(1-10**(-g/10))
def increase(d): return 100*(10**(d/10)-1)

def gain_stats(vals):
    vals=list(vals); d=describe(vals)
    return dict(num_comparisons=len(vals),mean_gain_db=d['mean_db'],sample_sd_gain_db=d['sample_sd_db'],min_gain_db=d['min_db'],max_gain_db=d['max_db'],wins=sum(v>0 for v in vals),ties=sum(v==0 for v in vals),losses=sum(v<0 for v in vals),geometric_mean_linear_nmse_reduction_percent=reduction(d['mean_db']))

def independent(reports,reference):
    require(tuple(reports)==RUNS,'Run inventory mismatch')
    source={r:index(q['rows']) for r,q in reports.items()}
    ref=index(reference['rows']); pooled=[]
    for r in RUNS:
        require(reports[r]['num_samples']==COUNTS[r],'Wrong count')
        for k,row in source[r].items():
            for m in METRICS:
                require(math.isclose(db(row[m+'_numerator'],row[m+'_denominator']),row[m+'_nmse_db'],abs_tol=1e-9,rel_tol=0),'Source metric mismatch')
    for k in KEYS:
        row=dict(method=k[0],training_seed=k[1],num_samples=sum(COUNTS.values()),num_runs=6,max_observed_error=max(source[r][k]['max_observed_error'] for r in RUNS))
        for m in METRICS:
            n=sum(source[r][k][m+'_numerator'] for r in RUNS); d=sum(source[r][k][m+'_denominator'] for r in RUNS)
            row.update({m+'_numerator':n,m+'_denominator':d,m+'_nmse_db':db(n,d)})
        pooled.append(row)
    pool=index(pooled)
    # Use independently recalculated pooled scores. Source run scores have been checked against energies.
    def score(r,k,m): return (pool if r is None else source[r])[k][m+'_nmse_db']
    def keys(m): return [k for k in KEYS if k[0]==m]
    def groups(r,m): return {metric:describe(score(r,k,metric) for k in keys(m)) for metric in METRICS}
    arch=[]
    for m in METHODS:
        row=dict(method=m,num_checkpoints=len(keys(m)))
        for t,d in groups(None,m).items(): row.update({t+'_mean_db':d['mean_db'],t+'_sample_sd_db':d['sample_sd_db']})
        arch.append(row)
    pc=[dict(run=r,num_samples=COUNTS[r],method=k[0],training_seed=k[1],**{m+'_nmse_db':score(r,k,m) for m in METRICS}) for r in RUNS for k in KEYS]
    pa=[dict(run=r,num_samples=COUNTS[r],method=m,training_seeds=[k[1] for k in keys(m) if k[1] is not None],num_configurations=len(keys(m)),**groups(r,m)) for r in RUNS for m in METHODS]
    ac=[dict(method=k[0],training_seed=k[1],num_runs=6,**{m:describe(score(r,k,m) for r in RUNS) for m in METRICS}) for k in KEYS]
    aa=[dict(method=m,num_runs=6,**{t:describe(groups(r,m)[t]['mean_db'] for r in RUNS) for t in METRICS}) for m in METHODS]
    def pairs(r):
        result=[]
        for b in METHODS[:-1]:
            for s in SEEDS:
                bs=None if b=='interpolation' else s
                row=dict(baseline=b,baseline_seed=bs,scaleformer_seed=s)
                if r is not None: row.update(run=r,num_samples=COUNTS[r])
                for m in METRICS:
                    x=score(r,(b,bs),m); y=score(r,('scaleformer',s),m); g=x-y
                    row[m]=dict(baseline_nmse_db=x,scaleformer_nmse_db=y,gain_db=g,linear_nmse_reduction_percent=reduction(g))
                result.append(row)
        return result
    rp=[row for r in RUNS for row in pairs(r)]; pp=pairs(None)
    def gs(rows,**filters):
        return {m:gain_stats(x[m]['gain_db'] for x in rows if all(x[k]==v for k,v in filters.items())) for m in METRICS}
    pr=[dict(run=r,baseline=b,**gs(rp,run=r,baseline=b)) for r in RUNS for b in METHODS[:-1]]
    ps=[dict(baseline=b,scaleformer_seed=s,**gs(rp,baseline=b,scaleformer_seed=s)) for b in METHODS[:-1] for s in SEEDS]
    overall=[dict(baseline=b,**gs(rp,baseline=b)) for b in METHODS[:-1]]
    pooled_g=[dict(baseline=b,**gs(pp,baseline=b)) for b in METHODS[:-1]]
    def shifts(r):
        result=[]
        for k in KEYS:
            row=dict(method=k[0],training_seed=k[1])
            if r is not None: row.update(run=r,num_samples=COUNTS[r])
            for m in METRICS:
                x=ref[k][m+'_nmse_db']; y=score(r,k,m); d=y-x
                row[m]=dict(in_domain_nmse_db=x,external_nmse_db=y,shift_db=d,linear_nmse_change_percent=increase(d))
            result.append(row)
        return result
    def shift_arch(r):
        rows=shifts(r); result=[]
        for method in METHODS:
            group=[x for x in rows if x['method']==method]; row=dict(method=method,num_configurations=len(group))
            if r is not None: row.update(run=r,num_samples=COUNTS[r])
            for m in METRICS:
                d=[x[m]['shift_db'] for x in group]; stats=describe(d)
                row[m]=dict(in_domain=describe(x[m]['in_domain_nmse_db'] for x in group),external=describe(x[m]['external_nmse_db'] for x in group),shift=stats,geometric_mean_linear_nmse_change_percent=increase(stats['mean_db']),deteriorations=sum(x>0 for x in d),ties=sum(x==0 for x in d),improvements=sum(x<0 for x in d))
            result.append(row)
        return result
    changes=[]
    for b in METHODS[:-1]:
        for s in SEEDS:
            row=dict(baseline=b,scaleformer_seed=s); bk=(b,None if b=='interpolation' else s); sk=('scaleformer',s)
            for m in METRICS:
                old=ref[bk][m+'_nmse_db']-ref[sk][m+'_nmse_db']; new=score(None,bk,m)-score(None,sk,m)
                row[m]=dict(in_domain_gain_db=old,external_gain_db=new,gain_change_db=new-old)
            changes.append(row)
    cs=[dict(baseline=b,**{m:{k:describe(x[m][k] for x in changes if x['baseline']==b) for k in ('in_domain_gain_db','external_gain_db','gain_change_db')} for m in METRICS}) for b in METHODS[:-1]]
    return [dict(pooled_rows=pooled,architecture_summary=arch),dict(per_run_checkpoint=pc,per_run_architecture=pa,across_run_checkpoint=ac,across_run_architecture=aa),dict(per_run_pairs=rp,pooled_pairs=pp,per_run_baseline_summary=pr,across_run_seed_summary=ps,all_run_seed_summary=overall,pooled_baseline_summary=pooled_g),dict(pooled_checkpoint_shift=shifts(None),pooled_architecture_shift=shift_arch(None),per_run_checkpoint_shift=[x for r in RUNS for x in shifts(r)],per_run_architecture_shift=[x for r in RUNS for x in shift_arch(r)],pooled_gain_change=changes,pooled_gain_change_summary=cs)]

def compare(expected,actual,path='root'):
    if isinstance(expected,dict):
        require(isinstance(actual,dict) and expected.keys()==actual.keys(),f'Key mismatch: {path}')
        for k,v in expected.items(): compare(v,actual[k],path+'.'+k)
    elif isinstance(expected,list):
        require(isinstance(actual,list) and len(expected)==len(actual),f'Length mismatch: {path}')
        for i,(x,y) in enumerate(zip(expected,actual)): compare(x,y,f'{path}[{i}]')
    elif type(expected) is float:
        # Relative tolerance only for physical energy sums, absolute tolerance for dB/statistics.
        rel=1e-12 if path.endswith(('_numerator','_denominator')) else 0.0
        require(type(actual) is float and math.isclose(expected,actual,rel_tol=rel,abs_tol=1e-9),f'Numerical mismatch: {path}: {expected} != {actual}')
    else: require(type(expected) is type(actual) and expected==actual,f'Value mismatch: {path}')

def audit(reports,reference,analyses):
    require(len(analyses)==4,'Missing analysis reports')
    results=[]
    for i,(expected,recorded) in enumerate(zip(independent(reports,reference),analyses),1):
        for name,rows in expected.items():
            compare(rows,recorded[name],name)
            results.append(dict(revision=f'A5.8.{i}',group=name,rows=len(rows)))
            print(f'PASS: A5.8.{i} {name} | {len(rows)} rows')
    return results

def selftest():
    require(abs(db(2,1010)-10*math.log10(2/1010))<1e-12,'Pooled test')
    require(db(0,1)==-150,'Floor test')
    require(describe([1,2,3])['sample_sd_db']==1,'SD test')
    require(describe([1])['sample_sd_db'] is None,'Singleton test')
    require(gain_stats([-1.,0.,1.])['losses']==1,'Loss test')
    require(abs(increase(10)-900)<1e-12 and abs(reduction(-10)+900)<1e-12,'Signed ratio test')
    for fn in (lambda: db(1,0),lambda: describe([]),lambda: compare([1.],[2.]),lambda: compare([1.],[])):
        try: fn()
        except RuntimeError: pass
        else: raise RuntimeError('Negative test accepted')
    return 10

PINNED = {'results/revision_a2/assignments/test/reproduce_42.json': 'BA9741873EEDCC9C794D64C117D5DED720C7D73E659829993ED3864DE3A4705C', 'results/revision_a5/analysis/01_pooled_campaign.json': '7CA86F804EFA511D4A15C4BCC1443201AEC46DB7C2EAC87BD4821DB2CC23D080', 'results/revision_a5/analysis/02_run_variability.json': '98E37C439CB03BB11A203D81110D97D2DE942CDD6B6C28222DBFCFBA19660703', 'results/revision_a5/analysis/03_paired_gains.json': 'D51BDBF77ACEA60B8F7EA999D33576BD2A5D1E6D022ECCE97EC38345E6FF4C9A', 'results/revision_a5/analysis/04_domain_shift.json': '1B1A0CE83D803A8F26B63EF54F9E397467E96061348DEACCB1E0DC1CF8BC624B', 'results/revision_a5/evaluator_binding.json': 'CAD225962AEF241BBE0179C491FE2B0EB7F92B5DA0A19637118D24109FE241E5', 'results/revision_a5/frozen_external_protocol.json': '7870E9EE6A071343A72EE2186C1A5FA78639BD1615FAEC23C8B87A14CD5912CA', 'results/revision_a5/full/0152.json': '12B441106F281A8217DF409C17A2DCB683C67D56DA399BEA3B65ED612FFF214C', 'results/revision_a5/full/0153.json': '530DA89900C5ED71544651D0D9D92783FA6A241F7055293439849B8B98684F4C', 'results/revision_a5/full/0154.json': '5B09FF873D281C4DD604C14809914DD3692EFEA5250C879BBF119EB7A2F77E8F', 'results/revision_a5/full/0155.json': 'BE23D5C4685A7C271404D465EC3A27ED8D4B221E5DE1D65C6C13427AC5766188', 'results/revision_a5/full/0157.json': '6E1713E347A63100D9F29FB158CCD9613398426484F2EA724836DF374F847AF6', 'results/revision_a5/full/0158.json': '1D399F1D14D3204568F7F482A1862F6ADFAFDF24BFFED90D1865414614A77153', 'results/revision_a5/qualification/0152.json': '32377FF81B9B5D9CFE93FC5CC72212EC571BC3BD07BDB83B1652D9E4EB60575C', 'results/revision_a5/qualification/0153.json': '6896F663420681EA587644C0086C0E39ED9AB40320C7EFF9FC573208E4EE578D', 'results/revision_a5/qualification/0154.json': 'B98DE36B771B6672CE10C09ABF10A070A5D40A2D139456F1C05B4F6A59FC3F1D', 'results/revision_a5/qualification/0155.json': '96141A5E6123237BD761A55C9EFDD2C82C6332D413B3FD3AF51A06CE36B5FEFF', 'results/revision_a5/qualification/0157.json': '07633739D264297BE5B44DDB9DA0F9188EC2B73D6415FC1EF70AD27677FF265C', 'results/revision_a5/qualification/0158.json': 'CF5CFE87B1537502CE4A1670412A450C6194686C0AD3D4B3AC3AC8EEB32ADCF9', 'results/revision_a5/validation/evaluator_preflight.json': 'B95D10CE1F48F659013608D10641DC794A701C91EF9789A8952807DC6407C905', 'scripts/analyze_external_domain_shift.py': 'EE0A0AAF17458ECFA23720E90CAA0ED12BEA0DE31BADB15158EC3384115790D3', 'scripts/analyze_external_paired_gains.py': '3940C9F2E6AA33F826AC1897700117D70659DD031D999B838DDD025CE1874237', 'scripts/analyze_external_pooled.py': '1C1AFEA4EA0460526EBB2308D0B39A8E5E694613940E15D9CD55163FC695DD41', 'scripts/analyze_external_run_variability.py': '5B7980CDF833EE5B3715A46BA597BBAA8D92E23E4433B96E6AB20BACA4374907', 'scripts/evaluate_external_campaign.py': '59ED45A4586F864BFB3D0341CDFA25DA5CD6425F1745E3B018EFDD6DF5C14F25'}
ANALYSIS_PAYLOADS = ['0C97A73B969DCE3FE0D5E153BBD68157E046613BFD991C43E3AE99EA03184A59', 'EBD73C2B790C5EF4D70B0102AEEBE46472CF5525DF69597485F77F467C8ABFF0', '4A0314250ED506043CD3488D3D20986F886FF6105F4D16C590D3BE7BC314F98F', '9B3A85A7C659ED2B041FAD325AAF18954FFABB1C0E2899921C9332D354A00D8C']
REFERENCE_PAYLOAD = 'E1624D3E13BAA4B3B7E6C447EF0C6435CDA6283BB1A7ABF80CE083B9DA921A48'


def main():
    own=Path(__file__).resolve(); own_rel=own.relative_to(ROOT).as_posix(); own_sha=digest(own)
    # Check all pinned files before importing any project source.
    for name,sha in PINNED.items(): require(digest(ROOT/name)==sha,f'Changed input: {name}')
    from scripts import evaluate_external_campaign as e
    head=e.git('rev-parse','HEAD')
    require(head==e.git('rev-parse','origin/main') and e.git('rev-parse','HEAD^')==PARENT,'A5.8.4 closure required')
    require(set(e.git('diff','--name-only','HEAD^','HEAD').splitlines())=={SCRIPTS[-1],REPORTS[-1]},'Unexpected closure artifacts')
    require(e.git('status','--porcelain','--untracked-files=all')==f'?? {own_rel}','Unexpected working tree changes')
    output=ROOT/OUTPUT
    require(not output.exists() and not output.with_suffix('.json.tmp').exists(),'Audit output already exists')
    p=e.load_protocol(); e.verify_protected(p)
    for name,sha in PINNED.items(): e.unchanged_tracked(ROOT/name)
    reports={}; qualification=[]; input_payloads={}
    for mode in ('qualification','full'):
        require({x.name for x in (e.BASE/mode).iterdir()}=={f'{r}.json' for r in RUNS},'Unexpected run artifacts')
        for r in RUNS:
            path=e.result_path(mode,r); q=e.read_envelope(path,committed=True)
            mask='0A444F6F509515F305042CCE27A180985D9653208FD35F7BF5B79B39758F922F' if mode=='qualification' else e.run_entry(p,r)['ordered_binary_mask_sha256']
            e.validate_result(q,p,mode,r,e.sha(e.BINDING),e.sha(e.SCRIPT),mask)
            input_payloads[path.relative_to(ROOT).as_posix()]=e.payload_hash(q)
            if mode=='full': reports[r]=q
            else: qualification.append(q)
            print(f'PASS: {mode} {r}')
    require(sum(q['num_samples'] for q in reports.values())==86805 and sum(q['normal_prediction_count'] for q in reports.values())==868050 and sum(len(q['rows']) for q in reports.values())==60,'Campaign counts')
    require(sum(q['num_samples'] for q in qualification)==96 and all(sum(q[k] for q in qualification)==960 for k in ('normal_prediction_count','counterfactual_prediction_count','positive_control_prediction_count')),'Qualification counts')
    reference=e.read_envelope(ROOT/REF,committed=True)
    require(p['analysis']['in_domain_reference']['path']==REF and p['analysis']['in_domain_reference']['sha256']==PINNED[REF],'Frozen reference mismatch')
    require(e.payload_hash(reference)==REFERENCE_PAYLOAD and (reference['status'],reference['run'],reference['split'],reference['mode'],reference['base_seed'],reference['num_samples'],reference['observed_subcarriers'])==('PASS','0057','test','reproduce',42,5001,51) and reference['runtime']==p['execution']['runtime_reference'],'Reference identity mismatch')
    e.validate_rows(reference['rows'],'full'); input_payloads[REF]=REFERENCE_PAYLOAD
    analyses=[]
    for i,(name,script,sha) in enumerate(zip(REPORTS,SCRIPTS,ANALYSIS_PAYLOADS),1):
        q=e.read_envelope(ROOT/name,committed=True)
        require(e.payload_hash(q)==sha and q['revision']==f'A5.8.{i}' and q['status']=='PASS' and q['analysis_script_sha256']==PINNED[script] and q['protocol_sha256']==e.PROTOCOL_SHA,'Analysis identity mismatch')
        require((q['num_runs'],q['num_samples'],q['normal_prediction_count'],q['source_result_rows'])==(6,86805,868050,60) and q['synthetic_checks_passed']==(8,8,11,10)[i-1],'Analysis counts')
        require(all(q[k] is False for k in ('training_performed','inference_performed','external_normalization_fitted','raw_external_files_rehashed')),'Analysis restriction violation')
        for rel,h in q.get('source_hashes',{}).items(): require(PINNED.get(rel)==h,f'Analysis provenance mismatch: {rel}')
        analyses.append(q); input_payloads[name]=sha
    tests=selftest(); groups=audit(reports,reference,analyses)
    require(len(groups)==18 and sum(x['rows'] for x in groups)==318,'Audit count mismatch')
    for name,sha in PINNED.items():
        require(digest(ROOT/name)==sha,f'Input changed during audit: {name}'); e.unchanged_tracked(ROOT/name)
    e.verify_protected(p)
    require(digest(own)==own_sha and e.git('rev-parse','HEAD')==head and e.git('status','--porcelain','--untracked-files=all')==f'?? {own_rel}','Audit working tree changed')
    payload=dict(schema='scaleformer_external_statistics_audit_v1',revision='A5.8.5',status='PASS',git_baseline=head,analysis_script_sha256=own_sha,protocol_sha256=e.PROTOCOL_SHA,source_hashes=PINNED,source_payload_hashes=input_payloads,num_runs=6,num_samples=86805,normal_prediction_count=868050,source_result_rows=60,reference_records=5001,qualification_runs_verified=6,full_runs_verified=6,analysis_reports_verified=4,statistical_groups_verified=18,statistical_rows_verified=318,verified_groups=groups,synthetic_checks_passed=tests,independent_arithmetic='Separate arithmetic implementation: sum physical energies, difference of logarithms, explicit sample SD, signed ratio transforms; no prior analysis functions imported. Frozen evaluator reused for input validation.',absolute_numeric_tolerance=1e-9,relative_energy_tolerance=1e-12,training_performed=False,inference_performed=False,external_normalization_fitted=False,raw_external_files_rehashed=False,interpretation=p['analysis']['interpretation'])
    e.publish(output,payload)
    print('PASS: 4 analyses, 18 groups, 318 rows; 10 synthetic checks')
    print('Result SHA-256:',e.sha(output)); print('Payload SHA-256:',e.payload_hash(payload))
    print('A5.8.5 INDEPENDENT STATISTICAL VERIFICATION: PASSED')

if __name__=='__main__': main()
