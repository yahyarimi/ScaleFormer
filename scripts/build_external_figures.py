"""A5.9.2: CPU-only publication figures from independently audited results."""
from __future__ import annotations
import csv
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/revision_a5'
OUT = BASE / 'publication/figures'
TABLES = BASE / 'publication/tables'
METHODS = ('interpolation', 'cnn', 'transformer', 'scaleformer')
LABELS = dict(zip(METHODS, ('Interpolation', 'CNN', 'Transformer', 'SCALE-Former')))
RUNS = ('0152', '0153', '0154', '0155', '0157', '0158')
SEEDS = (7, 42, 123)
COLORS = dict(zip(METHODS, ('#555555', '#0072B2', '#D55E00', '#009E73')))
MARKERS = dict(zip(METHODS, ('o', 's', '^', 'D')))
AUDIT = 'results/revision_a5/analysis/05_independent_verification.json'
AUDITOR = 'scripts/verify_external_statistics.py'
AUDIT_SHA = 'BFAE9ABA0C2FDDF322B42483CC134F81AC610473387B793101210DABC3D1180D'
AUDITOR_SHA = 'BB04A91EA05D21F3BDE746C322A14EFB67D3219F8EEFC9EEACC5AF5F7DB5F1DB'
AUDIT_PAYLOAD = '770DF4FF97AFF41A31610A452595CF8AD5916A83FACAA53E4B3AEADF8A7EC651'
TABLE_MANIFEST_SHA = '0096610E644BCF57057B8AA541B6F9FE1337FED8209C40983CBDE316BAFF1E8A'
TABLE_PAYLOAD = 'D0A4FC1C346012CD5731B83663D91FE71A85727047633B1886559DEB9F1B5DC6'
TABLE_SCRIPT = 'scripts/build_external_tables.py'
TABLE_SCRIPT_SHA = '7163BBEAB264B8C6E565FDAEBB72E1E8E9FD009636E83AB08E1FA486A3317C64'
PARENT = 'fe12d2182fece656c8071af9c3ac7e975a4c1169'
CAPTIONS = {
 '01_pooled_architecture': 'Energy-weighted pooled missing-region NMSE on six DICHASUS-015x runs (86,805 records). Learned methods show mean and sample SD across three frozen training seeds; interpolation is deterministic. Lower is better. 51 of 1,024 subcarriers observed.',
 '02_per_run_architecture': 'Missing-region NMSE by external measurement run. Points show within-run means over training seeds 7, 42 and 123; error bars show sample SD across those seeds. Interpolation is deterministic. Run IDs are categorical, not a continuous time axis. Lower is better.',
 '03_pooled_paired_gains': 'Energy-weighted pooled missing-region NMSE gains (baseline minus SCALE-Former) for three nominally matched training seeds. Open markers denote individual seed comparisons; diamonds with error bars show mean and sample SD. The deterministic interpolation score is reused for each seed. Positive is better; comparisons are descriptive, not independent trials.',
 '04_cross_campaign_shift': 'Missing-region NMSE on the reproduced DICHASUS-0057 test reference (5,001 records, mask base seed 42) and pooled DICHASUS-015x external campaign (86,805 records). Means and sample SD are across three training seeds for learned methods; interpolation is deterministic. Campaigns contain different measurements; no matched-record or significance claim is made. Lower is better.',
}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

def payload_hash(q):
    return hashlib.sha256(json.dumps(q, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest().upper()

def envelope(path, expected):
    q = json.loads(path.read_text(encoding='utf-8'))
    require(payload_hash(q['payload']) == q['payload_sha256'] == expected, f'Payload mismatch: {path}')
    return q['payload']

def finite(value):
    require(isinstance(value, (float, int)) and math.isfinite(value), 'Invalid plotted value')
    return value

def sd(value):
    if value is not None:
        require(finite(value) >= 0, 'Negative SD')
    return value

def extract(analyses):
    pooled, variability, gains, domain = analyses
    a = [dict(method=r['method'], num_checkpoints=r['num_checkpoints'], mean_db=finite(r['missing_mean_db']), sample_sd_db=sd(r['missing_sample_sd_db'])) for r in pooled['architecture_summary']]
    b = [dict(run=r['run'], method=r['method'], num_samples=r['num_samples'], num_configurations=r['num_configurations'], mean_db=finite(r['missing']['mean_db']), sample_sd_db=sd(r['missing']['sample_sd_db'])) for r in variability['per_run_architecture']]
    c = []
    for r in gains['pooled_pairs']:
        c.append(dict(baseline=r['baseline'], statistic='seed', training_seed=r['scaleformer_seed'], num_comparisons=1, gain_db=finite(r['missing']['gain_db']), sample_sd_db=None))
    for r in gains['pooled_baseline_summary']:
        x=r['missing']; c.append(dict(baseline=r['baseline'], statistic='mean', training_seed=None, num_comparisons=x['num_comparisons'], gain_db=finite(x['mean_gain_db']), sample_sd_db=sd(x['sample_sd_gain_db'])))
    d = []
    for r in domain['pooled_architecture_shift']:
        for campaign, key, n in [('0057','in_domain',5001),('015x','external',86805)]:
            x=r['missing'][key]; d.append(dict(method=r['method'], campaign=campaign, num_samples=n, num_configurations=r['num_configurations'], mean_db=finite(x['mean_db']), sample_sd_db=sd(x['sample_sd_db'])))
    require([r['method'] for r in a] == list(METHODS), 'Pooled architecture inventory mismatch')
    require(len(b)==24 and {(r['run'],r['method']) for r in b}=={(run,m) for run in RUNS for m in METHODS}, 'Run inventory mismatch')
    require(sum(next(r['num_samples'] for r in b if r['run']==run) for run in RUNS)==86805,'Run count mismatch')
    require(len(c)==12 and {(r['baseline'],r['training_seed']) for r in c if r['statistic']=='seed'}=={(m,s) for m in METHODS[:-1] for s in SEEDS} and {r['baseline'] for r in c if r['statistic']=='mean'}==set(METHODS[:-1]), 'Pair inventory mismatch')
    require(len(d)==8 and {(r['method'],r['campaign']) for r in d}=={(m,k) for m in METHODS for k in ('0057','015x')}, 'Campaign inventory mismatch')
    for r in a+b+d:
        require((r['sample_sd_db'] is None)==(r['method']=='interpolation'), 'Training-seed SD scope mismatch')
    for m in METHODS:
        x=next(r for r in a if r['method']==m)
        y=next(r for r in d if r['method']==m and r['campaign']=='015x')
        require(math.isclose(x['mean_db'],y['mean_db'],abs_tol=1e-10,rel_tol=0),'External cross-figure mismatch')
    for m in METHODS[:-1]:
        import statistics
        vals=[r['gain_db'] for r in c if r['baseline']==m and r['statistic']=='seed']
        q=next(r for r in c if r['baseline']==m and r['statistic']=='mean')
        require(q['num_comparisons']==3 and math.isclose(statistics.mean(vals),q['gain_db'],abs_tol=1e-10,rel_tol=0) and math.isclose(statistics.stdev(vals),q['sample_sd_db'],abs_tol=1e-10,rel_tol=0),'Paired summary mismatch')
    return dict(zip(CAPTIONS,(a,b,c,d)))

def render(data, directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.facecolor':'white','figure.facecolor':'white','axes.axisbelow':True})
    def point(ax,x,y,err,method,**kwargs):
        return ax.errorbar(x,y,yerr=err,fmt=MARKERS[method],color=COLORS[method],capsize=3,markersize=5,elinewidth=1,linestyle='none',**kwargs)
    def setup(ax,ylabel='Missing-region NMSE (dB)'):
        ax.set_ylabel(ylabel); ax.grid(axis='y',alpha=.22,linewidth=.6)
    def save(fig,name):
        fig.savefig(directory/(name+'.pdf'),metadata={'Creator':'SCALE-Former publication generator','CreationDate':None,'ModDate':None})
        fig.savefig(directory/(name+'.png'),dpi=600)
        plt.close(fig)
    name='01_pooled_architecture'; rows=data[name]
    fig,ax=plt.subplots(figsize=(4.8,3.1),layout='constrained'); setup(ax)
    for i,r in enumerate(rows): point(ax,i,r['mean_db'],r['sample_sd_db'],r['method'])
    ax.set_xticks(range(4),[LABELS[m] for m in METHODS],rotation=15,ha='right'); ax.margins(x=.18,y=.16); save(fig,name)
    name='02_per_run_architecture'; rows=data[name]
    fig,ax=plt.subplots(figsize=(6.6,3.5),layout='constrained'); setup(ax)
    for j,m in enumerate(METHODS):
        rr=[next(r for r in rows if r['run']==run and r['method']==m) for run in RUNS]
        for i,r in enumerate(rr): point(ax,i+(j-1.5)*.16,r['mean_db'],r['sample_sd_db'],m,label=LABELS[m] if i==0 else None)
    ax.set_xticks(range(6),RUNS); ax.set_xlabel('Measurement run'); ax.legend(loc='upper center',bbox_to_anchor=(.5,1.18),ncol=4,frameon=False,fontsize=8); ax.margins(y=.12); save(fig,name)
    name='03_pooled_paired_gains'; rows=data[name]
    fig,ax=plt.subplots(figsize=(5,3.4),layout='constrained'); setup(ax,'NMSE gain (dB)'); ax.axhline(0,color='.5',linewidth=.8)
    for i,m in enumerate(METHODS[:-1]):
        for j,s in enumerate(SEEDS):
            r=next(r for r in rows if r['baseline']==m and r['training_seed']==s)
            ax.plot(i+(-.21+j*.10),r['gain_db'],marker=('o','s','^')[j],markerfacecolor='white',markeredgecolor=COLORS[m],linestyle='none',label=f'Seed {s}' if i==0 else None)
        r=next(r for r in rows if r['baseline']==m and r['statistic']=='mean')
        ax.errorbar(i+.18,r['gain_db'],yerr=r['sample_sd_db'],fmt='D',color=COLORS[m],capsize=3,markersize=5,label='Mean ± SD' if i==0 else None)
    ax.set_xticks(range(3),[LABELS[m] for m in METHODS[:-1]]); ax.set_xlabel('Baseline'); ax.legend(loc='upper center',bbox_to_anchor=(.5,1.18),ncol=4,frameon=False,fontsize=8); ax.margins(x=.15,y=.12); save(fig,name)
    name='04_cross_campaign_shift'; rows=data[name]
    fig,ax=plt.subplots(figsize=(5.5,3.6),layout='constrained'); setup(ax)
    for i,m in enumerate(METHODS):
        for j,k in enumerate(('0057','015x')):
            r=next(r for r in rows if r['method']==m and r['campaign']==k)
            ax.errorbar(i+(-.13 if j==0 else .13),r['mean_db'],yerr=r['sample_sd_db'],fmt=('o' if j==0 else 'D'),color=COLORS[m],markerfacecolor='white' if j==0 else COLORS[m],capsize=3,markersize=5,label=('0057 test' if j==0 else '015x external') if i==0 else None)
    ax.set_xticks(range(4),[LABELS[m] for m in METHODS],rotation=15,ha='right'); ax.legend(loc='upper center',bbox_to_anchor=(.5,1.13),ncol=2,frameon=False); ax.margins(x=.14,y=.14); save(fig,name)
    for name,rows in data.items():
        with (directory/(name+'.csv')).open('x',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n'); w.writeheader(); w.writerows(rows)
    (directory/'captions.txt').write_bytes(('\n\n'.join(name+'\n'+caption for name,caption in CAPTIONS.items())+'\n').encode('utf-8'))
    return matplotlib.__version__

def main():
    own=Path(__file__).resolve(); own_sha=sha(own); rel=own.relative_to(ROOT).as_posix()
    require(sha(ROOT/AUDIT)==AUDIT_SHA and sha(ROOT/AUDITOR)==AUDITOR_SHA,'Audit artifact changed')
    q=envelope(ROOT/AUDIT,AUDIT_PAYLOAD)
    require(q['status']=='PASS' and q['revision']=='A5.8.5' and (q['statistical_groups_verified'],q['statistical_rows_verified'],q['synthetic_checks_passed'])==(18,318,10),'Incomplete audit')
    manifest=TABLES/'01_tables_manifest.json'
    require(sha(manifest)==TABLE_MANIFEST_SHA,'Table manifest changed')
    t=envelope(manifest,TABLE_PAYLOAD)
    require(t['revision']=='A5.9.1' and t['status']=='PASS' and t['git_baseline']==PARENT and t['script_sha256']==TABLE_SCRIPT_SHA,'Table provenance mismatch')
    pins={**q['source_hashes'],AUDIT:AUDIT_SHA,AUDITOR:AUDITOR_SHA}
    require(len(pins)==27 and pins==t['source_hashes'],'Source inventory mismatch')
    require(set(t['outputs'])=={f'{n}.{x}' for n in ('pooled_architecture','pooled_checkpoints','pooled_gains') for x in ('csv','tex')},'Table output inventory mismatch')
    pins.update({TABLE_SCRIPT:TABLE_SCRIPT_SHA,manifest.relative_to(ROOT).as_posix():TABLE_MANIFEST_SHA})
    pins.update({(TABLES/name).relative_to(ROOT).as_posix():digest for name,digest in t['outputs'].items()})
    require(len(pins)==35,'Unexpected fingerprint inventory')
    for name,digest in pins.items(): require(sha(ROOT/name)==digest,f'Changed input: {name}')
    from scripts import evaluate_external_campaign as e
    from scripts import verify_external_statistics as v
    head=e.git('rev-parse','HEAD')
    require(head.startswith('0b7cbd0') and head==e.git('rev-parse','origin/main') and e.git('rev-parse','HEAD^')==PARENT,'Expected synchronized A5.9.1 closure')
    require(set(e.git('diff','--name-only','HEAD^','HEAD').splitlines())==set(pins)-set(t['source_hashes']),'Unexpected A5.9.1 closure inventory')
    require(e.git('status','--porcelain','--untracked-files=all')==f'?? {rel}','Unexpected working tree changes')
    # Git ignores *.tmp directories. Use a visible staging directory so that
    # the strict working-tree inventory can include every generated file.
    temp=OUT.with_name('figures_staging')
    require(not OUT.exists() and not temp.exists() and not OUT.with_name('figures.tmp').exists(),'Figure output or staging directory already exists')
    p=e.load_protocol(); e.verify_protected(p)
    for name in pins: e.unchanged_tracked(ROOT/name)
    for name,digest in q['source_payload_hashes'].items(): require(e.payload_hash(e.read_envelope(ROOT/name,committed=True))==digest,f'Source payload changed: {name}')
    reports={run:e.read_envelope(e.result_path('full',run),committed=True) for run in v.RUNS}
    ref=e.read_envelope(ROOT/v.REF,committed=True)
    analyses=[e.read_envelope(ROOT/name,committed=True) for name in v.REPORTS]
    require(v.selftest()==10 and v.audit(reports,ref,analyses)==q['verified_groups'],'Independent audit mismatch')
    data=extract(analyses)
    temp.mkdir(parents=True,exist_ok=False)
    version=render(data,temp)
    names={f'{name}.{ext}' for name in data for ext in ('pdf','png','csv')}|{'captions.txt'}
    require({p.name for p in temp.iterdir()}==names,'Output inventory mismatch')
    for name in names:
        f=temp/name; require(f.stat().st_size>0,f'Empty output: {name}')
        if name.endswith('.pdf'): require(f.read_bytes().startswith(b'%PDF-'),f'Invalid PDF: {name}')
        if name.endswith('.png'): require(f.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'),f'Invalid PNG: {name}')
    for name,digest in pins.items(): require(sha(ROOT/name)==digest,f'Changed input: {name}'); e.unchanged_tracked(ROOT/name)
    e.verify_protected(p)
    require(sha(own)==own_sha and e.git('rev-parse','HEAD')==head and e.git('rev-parse','origin/main')==head,'Repository changed')
    changes=set(e.git('status','--porcelain','--untracked-files=all').splitlines())
    require(changes=={f'?? {rel}'}|{f'?? {temp.relative_to(ROOT).as_posix()}/{name}' for name in names},'Unexpected working tree changes during rendering')
    result=dict(schema='scaleformer_external_publication_figures_v1',revision='A5.9.2',status='PASS',git_baseline=head,script_sha256=own_sha,source_hashes=pins,audit_payload_sha256=AUDIT_PAYLOAD,table_manifest_payload_sha256=TABLE_PAYLOAD,statistical_groups_verified=18,statistical_rows_verified=318,num_samples=86805,num_runs=6,metric='missing_region_nmse_db',figure_rows={name:len(rows) for name,rows in data.items()},outputs={name:sha(temp/name) for name in sorted(names)},png_dpi=600,matplotlib_version=version,training_performed=False,inference_performed=False,external_normalization_fitted=False,raw_external_files_rehashed=False,visual_audit_completed=False)
    e.publish(temp/'01_figures_manifest.json',result)
    require(not OUT.exists(),'Output already exists'); temp.rename(OUT)
    for name,digest in result['outputs'].items(): require(sha(OUT/name)==digest,f'Published output mismatch: {name}')
    final_names=names|{'01_figures_manifest.json'}
    require({p.name for p in OUT.iterdir()}==final_names,'Published inventory mismatch')
    final_changes=set(e.git('status','--porcelain','--untracked-files=all').splitlines())
    expected_changes={f'?? {rel}'}|{f'?? {OUT.relative_to(ROOT).as_posix()}/{name}' for name in final_names}
    require(final_changes==expected_changes,'Unexpected working tree changes after publication')
    print('PASS: Exactly 15 expected untracked publication artifacts')
    print('PASS: All 35 source fingerprints verified')
    print('PASS: 4 vector PDFs, 4 PNGs, 4 numerical CSVs, captions and manifest')
    print('Figure rows:',result['figure_rows'])
    print('Manifest SHA-256:',sha(OUT/'01_figures_manifest.json'))
    print('A5.9.2 PUBLICATION FIGURE GENERATION: PASSED (visual audit pending)')

if __name__=='__main__': main()
