"""A5.9.1: deterministic CSV and LaTeX tables from audited external results."""
from __future__ import annotations
import csv
import hashlib
import io
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = 'results/revision_a5'
AUDIT = f'{BASE}/analysis/05_independent_verification.json'
AUDITOR = 'scripts/verify_external_statistics.py'
AUDIT_SHA = 'BFAE9ABA0C2FDDF322B42483CC134F81AC610473387B793101210DABC3D1180D'
AUDITOR_SHA = 'BB04A91EA05D21F3BDE746C322A14EFB67D3219F8EEFC9EEACC5AF5F7DB5F1DB'
AUDIT_PAYLOAD = '770DF4FF97AFF41A31610A452595CF8AD5916A83FACAA53E4B3AEADF8A7EC651'
PARENT = '928da19605ae9bbd0de03ac281980b25b4623a81'
OUT = ROOT / BASE / 'publication/tables'
LABELS = {'interpolation':'Interpolation','cnn':'CNN','transformer':'Transformer','scaleformer':'SCALE-Former'}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def csv_bytes(rows):
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
    return buf.getvalue().encode('utf-8')


def latex_bytes(header, rows, alignment, caption, label, note):
    lines = [r'\begin{table}[t]',r'\centering',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\begin{tabular}{'+alignment+'}',r'\hline', ' & '.join(header)+r' \\',r'\hline']
    lines.extend(' & '.join(r)+r' \\' for r in rows)
    lines.extend([r'\hline',r'\end{tabular}',r'\par\smallskip',r'{\footnotesize '+note+'}',r'\end{table}'])
    return ('\n'.join(lines)+'\n').encode('utf-8')


def fmt(value, sd=None, bold=False):
    text = f'{value:.4f}' if sd is None else f'{value:.4f} \\pm {sd:.4f}'
    return '$'+(r'\mathbf{'+text+'}' if bold else text)+'$'


def build(analysis, gains):
    arch = analysis['architecture_summary']; checkpoints = analysis['pooled_rows']; summaries = gains['pooled_baseline_summary']
    require([r['method'] for r in arch]==list(LABELS), 'Unexpected architecture ordering')
    require(len(checkpoints)==10 and len(summaries)==3 and [r['baseline'] for r in summaries]==list(LABELS)[:-1], 'Unexpected table counts')
    ac=[]; at=[]; cc=[]; ct=[]; gc=[]; gt=[]
    for r in arch:
        m=r['method']; ac.append(dict(method=m,num_checkpoints=r['num_checkpoints'],missing_mean_db=r['missing_mean_db'],missing_sample_sd_db=r['missing_sample_sd_db'],full_mean_db=r['full_mean_db'],full_sample_sd_db=r['full_sample_sd_db']))
        at.append([LABELS[m],fmt(r['missing_mean_db'],r['missing_sample_sd_db'],r['missing_mean_db']==min(x['missing_mean_db'] for x in arch)),fmt(r['full_mean_db'],r['full_sample_sd_db'],r['full_mean_db']==min(x['full_mean_db'] for x in arch))])
    for r in checkpoints:
        m=r['method']; s=r['training_seed']; cc.append({k:r[k] for k in ('method','training_seed','num_samples','num_runs','missing_numerator','missing_denominator','missing_nmse_db','full_numerator','full_denominator','full_nmse_db')})
        ct.append([LABELS[m],str(s) if s is not None else '--',fmt(r['missing_nmse_db']),fmt(r['full_nmse_db'])])
    for r in summaries:
        b=r['baseline']; row={'baseline':b}
        for metric in ('missing','full'):
            row.update({metric+'_'+k:v for k,v in r[metric].items()})
        gc.append(row); x=r['missing']; gt.append([LABELS[b],fmt(x['mean_gain_db'],x['sample_sd_gain_db']),f"{x['geometric_mean_linear_nmse_reduction_percent']:.2f}",f"{x['wins']}/{x['num_comparisons']}"])
    data={
        'pooled_architecture.csv':csv_bytes(ac),
        'pooled_checkpoints.csv':csv_bytes(cc),
        'pooled_gains.csv':csv_bytes(gc),
        'pooled_architecture.tex':latex_bytes(['Method','Missing NMSE (dB)','Full NMSE (dB)'],at,'lrr','Zero-shot external reconstruction on DICHASUS-015x (86,805 records, six runs).','tab:a5_external_pooled',r'Pooled energies are summed before dB conversion. Learned methods: mean $\pm$ sample SD across three training seeds; interpolation is deterministic. 51 of 1,024 subcarriers observed. Lower is better.'),
        'pooled_checkpoints.tex':latex_bytes(['Method','Seed','Missing NMSE (dB)','Full NMSE (dB)'],ct,'lrrr','Checkpoint-level pooled external reconstruction performance.','tab:a5_external_checkpoints',r'All checkpoints are frozen. Each score pools all six runs; the same 86,805 records are used for each configuration. Lower is better.'),
        'pooled_gains.tex':latex_bytes(['Baseline','Gain (dB)',r'Reduction (\%)','Wins'],gt,'lrrr','Pooled missing-region NMSE gains of SCALE-Former over baselines.','tab:a5_external_gains',r'Gain = baseline minus SCALE-Former, mean $\pm$ sample SD across three matched training seeds. Reduction transforms the mean dB gain into a geometric-mean linear NMSE ratio. Interpolation is reused for each seed. Wins are descriptive, not independent trials.'),
    }
    return data


def main():
    own=Path(__file__).resolve(); own_sha=digest(own); rel=own.relative_to(ROOT).as_posix()
    require(digest(ROOT/AUDITOR)==AUDITOR_SHA and digest(ROOT/AUDIT)==AUDIT_SHA,'Changed audit artifact')
    # Read pinned evidence from the verified audit, before importing project source.
    envelope=json.loads((ROOT/AUDIT).read_text(encoding='utf-8'))
    q=envelope['payload']
    require(hashlib.sha256(json.dumps(q,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest().upper()==envelope['payload_sha256']==AUDIT_PAYLOAD,'Audit digest mismatch')
    require(q['status']=='PASS' and q['revision']=='A5.8.5' and (q['statistical_groups_verified'],q['statistical_rows_verified'],q['synthetic_checks_passed'])==(18,318,10),'Incomplete audit')
    pins={**q['source_hashes'],AUDIT:AUDIT_SHA,AUDITOR:AUDITOR_SHA}
    require(len(pins)==27,'Source inventory mismatch')
    for name,sha in pins.items(): require(digest(ROOT/name)==sha,f'Changed source: {name}')
    from scripts import evaluate_external_campaign as e
    from scripts import verify_external_statistics as v
    head=e.git('rev-parse','HEAD')
    require(head==e.git('rev-parse','origin/main') and e.git('rev-parse','HEAD^')==PARENT,'A5.8.5 commit required')
    require(set(e.git('diff','--name-only','HEAD^','HEAD').splitlines())=={AUDIT,AUDITOR},'Unexpected closure commit')
    require(e.git('status','--porcelain','--untracked-files=all')==f'?? {rel}','Unexpected working tree changes')
    temp=OUT.with_name('tables.tmp'); require(not OUT.exists() and not temp.exists(),'Table output or staging directory already exists')
    p=e.load_protocol(); e.verify_protected(p)
    for name in pins: e.unchanged_tracked(ROOT/name)
    for name,sha in q['source_payload_hashes'].items(): require(e.payload_hash(e.read_envelope(ROOT/name,committed=True))==sha,f'Payload mismatch: {name}')
    reports={r:e.read_envelope(e.result_path('full',r),committed=True) for r in v.RUNS}
    analyses=[e.read_envelope(ROOT/name,committed=True) for name in v.REPORTS]
    ref=e.read_envelope(ROOT/v.REF,committed=True)
    require(v.selftest()==10,'Audit selftest failed')
    require(v.audit(reports,ref,analyses)==q['verified_groups'],'Statistical revalidation mismatch')
    data=build(analyses[0],analyses[2]); require(data==build(analyses[0],analyses[2]),'Non-deterministic export')
    for name,sha in pins.items(): require(digest(ROOT/name)==sha,f'Changed input: {name}'); e.unchanged_tracked(ROOT/name)
    e.verify_protected(p)
    require(digest(own)==own_sha and e.git('rev-parse','HEAD')==head and e.git('status','--porcelain','--untracked-files=all')==f'?? {rel}','Repository changed')
    payload=dict(schema='scaleformer_external_publication_tables_v1',revision='A5.9.1',status='PASS',git_baseline=head,script_sha256=own_sha,source_hashes=pins,audit_payload_sha256=AUDIT_PAYLOAD,statistical_groups_verified=18,statistical_rows_verified=318,num_samples=86805,table_rows={'pooled_architecture':4,'pooled_checkpoints':10,'pooled_gains':3},outputs={name:hashlib.sha256(content).hexdigest().upper() for name,content in data.items()},training_performed=False,inference_performed=False,external_normalization_fitted=False,raw_external_files_rehashed=False,display_precision_db=4,display_precision_percent=2)
    # Stage all outputs in a new directory, publish as one directory (same volume).
    temp.mkdir(parents=True,exist_ok=False)
    for name,content in data.items():
        with (temp/name).open('xb') as f: f.write(content); f.flush(); os.fsync(f.fileno())
    e.publish(temp/'01_tables_manifest.json',payload)
    require(not OUT.exists(),'Output already exists'); temp.rename(OUT)
    for name,sha in payload['outputs'].items(): require(digest(OUT/name)==sha,f'Published output mismatch: {name}')
    print(data['pooled_architecture.tex'].decode()); print(data['pooled_gains.tex'].decode())
    print('PASS: 3 CSV tables, 3 LaTeX tables, 1 provenance manifest')
    print('Manifest SHA-256:',digest(OUT/'01_tables_manifest.json'))
    print('A5.9.1 PUBLICATION TABLE EXPORT: PASSED')

if __name__=='__main__': main()
