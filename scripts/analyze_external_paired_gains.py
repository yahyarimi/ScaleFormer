"""A5.8.3: signed, matched run/seed and pooled checkpoint gains (CPU-only)."""
from __future__ import annotations

import hashlib
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = "b6850e0b41d1fef77a2b3290ceb7873f2852adf2"
PREVIOUS_SCRIPT = "scripts/analyze_external_run_variability.py"
PREVIOUS_REPORT = "results/revision_a5/analysis/02_run_variability.json"
PREVIOUS_SCRIPT_SHA = "5B7980CDF833EE5B3715A46BA597BBAA8D92E23E4433B96E6AB20BACA4374907"
PREVIOUS_REPORT_SHA = "98E37C439CB03BB11A203D81110D97D2DE942CDD6B6C28222DBFCFBA19660703"
PREVIOUS_PAYLOAD_SHA = "EBD73C2B790C5EF4D70B0102AEEBE46472CF5525DF69597485F77F467C8ABFF0"
EVALUATOR_SHA = "59ED45A4586F864BFB3D0341CDFA25DA5CD6425F1745E3B018EFDD6DF5C14F25"
POOLED_SCRIPT_SHA = "1C1AFEA4EA0460526EBB2308D0B39A8E5E694613940E15D9CD55163FC695DD41"
BASELINES = ("interpolation", "cnn", "transformer")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def gain(baseline, proposed):
    require(math.isfinite(baseline) and math.isfinite(proposed), "Nonfinite NMSE")
    delta = baseline - proposed
    require(math.isfinite(delta), "Nonfinite gain")
    return delta


def reduction(db):
    # Signed percent reduction of the dB-implied linear ratio, not a per-record mean.
    return -100.0 * math.expm1(-db * math.log(10.0) / 10.0)


def describe(values, n):
    values = tuple(values)
    require(len(values) == n and n > 0 and all(math.isfinite(v) for v in values), "Invalid comparison group")
    m = st.mean(values)
    return dict(num_comparisons=n, mean_gain_db=m,
                sample_sd_gain_db=st.stdev(values) if n > 1 else None,
                min_gain_db=min(values), max_gain_db=max(values),
                wins=sum(v > 0 for v in values), ties=sum(v == 0 for v in values),
                losses=sum(v < 0 for v in values), geometric_mean_linear_nmse_reduction_percent=reduction(m))


def pairs(rows, e):
    e.validate_rows(rows, "full")
    idx = {(r["method"], r["training_seed"]): r for r in rows}
    result = []
    for b in BASELINES:
        for seed in e.SEEDS:
            bs = None if b == "interpolation" else seed
            row = dict(baseline=b, baseline_seed=bs, scaleformer_seed=seed)
            for metric in e.METRICS:
                x = idx[b, bs][metric+"_nmse_db"]
                y = idx["scaleformer", seed][metric+"_nmse_db"]
                g = gain(x, y)
                row[metric] = dict(baseline_nmse_db=x, scaleformer_nmse_db=y,
                                   gain_db=g, linear_nmse_reduction_percent=reduction(g))
            result.append(row)
    require(len(result) == 9, "Pair count mismatch")
    return result


def summarize(rows, e, n):
    return {m: describe([r[m]["gain_db"] for r in rows], n) for m in e.METRICS}


def analyze(reports, pooled_rows, e):
    require(tuple(reports) == e.RUNS, "Incomplete or unordered campaign")
    per_pair = []
    for run, q in reports.items():
        require(q["num_samples"] == e.COUNTS[e.RUNS.index(run)], "Wrong run count")
        per_pair.extend(dict(run=run, num_samples=q["num_samples"], **r) for r in pairs(q["rows"],e))
    pooled = pairs(pooled_rows,e)
    per_run = [dict(run=run, baseline=b, **summarize([r for r in per_pair if r["run"]==run and r["baseline"]==b],e,3))
               for run in e.RUNS for b in BASELINES]
    by_seed = [dict(baseline=b, scaleformer_seed=seed, **summarize([r for r in per_pair if r["baseline"]==b and r["scaleformer_seed"]==seed],e,6))
               for b in BASELINES for seed in e.SEEDS]
    overall = [dict(baseline=b, **summarize([r for r in per_pair if r["baseline"]==b],e,18)) for b in BASELINES]
    pooled_summary = [dict(baseline=b, **summarize([r for r in pooled if r["baseline"]==b],e,3)) for b in BASELINES]
    for row in overall:
        for m in e.METRICS:
            equal_run_mean = st.mean(r[m]["mean_gain_db"] for r in per_run if r["baseline"]==row["baseline"])
            require(math.isclose(row[m]["mean_gain_db"],equal_run_mean,rel_tol=0,abs_tol=1e-10), "Gain averaging identity failed")
    require(tuple(map(len,(per_pair,pooled,per_run,by_seed,overall,pooled_summary))) == (54,9,18,9,3,3), "Output count mismatch")
    return dict(per_run_pairs=per_pair, pooled_pairs=pooled, per_run_baseline_summary=per_run,
                across_run_seed_summary=by_seed, all_run_seed_summary=overall, pooled_baseline_summary=pooled_summary)


def selftest():
    require(gain(-25.,-28.) == 3., "Sign test")
    require(gain(-28.,-25.) == -3., "Loss retention test")
    require(gain(-25.,-25.) == 0., "Tie test")
    require(math.isclose(reduction(10.),90.,abs_tol=1e-12), "Reduction test")
    require(math.isclose(reduction(-10.),-900.,abs_tol=1e-10), "Negative reduction test")
    d = describe([3.,0.,-3.],3)
    require((d["wins"],d["ties"],d["losses"],d["mean_gain_db"]) == (1,1,1,0.), "Mixed outcome test")
    require(describe([2.],1)["sample_sd_gain_db"] is None, "Singleton test")
    for values,n in (([],1),([1.,2.],3),([math.nan],1),([math.inf],1)):
        try:
            describe(values,n)
        except RuntimeError:
            continue
        raise RuntimeError("Invalid group accepted")
    return 11


def main():
    for path, sha in (("scripts/evaluate_external_campaign.py",EVALUATOR_SHA),
                      ("scripts/analyze_external_pooled.py",POOLED_SCRIPT_SHA),
                      (PREVIOUS_SCRIPT,PREVIOUS_SCRIPT_SHA)):
        require(digest(ROOT/path)==sha,f"Input script changed before import: {path}")
    from scripts import evaluate_external_campaign as e
    from scripts import analyze_external_pooled as a
    from scripts import analyze_external_run_variability as v
    head=e.git("rev-parse","HEAD")
    require(e.git("rev-parse","HEAD^")==PARENT and head==e.git("rev-parse","origin/main"), "Expected synchronized A5.8.2 closure")
    require(set(e.git("diff","--name-only","HEAD^","HEAD").splitlines())=={PREVIOUS_SCRIPT,PREVIOUS_REPORT},"Wrong closure artifacts")
    own=Path(__file__).resolve()
    rel=own.relative_to(e.ROOT).as_posix()
    script_sha=e.sha(own)
    require(e.git("status","--porcelain","--untracked-files=all")==f"?? {rel}","Unexpected working tree changes")
    output=e.BASE/"analysis/03_paired_gains.json"
    require(not output.exists() and not output.with_suffix(".json.tmp").exists(),"Output already exists")
    p=e.load_protocol()
    e.verify_protected(p)
    inputs={}
    def verify(path,sha):
        e.unchanged_tracked(path)
        require(e.sha(path)==sha,f"Input changed: {path}")
        inputs[path]=sha
    verify(e.ROOT/PREVIOUS_SCRIPT,PREVIOUS_SCRIPT_SHA)
    verify(e.ROOT/PREVIOUS_REPORT,PREVIOUS_REPORT_SHA)
    previous=e.read_envelope(e.ROOT/PREVIOUS_REPORT,committed=True)
    require(e.payload_hash(previous)==PREVIOUS_PAYLOAD_SHA and previous["revision"]=="A5.8.2" and previous["status"]=="PASS", "Variability report identity mismatch")
    for name,sha in previous["source_hashes"].items():
        verify(e.ROOT/name,sha)
    for path,sha in ((e.PROTOCOL,e.PROTOCOL_SHA),(e.SCRIPT,EVALUATOR_SHA),(e.BINDING,a.BINDING_SHA),(e.PREFLIGHT,a.PREFLIGHT_SHA),
                     (e.ROOT/v.SCRIPT_REL,POOLED_SCRIPT_SHA),(e.ROOT/v.POOLED_REL,v.POOLED_REPORT_SHA)):
        verify(path,sha)
    pooled=e.read_envelope(e.ROOT/v.POOLED_REL,committed=True)
    require(e.payload_hash(pooled)==v.POOLED_PAYLOAD_SHA and pooled["status"]=="PASS", "Pooled report identity mismatch")
    reports={}
    for mode,hashes in (("qualification",a.QUAL_HASHES),("full",a.FULL_HASHES)):
        require(tuple(hashes)==e.RUNS and {x.name for x in (e.BASE/mode).iterdir()}=={f"{r}.json" for r in e.RUNS},"Unexpected source inventory")
        for run,sha in hashes.items():
            path=e.result_path(mode,run)
            verify(path,sha)
            q=e.read_envelope(path,committed=True)
            mask=a.QUAL_MASK if mode=="qualification" else e.run_entry(p,run)["ordered_binary_mask_sha256"]
            e.validate_result(q,p,mode,run,a.BINDING_SHA,EVALUATOR_SHA,mask)
            if mode=="full":
                reports[run]=q
            print(f"PASS: {mode} {run}")
    counts=(sum(q["num_samples"] for q in reports.values()),sum(q["normal_prediction_count"] for q in reports.values()),sum(len(q["rows"]) for q in reports.values()))
    require(counts==(86805,868050,60),"Campaign count mismatch")
    rows,summary=a.aggregate(reports,e)
    require(v.compare(rows,pooled["pooled_rows"]) and v.compare(summary,pooled["architecture_summary"]),"Pooled revalidation failed")
    require(all(v.compare(value,previous[key]) for key,value in v.summarize(reports,e).items()),"Variability revalidation failed")
    tests=selftest()
    result=analyze(reports,rows,e)
    for path,sha in inputs.items():
        e.unchanged_tracked(path)
        require(e.sha(path)==sha,f"Input changed during analysis: {path}")
    e.verify_protected(p)
    require(e.sha(own)==script_sha and e.git("rev-parse","HEAD")==head and e.git("rev-parse","origin/main")==head
            and e.git("status","--porcelain","--untracked-files=all")==f"?? {rel}","Repository changed during analysis")
    payload=dict(schema="scaleformer_external_paired_gains_v1",revision="A5.8.3",status="PASS",git_baseline=head,
                 analysis_script_sha256=script_sha,protocol_sha256=e.PROTOCOL_SHA,
                 source_hashes={path.relative_to(e.ROOT).as_posix(): sha for path,sha in inputs.items()},
                 num_runs=6,num_samples=counts[0],normal_prediction_count=counts[1],source_result_rows=counts[2],
                 paired_rule=p["analysis"]["paired_gain"],
                 gain_definition="Baseline dB minus SCALE-Former dB; positive is a win, zero a tie, negative a loss. Reduction is 100*(1-10^(-gain/10)); reduction of mean gain is geometric-mean ratio reduction, not arithmetic mean per-record error reduction.",
                 comparison_scope="Run-level: same measurement run and nominal training seed; interpolation reused for all three seeds. Pooled: same seed using energy-weighted campaign scores. Descriptive only; no independent-trial or individual-record win claim.",
                 **result,synthetic_checks_passed=tests,training_performed=False,inference_performed=False,
                 external_normalization_fitted=False,raw_external_files_rehashed=False,interpretation=p["analysis"]["interpretation"])
    e.publish(output,payload)
    for label in ("all_run_seed_summary","pooled_baseline_summary"):
        for r in result[label]:
            m=r["missing"]
            print(f"{label} {r['baseline']}: gain={m['mean_gain_db']:.9f} dB | W/T/L={m['wins']}/{m['ties']}/{m['losses']}")
    print(f"PASS: 54 run/seed pairs, 9 pooled pairs; {tests} synthetic checks")
    print("Result SHA-256:",e.sha(output))
    print("Payload SHA-256:",e.payload_hash(payload))
    print("A5.8.3 PAIRED CHECKPOINT IMPROVEMENT ANALYSIS: PASSED")


if __name__=="__main__":
    main()
