"""A5.8.2: descriptive per-run and training-seed variability, CPU-only."""
from __future__ import annotations

import hashlib
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE_PARENT = "85f146a811a23877613a0f7ff88041977075b3f5"
EVALUATOR_SHA = "59ED45A4586F864BFB3D0341CDFA25DA5CD6425F1745E3B018EFDD6DF5C14F25"
POOLED_SCRIPT_SHA = "1C1AFEA4EA0460526EBB2308D0B39A8E5E694613940E15D9CD55163FC695DD41"
POOLED_REPORT_SHA = "7CA86F804EFA511D4A15C4BCC1443201AEC46DB7C2EAC87BD4821DB2CC23D080"
POOLED_PAYLOAD_SHA = "0C97A73B969DCE3FE0D5E153BBD68157E046613BFD991C43E3AE99EA03184A59"
POOLED_REL = "results/revision_a5/analysis/01_pooled_campaign.json"
SCRIPT_REL = "scripts/analyze_external_pooled.py"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def describe(values, expected_n):
    values = tuple(values)
    require(len(values) == expected_n and expected_n > 0
            and all(math.isfinite(v) for v in values), "Invalid descriptive group")
    return dict(mean_db=st.mean(values), sample_sd_db=st.stdev(values) if len(values) > 1 else None,
                min_db=min(values), max_db=max(values))


def compare(a, b):
    """Numeric comparison of identical structures, allowing platform-level rounding."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(compare(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(compare(x, y) for x, y in zip(a, b))
    if type(a) is float and type(b) is float:
        return math.isclose(a, b, rel_tol=0., abs_tol=1e-10)
    return type(a) is type(b) and a == b


def summarize(reports, e):
    require(tuple(reports) == e.RUNS, "Incomplete or unordered run schedule")
    indexed = {}
    per_run_checkpoint = []
    per_run_architecture = []
    for run, q in reports.items():
        e.validate_rows(q["rows"], "full")
        require(q["num_samples"] == e.COUNTS[e.RUNS.index(run)], "Wrong run count")
        index = {(r["method"], r["training_seed"]): r for r in q["rows"]}
        indexed[run] = index
        for method, seed in e.KEYS:
            source = index[(method, seed)]
            per_run_checkpoint.append(dict(run=run, num_samples=q["num_samples"], method=method,
                training_seed=seed, **{m+"_nmse_db": source[m+"_nmse_db"] for m in e.METRICS}))
        for method in e.METHODS:
            keys = [k for k in e.KEYS if k[0] == method]
            row = dict(run=run, num_samples=q["num_samples"], method=method,
                       training_seeds=[k[1] for k in keys if k[1] is not None],
                       num_configurations=len(keys))
            for metric in e.METRICS:
                row[metric] = describe([index[k][metric+"_nmse_db"] for k in keys], len(keys))
            per_run_architecture.append(row)
    across_run_checkpoint = []
    for method, seed in e.KEYS:
        row = dict(method=method, training_seed=seed, num_runs=len(e.RUNS))
        for metric in e.METRICS:
            row[metric] = describe([indexed[r][(method,seed)][metric+"_nmse_db"] for r in e.RUNS], len(e.RUNS))
        across_run_checkpoint.append(row)
    across_run_architecture = []
    for method in e.METHODS:
        row = dict(method=method, num_runs=len(e.RUNS))
        group = [r for r in per_run_architecture if r["method"] == method]
        for metric in e.METRICS:
            values = [r[metric]["mean_db"] for r in group]
            row[metric] = describe(values, len(e.RUNS))
            # Cross-check equal-run/equal-seed averaging, not energy-weighted pooling.
            seed_means = [r[metric]["mean_db"] for r in across_run_checkpoint if r["method"] == method]
            require(math.isclose(row[metric]["mean_db"], st.mean(seed_means), rel_tol=0., abs_tol=1e-10),
                    "Run/seed averaging identity failed")
        across_run_architecture.append(row)
    require(tuple(map(len, (per_run_checkpoint, per_run_architecture, across_run_checkpoint,
                           across_run_architecture))) == (60,24,10,4), "Wrong output counts")
    return dict(per_run_checkpoint=per_run_checkpoint, per_run_architecture=per_run_architecture,
                across_run_checkpoint=across_run_checkpoint, across_run_architecture=across_run_architecture)


def selftest():
    require(describe([1.,2.,3.],3) == dict(mean_db=2.,sample_sd_db=1.,min_db=1.,max_db=3.), "SD test")
    require(describe([-7.],1)["sample_sd_db"] is None, "Single configuration test")
    require(describe([3.,1.,2.],3) == describe([1.,2.,3.],3), "Order test")
    require(describe([-3.,-3.,-3.],3)["sample_sd_db"] == 0., "Constant test")
    for v,n in (([],1), ([1.,2.],3), ([math.nan],1), ([math.inf],1)):
        try:
            describe(v,n)
        except RuntimeError:
            continue
        raise RuntimeError("Invalid descriptive group accepted")
    return 8


def main():
    require(digest(ROOT / "scripts/evaluate_external_campaign.py") == EVALUATOR_SHA, "Evaluator changed before import")
    require(digest(ROOT / SCRIPT_REL) == POOLED_SCRIPT_SHA, "Pooled implementation changed before import")
    from scripts import evaluate_external_campaign as e
    from scripts import analyze_external_pooled as a
    head = e.git("rev-parse", "HEAD")
    require(e.git("rev-parse", "HEAD^") == BASELINE_PARENT, "Expected direct A5.8.1 closure commit")
    require(set(e.git("diff", "--name-only", "HEAD^", "HEAD").splitlines()) == {SCRIPT_REL,POOLED_REL},
            "Unexpected A5.8.1 closure artifacts")
    require(head == e.git("rev-parse", "origin/main"), "Unsynchronized repository")
    own = Path(__file__).resolve()
    own_rel = own.relative_to(e.ROOT).as_posix()
    require(e.git("status", "--porcelain", "--untracked-files=all") == f"?? {own_rel}", "Unexpected working tree changes")
    script_sha = e.sha(own)
    output = e.BASE / "analysis/02_run_variability.json"
    require(not output.exists() and not output.with_suffix(".json.tmp").exists(), "Output already exists")
    p = e.load_protocol()
    e.verify_protected(p)
    inputs = {}
    def verify(path, expected):
        e.unchanged_tracked(path)
        require(e.sha(path) == expected, f"Changed input: {path}")
        inputs[path] = expected
    for path, expected in ((e.PROTOCOL,e.PROTOCOL_SHA),(e.SCRIPT,EVALUATOR_SHA),(e.BINDING,a.BINDING_SHA),
                           (e.PREFLIGHT,a.PREFLIGHT_SHA),(e.ROOT/SCRIPT_REL,POOLED_SCRIPT_SHA),
                           (e.ROOT/POOLED_REL,POOLED_REPORT_SHA)):
        verify(path,expected)
    pooled = e.read_envelope(e.ROOT/POOLED_REL, committed=True)
    require(e.payload_hash(pooled) == POOLED_PAYLOAD_SHA and pooled["status"] == "PASS"
            and pooled["revision"] == "A5.8.1" and pooled["analysis_script_sha256"] == POOLED_SCRIPT_SHA,
            "Pooled report identity mismatch")
    reports = {}
    for mode, hashes in (("qualification",a.QUAL_HASHES),("full",a.FULL_HASHES)):
        require(tuple(hashes) == e.RUNS and {x.name for x in (e.BASE/mode).iterdir()} == {f"{r}.json" for r in e.RUNS},
                "Unexpected source inventory")
        for run, expected in hashes.items():
            path = e.result_path(mode,run)
            verify(path,expected)
            q = e.read_envelope(path,committed=True)
            mask = a.QUAL_MASK if mode == "qualification" else e.run_entry(p,run)["ordered_binary_mask_sha256"]
            e.validate_result(q,p,mode,run,a.BINDING_SHA,EVALUATOR_SHA,mask)
            if mode == "full":
                reports[run] = q
            print(f"PASS: {mode} {run}")
    counts = (sum(q["num_samples"] for q in reports.values()),sum(q["normal_prediction_count"] for q in reports.values()),sum(len(q["rows"]) for q in reports.values()))
    require(counts == (86805,868050,60), "Campaign count mismatch")
    check_rows, check_summary = a.aggregate(reports,e)
    require(compare(check_rows,pooled["pooled_rows"]) and compare(check_summary,pooled["architecture_summary"]), "Pooled result revalidation failed")
    tests = selftest()
    results = summarize(reports,e)
    for path,expected in inputs.items():
        e.unchanged_tracked(path)
        require(e.sha(path) == expected, f"Input changed during analysis: {path}")
    e.verify_protected(p)
    require(e.sha(own) == script_sha and e.git("rev-parse","HEAD") == head
            and e.git("rev-parse","origin/main") == head
            and e.git("status","--porcelain","--untracked-files=all") == f"?? {own_rel}", "Repository changed during analysis")
    payload = dict(schema="scaleformer_external_run_variability_v1",revision="A5.8.2",status="PASS",
                   git_baseline=head,analysis_script_sha256=script_sha,
                   protocol_sha256=e.PROTOCOL_SHA,evaluator_sha256=EVALUATOR_SHA,
                   pooled_report_sha256=POOLED_REPORT_SHA,pooled_payload_sha256=POOLED_PAYLOAD_SHA,
                   source_hashes={path.relative_to(e.ROOT).as_posix(): h for path,h in inputs.items()},
                   num_runs=6,num_samples=counts[0],normal_prediction_count=counts[1],source_result_rows=counts[2],
                   run_level_rule=p["analysis"]["run_level_summary"],architecture_rule=p["analysis"]["architecture_summary"],
                   variability_definition="Within-run SD across three training seeds; across-run SD across six run scores or six run architecture means. Sample SD, descriptive only. Interpolation has no training-seed SD.",
                   **results,pooled_architecture_reference=pooled["architecture_summary"],synthetic_checks_passed=tests,
                   training_performed=False,inference_performed=False,external_normalization_fitted=False,raw_external_files_rehashed=False,
                   interpretation=p["analysis"]["interpretation"])
    e.publish(output,payload)
    for r in results["across_run_architecture"]:
        print(f"{r['method']:14s} unweighted missing={r['missing']['mean_db']:.9f} run SD={r['missing']['sample_sd_db']:.9f}")
    print("PASS: 60 run/checkpoint rows, 24 run/architecture rows, 10 across-run checkpoint rows, 4 across-run architecture rows")
    print(f"PASS: {tests} synthetic checks")
    print("Result SHA-256:",e.sha(output))
    print("Payload SHA-256:",e.payload_hash(payload))
    print("A5.8.2 RUN AND TRAINING-SEED VARIABILITY: PASSED")


if __name__ == "__main__":
    main()
