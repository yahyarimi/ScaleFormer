"""A5.8.1: energy-weighted pooled NMSE from committed external reports only."""
from __future__ import annotations

import hashlib
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "85f146a"
EVALUATOR_SHA = "59ED45A4586F864BFB3D0341CDFA25DA5CD6425F1745E3B018EFDD6DF5C14F25"
BINDING_SHA = "CAD225962AEF241BBE0179C491FE2B0EB7F92B5DA0A19637118D24109FE241E5"
PREFLIGHT_SHA = "B95D10CE1F48F659013608D10641DC794A701C91EF9789A8952807DC6407C905"
REFERENCE_SHA = "BA9741873EEDCC9C794D64C117D5DED720C7D73E659829993ED3864DE3A4705C"
QUAL_MASK = "0A444F6F509515F305042CCE27A180985D9653208FD35F7BF5B79B39758F922F"
QUAL_HASHES = {
    "0152": "32377FF81B9B5D9CFE93FC5CC72212EC571BC3BD07BDB83B1652D9E4EB60575C",
    "0153": "6896F663420681EA587644C0086C0E39ED9AB40320C7EFF9FC573208E4EE578D",
    "0154": "B98DE36B771B6672CE10C09ABF10A070A5D40A2D139456F1C05B4F6A59FC3F1D",
    "0155": "96141A5E6123237BD761A55C9EFDD2C82C6332D413B3FD3AF51A06CE36B5FEFF",
    "0157": "07633739D264297BE5B44DDB9DA0F9188EC2B73D6415FC1EF70AD27677FF265C",
    "0158": "CF5CFE87B1537502CE4A1670412A450C6194686C0AD3D4B3AC3AC8EEB32ADCF9",
}
FULL_HASHES = {
    "0152": "12B441106F281A8217DF409C17A2DCB683C67D56DA399BEA3B65ED612FFF214C",
    "0153": "530DA89900C5ED71544651D0D9D92783FA6A241F7055293439849B8B98684F4C",
    "0154": "5B09FF873D281C4DD604C14809914DD3692EFEA5250C879BBF119EB7A2F77E8F",
    "0155": "BE23D5C4685A7C271404D465EC3A27ED8D4B221E5DE1D65C6C13427AC5766188",
    "0157": "6E1713E347A63100D9F29FB158CCD9613398426484F2EA724836DF374F847AF6",
    "0158": "1D399F1D14D3204568F7F482A1862F6ADFAFDF24BFFED90D1865414614A77153",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def pool_moments(pairs):
    """Sum physical error/reference energies, then convert to dB."""
    pairs = tuple(pairs)
    require(pairs and all(math.isfinite(n) and math.isfinite(d) and n >= 0 and d > 0
                          for n, d in pairs), "Invalid energy contributions")
    n = math.fsum(n for n, _ in pairs)
    d = math.fsum(d for _, d in pairs)
    require(math.isfinite(n) and math.isfinite(d) and d > 0, "Invalid pooled energies")
    ratio = n / max(d, 1e-15)
    return n, d, 10 * math.log10(max(ratio, 1e-15))


def selftest():
    pairs = [(1., 10.), (1., 1000.)]
    n, d, db = pool_moments(pairs)
    require((n, d) == (2., 1010.) and math.isclose(db, 10*math.log10(2/1010), abs_tol=1e-12),
            "Unequal-energy test failed")
    require(abs(db - (-10.-30.)/2) > 1., "Incorrect average-dB aggregation")
    require(pool_moments(reversed(pairs)) == (n, d, db), "Order test failed")
    require(pool_moments([(0., 1.)])[2] == -150., "Zero-error floor test failed")
    for bad in ([], [(1., 0.)], [(-1., 1.)], [(math.nan, 1.)]):
        try:
            pool_moments(bad)
        except RuntimeError:
            continue
        raise RuntimeError("Invalid energy accepted")
    return 8


def aggregate(reports, e):
    require(tuple(reports) == e.RUNS, "Incomplete or unordered run inventory")
    indexed = {}
    for run, q in reports.items():
        e.validate_rows(q["rows"], "full")
        require(q["num_samples"] == e.COUNTS[e.RUNS.index(run)], "Sample count changed")
        indexed[run] = {(r["method"], r["training_seed"]): r for r in q["rows"]}
    pooled = []
    for key in e.KEYS:
        row = dict(method=key[0], training_seed=key[1], num_samples=sum(e.COUNTS),
                   num_runs=len(e.RUNS), max_observed_error=max(indexed[run][key]["max_observed_error"] for run in e.RUNS))
        for metric in e.METRICS:
            pairs = [(indexed[run][key][metric+"_numerator"], indexed[run][key][metric+"_denominator"])
                     for run in e.RUNS]
            n, d, db = pool_moments(pairs)
            row.update({metric+"_numerator": n, metric+"_denominator": d,
                        metric+"_nmse_db": db})
        pooled.append(row)
    e.validate_rows(pooled, "full")
    summary = []
    for method in e.METHODS:
        group = [r for r in pooled if r["method"] == method]
        require(len(group) == (1 if method == "interpolation" else 3), "Seed count mismatch")
        row = dict(method=method, num_checkpoints=len(group))
        for metric in e.METRICS:
            values = [r[metric+"_nmse_db"] for r in group]
            row[metric+"_mean_db"] = statistics.mean(values)
            row[metric+"_sample_sd_db"] = statistics.stdev(values) if len(values) > 1 else None
        summary.append(row)
    return pooled, summary


def main():
    require(file_hash(ROOT / "scripts/evaluate_external_campaign.py") == EVALUATOR_SHA,
            "Evaluator fingerprint changed before import")
    from scripts import evaluate_external_campaign as e
    require(e.git("rev-parse", "--short", "HEAD") == BASELINE, "Unexpected analysis baseline")
    require(e.git("rev-parse", "HEAD") == e.git("rev-parse", "origin/main"), "Unsynchronized repository")
    own = Path(__file__).resolve()
    own_rel = own.relative_to(e.ROOT).as_posix()
    require(e.git("status", "--porcelain", "--untracked-files=all") == f"?? {own_rel}",
            "Only the new analysis script may be untracked")
    output = e.BASE / "analysis" / "01_pooled_campaign.json"
    require(not output.exists() and not output.with_suffix(".json.tmp").exists(), "Output already exists")
    script_sha = e.sha(own)
    p = e.load_protocol()
    e.verify_protected(p)
    inputs = {}
    def verify(path, expected):
        e.unchanged_tracked(path)
        require(e.sha(path) == expected, f"Input fingerprint mismatch: {path}")
        inputs[path] = expected
    for path, digest in ((e.PROTOCOL, e.PROTOCOL_SHA), (e.SCRIPT, EVALUATOR_SHA),
                         (e.BINDING, BINDING_SHA), (e.PREFLIGHT, PREFLIGHT_SHA)):
        verify(path, digest)
    ref = e.ROOT / p["analysis"]["in_domain_reference"]["path"]
    require(p["analysis"]["in_domain_reference"]["sha256"] == REFERENCE_SHA, "Reference protocol mismatch")
    verify(ref, REFERENCE_SHA)
    reference = e.read_envelope(ref, committed=True)
    require((reference["status"], reference["run"], reference["split"], reference["mode"],
             reference["base_seed"], reference["num_samples"]) == ("PASS", "0057", "test", "reproduce", 42, 5001),
            "Reference identity mismatch")
    e.validate_rows(reference["rows"], "full")
    reports = {}
    evidence = []
    for mode, hashes in (("qualification", QUAL_HASHES), ("full", FULL_HASHES)):
        require(tuple(hashes) == e.RUNS, "Incomplete evidence schedule")
        require({x.name for x in (e.BASE / mode).iterdir()} == {f"{r}.json" for r in e.RUNS},
                f"Unexpected {mode} inventory")
        for run, digest in hashes.items():
            path = e.result_path(mode, run)
            verify(path, digest)
            q = e.read_envelope(path, committed=True)
            mask = QUAL_MASK if mode == "qualification" else e.run_entry(p, run)["ordered_binary_mask_sha256"]
            e.validate_result(q, p, mode, run, BINDING_SHA, EVALUATOR_SHA, mask)
            if mode == "full":
                reports[run] = q
                evidence.append(dict(run=run, num_samples=q["num_samples"],
                                     file_sha256=digest, payload_sha256=e.payload_hash(q),
                                     path=path.relative_to(e.ROOT).as_posix()))
            print(f"PASS: {mode} {run}")
    counts = (sum(q["num_samples"] for q in reports.values()),
              sum(q["normal_prediction_count"] for q in reports.values()),
              sum(len(q["rows"]) for q in reports.values()))
    require(counts == (86805, 868050, 60), "Campaign counts mismatch")
    tests = selftest()
    pooled, summary = aggregate(reports, e)
    # Recheck inputs and protected artifacts before publishing.
    for path, digest in inputs.items():
        e.unchanged_tracked(path)
        require(e.sha(path) == digest, f"Input changed during analysis: {path}")
    e.verify_protected(p)
    require(e.sha(own) == script_sha, "Analysis implementation changed")
    require(e.git("status", "--porcelain", "--untracked-files=all") == f"?? {own_rel}", "Unexpected repository changes")
    payload = dict(schema="scaleformer_external_pooled_v1", revision="A5.8.1", status="PASS",
                   git_baseline=e.git("rev-parse", "HEAD"), analysis_script_sha256=script_sha,
                   protocol_sha256=e.PROTOCOL_SHA, evaluator_sha256=EVALUATOR_SHA,
                   binding_sha256=BINDING_SHA, preflight_sha256=PREFLIGHT_SHA,
                   qualification_file_hashes=QUAL_HASHES, source_reports=evidence,
                   reference_verified_not_used_for_pooling=dict(path=ref.relative_to(e.ROOT).as_posix(), sha256=REFERENCE_SHA),
                   num_runs=6, num_samples=counts[0], normal_prediction_count=counts[1], source_result_rows=counts[2],
                   pooling_rule=p["analysis"]["pooled_per_checkpoint"], architecture_rule=p["analysis"]["architecture_summary"],
                   pooled_rows=pooled, architecture_summary=summary, synthetic_checks_passed=tests,
                   training_performed=False, inference_performed=False, external_normalization_fitted=False,
                   raw_external_files_rehashed=False, interpretation=p["analysis"]["interpretation"])
    e.publish(output, payload)
    for r in summary:
        print(f"{r['method']:14s} missing={r['missing_mean_db']:.9f} full={r['full_mean_db']:.9f}")
    print(f"PASS: {len(pooled)} pooled rows; {tests} synthetic checks")
    print("Result SHA-256:", e.sha(output))
    print("Payload SHA-256:", e.payload_hash(payload))
    print("A5.8.1 POOLED CAMPAIGN ANALYSIS: PASSED")


if __name__ == "__main__":
    main()
