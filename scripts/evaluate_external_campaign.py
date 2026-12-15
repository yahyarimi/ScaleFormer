"""A5.5.2: frozen external CSI evaluation, with separate authorization gates.

This module imports only standard-library modules until a committed review
binding (and, for full evaluation, committed qualification evidence) passes.
Preflight never loads a model or runs inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/revision_a5"
PROTOCOL = BASE / "frozen_external_protocol.json"
PROTOCOL_SHA = "7870E9EE6A071343A72EE2186C1A5FA78639BD1615FAEC23C8B87A14CD5912CA"
FREEZE_SHA = "3585C7CD7F73E6FE299695668F3ACB0D720254B89DC3D9E9C77A770825E88022"
SCRIPT = Path(__file__).resolve()
BINDING = BASE / "evaluator_binding.json"
PREFLIGHT = BASE / "validation/evaluator_preflight.json"
RUNS = ("0152", "0153", "0154", "0155", "0157", "0158")
COUNTS = (13496, 14297, 15233, 16137, 14511, 13131)
SEEDS = (7, 42, 123)
METHODS = ("interpolation", "cnn", "transformer", "scaleformer")
KEYS = [("interpolation", None)] + [(m, s) for m in METHODS[1:] for s in SEEDS]
METRICS = ("full", "missing")
SCHEMA = "scaleformer_external_run_v1"
TOL = 1e-6


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest().upper()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def payload_hash(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest().upper()


def git(*args):
    return subprocess.check_output(["git", "--no-pager", *args],
                                   cwd=ROOT, encoding="utf-8").strip()


def committed_json(path):
    rel = path.relative_to(ROOT).as_posix()
    raw = subprocess.check_output(["git", "cat-file", "blob", f"HEAD:{rel}"], cwd=ROOT)
    value = read_json(path)
    require(json.loads(raw.decode("utf-8-sig")) == value,
            f"Working JSON differs from committed JSON: {rel}")
    return value


def unchanged_tracked(path):
    rel = path.relative_to(ROOT).as_posix()
    require(git("ls-files", "--", rel) == rel, f"File not tracked: {rel}")
    require(not git("status", "--porcelain", "--", rel), f"Tracked input changed: {rel}")


def verify_record(record):
    path = ROOT / record["path"]
    require(path.is_file() and path.stat().st_size == record["bytes"],
            f"Missing or changed file size: {path}")
    require(sha(path) == record["sha256"], f"SHA-256 mismatch: {path}")


def storage_check():
    free = shutil.disk_usage(ROOT).free
    require(free >= 5 * 1024**3, "Disk storage below frozen 5 GiB reserve")
    return free


def load_protocol():
    require(sha(PROTOCOL) == PROTOCOL_SHA, "Frozen protocol changed")
    p = committed_json(PROTOCOL)
    require(p["experiment_id"] == "SCALEFORMER_REVISION_A5_EXTERNAL_V1"
            and p["status"] == "DESIGN_FROZEN_BEFORE_EXTERNAL_INFERENCE",
            "Unexpected frozen experiment")
    require(tuple(r["run"] for r in p["dataset"]["runs"]) == RUNS
            and tuple(r["records"] for r in p["dataset"]["runs"]) == COUNTS
            and p["dataset"]["records"] == sum(COUNTS) == 86805,
            "External run schedule mismatch")
    require(tuple(p["models"]["methods"]) == METHODS
            and tuple(p["models"]["training_seeds"]) == SEEDS
            and len(p["models"]["checkpoints"]) == 9, "Model schedule mismatch")
    e, m = p["execution"], p["mask"]
    require(e["device"] == "cuda:0" and e["batch_size"] == 8
            and e["num_workers"] == 0 and e["pin_memory"] is True
            and e["drop_last"] is False and e["shuffle"] is False
            and e["learned_autocast"] == "float16"
            and e["interpolation_precision"] == "float32"
            and e["metric_device"] == "cpu" and e["metric_input_precision"] == "float32",
            "Runtime design mismatch")
    require(m["base_seed"] == 42 and m["pattern"] == "random"
            and m["requested_density"] == .05 and m["observed_subcarriers"] == 51
            and m["sequence_restarts_each_run"] is True, "Mask design mismatch")
    require(e["cuda_process_memory_fraction_limit"] == .75
            and e["minimum_cuda_free_bytes_before_model_loading"] == 536870912
            and e["minimum_storage_gib"] == 5 and e["inference_mode"] is True
            and p["metrics"]["max_observed_error"] == TOL
            and p["metrics"]["denominator_match_rel_tol"] == 1e-12
            and p["metrics"]["denominator_match_abs_tol"] == 1e-12,
            "Safety or metric design mismatch")
    require(p["qualification"]["samples_per_run"] == 16
            and p["qualification"]["normal_prediction_count"] == 960,
            "Qualification design mismatch")
    require(all(v is False for v in p["restrictions"].values()), "Restriction mismatch")
    return p


def verify_protected(p):
    require(sha(PROTOCOL) == PROTOCOL_SHA, "Protocol changed")
    freeze = ROOT / "scripts/freeze_external_protocol.py"
    require(sha(freeze) == FREEZE_SHA, "Freeze implementation changed")
    records = p["protected_input_fingerprints"]
    require(len(records) == len({r["path"] for r in records}) == 79,
            "Protected inventory mismatch")
    for r in records:
        verify_record(r)
    storage_check()
    print("PASS: 79 protected fingerprints, frozen protocol and freeze script", flush=True)


def run_entry(p, run):
    return next(r for r in p["dataset"]["runs"] if r["run"] == run)


def result_path(mode, run):
    return BASE / mode / f"{run}.json"


def publish(path, payload):
    """Atomic no-overwrite publication on NTFS; preserve interrupted temp files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    require(not path.exists() and not tmp.exists(), f"Existing result or temp file: {path}")
    with tmp.open("x", encoding="utf-8", newline="\n") as f:
        json.dump({"payload": payload, "payload_sha256": payload_hash(payload)},
                  f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp, path)
    tmp.unlink()


def read_envelope(path, committed=False):
    value = committed_json(path) if committed else read_json(path)
    p = value["payload"]
    require(value["payload_sha256"] == payload_hash(p), f"Invalid result digest: {path}")
    return p


def db_value(n, d):
    return 10 * math.log10(max(n / max(d, 1e-15), 1e-15))


def validate_rows(rows, mode):
    require(len(rows) == len(KEYS), "Wrong row count")
    require({(r["method"], r["training_seed"]) for r in rows} == set(KEYS),
            "Duplicate or missing method/seed result")
    for row in rows:
        err = row["max_observed_error"]
        require(math.isfinite(err) and 0 <= err <= TOL, "Observed error violation")
        for metric in METRICS:
            n, d, db = (row[f"{metric}_numerator"], row[f"{metric}_denominator"],
                        row[f"{metric}_nmse_db"])
            require(all(math.isfinite(v) for v in (n, d, db)) and n >= 0 and d > 0,
                    "Invalid metric moments")
            require(abs(db - db_value(n, d)) <= 1e-9, "Inconsistent NMSE")
        require(row["missing_denominator"] <= row["full_denominator"],
                "Missing reference energy exceeds full reference energy")
        if mode == "qualification":
            cf = row["max_counterfactual_prediction_difference"]
            pos = row["max_positive_control_observed_error"]
            delta = row["min_positive_control_prediction_change"]
            require(math.isfinite(cf) and 0 <= cf <= TOL, "Counterfactual failure")
            require(math.isfinite(pos) and 0 <= pos <= TOL, "Positive control error")
            require(math.isfinite(delta) and delta >= .99, "Positive control did not respond")
    for metric in METRICS:
        ref = rows[0][f"{metric}_denominator"]
        require(all(math.isclose(r[f"{metric}_denominator"], ref,
                    rel_tol=1e-12, abs_tol=1e-12) for r in rows),
                "Reference energy differs across methods")


def synthetic_selftest():
    rows = []
    for m, seed in KEYS:
        row = dict(method=m, training_seed=seed, max_observed_error=0.,
                   max_counterfactual_prediction_difference=0.,
                   max_positive_control_observed_error=0.,
                   min_positive_control_prediction_change=1.)
        for metric, d in (("full", 100.), ("missing", 95.)):
            row.update({f"{metric}_numerator": 1., f"{metric}_denominator": d,
                        f"{metric}_nmse_db": db_value(1., d)})
        rows.append(row)
    validate_rows(rows, "qualification")
    validate_rows(rows, "full")
    failures = [
        ("duplicate keys", lambda x: x.__setitem__(1, x[0].copy())),
        ("observed error", lambda x: x[0].update(max_observed_error=1e-3)),
        ("wrong dB", lambda x: x[0].update(full_nmse_db=0.)),
        ("denominator mismatch", lambda x: x[0].update(full_denominator=200.,
                                                   full_nmse_db=db_value(1., 200.))),
        ("leakage", lambda x: x[0].update(max_counterfactual_prediction_difference=1.)),
        ("positive control", lambda x: x[0].update(min_positive_control_prediction_change=0.)),
    ]
    for name, mutate in failures:
        sample = json.loads(json.dumps(rows))
        mutate(sample)
        try:
            validate_rows(sample, "qualification")
        except RuntimeError:
            print(f"PASS: synthetic negative control rejected: {name}", flush=True)
        else:
            raise RuntimeError(f"Negative control was accepted: {name}")
    return len(failures)


def preflight(p):
    require(not PREFLIGHT.exists(), "Preflight report already exists")
    require(git("rev-parse", "HEAD") == git("rev-parse", "origin/main"),
            "Repository not synchronized")
    unchanged_tracked(PROTOCOL)
    unchanged_tracked(ROOT / "scripts/freeze_external_protocol.py")
    verify_protected(p)
    for entry in p["dataset"]["runs"]:
        path = ROOT / entry["path"]
        require(path.is_file() and path.stat().st_size == entry["bytes"],
                f"External file size mismatch: {entry['run']}")
    negatives = synthetic_selftest()
    report = dict(revision="A5.5.2", status="IMPLEMENTATION_PREFLIGHT_PASSED",
                  git_baseline=git("rev-parse", "HEAD"),
                  protocol_sha256=PROTOCOL_SHA, evaluator_sha256=sha(SCRIPT),
                  verified_protected_fingerprints=79, external_run_sizes_verified=6,
                  synthetic_negative_controls_passed=negatives,
                  model_loaded=False, model_inference_performed=False,
                  training_performed=False, external_evaluation_authorized=False)
    with PREFLIGHT.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report, indent=2))
    print("Report SHA-256:", sha(PREFLIGHT))
    print("A5.5.2 IMPLEMENTATION PREFLIGHT: PASSED")


def require_binding():
    """No project/ML imports are allowed before this gate."""
    require(BINDING.is_file(), "LOCKED: committed evaluator review binding required")
    require(not git("status", "--porcelain"), "Runtime requires clean working tree")
    require(git("rev-parse", "HEAD") == git("rev-parse", "origin/main"),
            "Runtime requires synchronized repository")
    unchanged_tracked(SCRIPT)
    unchanged_tracked(BINDING)
    unchanged_tracked(PREFLIGHT)
    b = committed_json(BINDING)
    require(b["status"] == "EVALUATOR_REVIEWED_QUALIFICATION_AUTHORIZED"
            and b["protocol_sha256"] == PROTOCOL_SHA
            and b["evaluator_sha256"] == sha(SCRIPT)
            and b["preflight_sha256"] == sha(PREFLIGHT)
            and b["full_evaluation_authorized"] is False, "Invalid review binding")
    pf = committed_json(PREFLIGHT)
    require(pf["status"] == "IMPLEMENTATION_PREFLIGHT_PASSED"
            and pf["evaluator_sha256"] == b["evaluator_sha256"]
            and pf["protocol_sha256"] == PROTOCOL_SHA,
            "Preflight binding mismatch")
    return sha(BINDING)


def validate_result(payload, p, mode, run, binding_sha, evaluator_sha, mask_sha):
    entry = run_entry(p, run)
    n = 16 if mode == "qualification" else entry["records"]
    expected = dict(schema=SCHEMA, status="PASS", mode=mode, run=run,
                    protocol_sha256=PROTOCOL_SHA, evaluator_sha256=evaluator_sha,
                    binding_sha256=binding_sha, raw_file_sha256=entry["sha256"],
                    num_samples=n, normal_prediction_count=n * len(KEYS),
                    ordered_binary_mask_sha256=mask_sha, observed_subcarriers=51,
                    runtime=p["execution"]["runtime_reference"],
                    training_performed=False, external_normalization_fitted=False,
                    model_state_unchanged=True)
    for k, v in expected.items():
        require(payload.get(k) == v, f"Saved result mismatch: {run}/{k}")
    validate_rows(payload["rows"], mode)
    require(math.isfinite(payload["elapsed_seconds"]) and payload["elapsed_seconds"] >= 0,
            "Invalid elapsed time")
    total = payload["total_gpu_memory_bytes"]
    allocated, reserved = payload["peak_gpu_allocated_bytes"], payload["peak_gpu_reserved_bytes"]
    require(all(type(x) is int for x in (total, allocated, reserved))
            and 0 < allocated <= reserved <= int(total * .75),
            "GPU allocator memory requirement violated")
    if mode == "qualification":
        require(payload["counterfactual_prediction_count"] == n * len(KEYS)
                and payload["positive_control_prediction_count"] == n * len(KEYS)
                and payload["missing_reference_changed"] is True
                and payload["counterfactual_observed_inputs_identical"] is True
                and payload["counterfactual_mask_inputs_identical"] is True,
                "Incomplete qualification controls")
    else:
        require(payload["counterfactual_prediction_count"] == 0
                and payload["positive_control_prediction_count"] == 0,
                "Unexpected full-evaluation controls")
    return payload


def expected_prefix_digest(torch, make_mask, count):
    h = hashlib.sha256()
    for i in range(count):
        mask = make_mask(32, 1024, .05, pattern="random", seed=42+i)
        h.update(mask.unsqueeze(0).to(torch.uint8).contiguous().numpy().tobytes())
    return h.hexdigest().upper()


def state_digest(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        a = tensor.detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(a.dtype).encode("ascii"))
        h.update(str(tuple(a.shape)).encode("ascii"))
        h.update(a.numpy().tobytes())
    return h.hexdigest().upper()


def validate_batch(torch, batch, processed, make_mask, mode):
    require(set(batch) == {"observed", "target", "mask", "sample_index"},
            "Unexpected adapter fields")
    obs, target, mask = batch["observed"], batch["target"], batch["mask"]
    n = target.shape[0]
    require(0 < n <= 8 and tuple(target.shape) == (n,2,32,1024)
            and obs.shape == target.shape and tuple(mask.shape) == (n,1,32,1024),
            "Invalid tensor shapes")
    require(obs.dtype == target.dtype == mask.dtype == torch.float32
            and all(x.device.type == "cpu" for x in (obs,target,mask)),
            "Invalid adapter dtype/device")
    require(torch.equal(batch["sample_index"], torch.arange(processed, processed+n)),
            "Nonsequential indices")
    require(torch.isfinite(target).all().item() and torch.isfinite(obs).all().item(),
            "Nonfinite inputs")
    first = mask[:,0,0,:]
    require(((mask == 0)|(mask == 1)).all().item()
            and torch.equal(mask[:,0], first[:,None,:].expand(-1,32,-1))
            and (first.sum(1)==51).all().item(), "Mask invariant violation")
    require(torch.equal(obs, target * mask), "Observed data does not match masked reference")
    if mode == "qualification":
        for i in range(n):
            expected = make_mask(32,1024,.05,pattern="random",seed=42+processed+i)
            require(torch.equal(mask[i,0], expected), "Qualification mask mismatch")
    return obs,target,mask,n


def prepare(torch, interpolate, obs, mask, device):
    # Deliberately no reference argument: same path for every control.
    observed = obs.to(device, non_blocking=True)
    mask_gpu = mask.to(device, non_blocking=True)
    interpolated = interpolate(observed, mask_gpu)
    require(interpolated.dtype == torch.float32 and torch.isfinite(interpolated).all().item(),
            "Interpolation precision or finiteness violation")
    return observed, mask_gpu, interpolated


def predict(torch, models, key, prepared):
    observed, mask, interpolated = prepared
    if key[0] == "interpolation":
        pred = interpolated
    else:
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            pred = models[key](interpolated, mask)
    require(pred.shape == observed.shape and torch.isfinite(pred).all().item(),
            f"Invalid prediction: {key}")
    idx = mask.expand_as(observed).bool()
    err = (pred[idx] - observed[idx]).abs().max().item()
    require(math.isfinite(err) and err <= TOL, f"Observed preservation failed: {key}, {err}")
    return pred, err


def evaluate_run(p, entry, mode, identity, binding_sha, evaluator_sha, expected_digest,
                 models, api, total_gpu):
    torch, DataLoader, ExternalCSIDataset, CSINormalizer, AggregateNMSE, interpolate, make_mask = api
    count = 16 if mode == "qualification" else entry["records"]
    device = torch.device("cuda:0")
    norm_path = ROOT / p["execution"]["normalization"]["path"]
    normalizer = CSINormalizer(norm_path)
    dataset = ExternalCSIDataset(ROOT / entry["path"], norm_path, density=.05,
                                 seed=42, expected_count=entry["records"])
    require(len(dataset) == entry["records"], "Dataset count mismatch")
    loader = DataLoader(dataset,batch_size=8,num_workers=0,pin_memory=True,
                        drop_last=False,shuffle=False)
    accum = {k:{m:AggregateNMSE(missing_only=(m=="missing")) for m in METRICS} for k in KEYS}
    errors = dict.fromkeys(KEYS, 0.)
    differences = dict.fromkeys(KEYS, 0.)
    pos_errors = dict.fromkeys(KEYS, 0.)
    pos_deltas = dict.fromkeys(KEYS, float("inf"))
    before = {k:state_digest(m) for k,m in models.items()}
    digest = hashlib.sha256()
    processed = 0
    # Peak statistics were reset immediately before checkpoint loading.
    start = time.perf_counter()
    with torch.inference_mode():
        for batch in loader:
            obs,target,mask,n = validate_batch(torch,batch,processed,make_mask,mode)
            digest.update(mask.to(torch.uint8).contiguous().numpy().tobytes())
            prepared = prepare(torch,interpolate,obs,mask,device)
            target_physical = normalizer.denormalize_tensor(target)
            if mode == "qualification":
                observed_idx = mask.expand_as(target).bool()
                perturbed = torch.where(observed_idx,target,target+1.)
                require(torch.isfinite(perturbed).all().item()
                        and (perturbed[~observed_idx]!=target[~observed_idx]).all().item()
                        and torch.equal(perturbed[observed_idx],target[observed_idx]),
                        "Invalid counterfactual reference perturbation")
                cf_obs = perturbed * mask
                cf_mask = mask.clone()
                require(torch.equal(cf_obs,obs) and torch.equal(cf_mask,mask),
                        "Counterfactual changed authorized input")
                cf = prepare(torch,interpolate,cf_obs,cf_mask,device)
                # One predetermined observed real coefficient per sample.
                positive = target.clone()
                indices = mask[:,0,0,:].argmax(dim=1)
                samples = torch.arange(n)
                positive[samples,0,0,indices] += 1.
                pos_obs = positive * mask
                require(not torch.equal(pos_obs,obs), "Positive control input unchanged")
                pos = prepare(torch,interpolate,pos_obs,mask,device)
                samples_gpu, indices_gpu = samples.to(device), indices.to(device)
            for key in KEYS:
                pred, err = predict(torch,models,key,prepared)
                errors[key] = max(errors[key],err)
                pred_physical = normalizer.denormalize_tensor(pred.detach().float().cpu())
                for metric in METRICS:
                    accum[key][metric].update(prediction=pred_physical,
                                               target=target_physical,mask=mask)
                if mode == "qualification":
                    cf_pred,_ = predict(torch,models,key,cf)
                    delta = (cf_pred-pred).abs().max().item()
                    require(math.isfinite(delta) and delta <= TOL,
                            f"Counterfactual invariance failed: {key}: {delta}")
                    differences[key] = max(differences[key],delta)
                    pos_pred,pos_err = predict(torch,models,key,pos)
                    changed = (pos_pred[samples_gpu,0,0,indices_gpu]
                               -pred[samples_gpu,0,0,indices_gpu]).abs().min().item()
                    require(math.isfinite(changed) and changed >= .99,
                            f"Positive control failed: {key}")
                    pos_errors[key] = max(pos_errors[key],pos_err)
                    pos_deltas[key] = min(pos_deltas[key],changed)
                    del cf_pred,pos_pred
                del pred,pred_physical
            processed += n
            require(processed <= count, "Excess sample count")
            if processed % 800 == 0 or processed == count:
                print(f"{entry['run']} {mode}: {processed}/{count}", flush=True)
            if mode == "qualification":
                del cf,pos,perturbed,positive,cf_obs,pos_obs
                if processed == count:
                    break
            del prepared,target_physical
    torch.cuda.synchronize(device)
    require(processed == count and digest.hexdigest().upper() == expected_digest,
            "Processed count or ordered full-mask digest mismatch")
    require(all(not module.training for model in models.values() for module in model.modules()),
            "Model training mode changed")
    require(before == {k:state_digest(m) for k,m in models.items()}, "Model state changed")
    rows = []
    for key in KEYS:
        row = dict(method=key[0],training_seed=key[1],max_observed_error=errors[key])
        for m in METRICS:
            a = accum[key][m]
            row.update({f"{m}_numerator":float(a.numerator),
                        f"{m}_denominator":float(a.denominator),
                        f"{m}_nmse_db":float(a.compute_db())})
        if mode == "qualification":
            row.update(max_counterfactual_prediction_difference=differences[key],
                       max_positive_control_observed_error=pos_errors[key],
                       min_positive_control_prediction_change=pos_deltas[key])
        rows.append(row)
    qual = mode == "qualification"
    payload = dict(schema=SCHEMA,status="PASS",mode=mode,run=entry["run"],
                   protocol_sha256=PROTOCOL_SHA,evaluator_sha256=evaluator_sha,
                   binding_sha256=binding_sha,raw_file_sha256=entry["sha256"],
                   num_samples=processed,normal_prediction_count=processed*len(KEYS),
                   counterfactual_prediction_count=processed*len(KEYS) if qual else 0,
                   positive_control_prediction_count=processed*len(KEYS) if qual else 0,
                   missing_reference_changed=qual,counterfactual_observed_inputs_identical=qual,
                   counterfactual_mask_inputs_identical=qual,
                   ordered_binary_mask_sha256=digest.hexdigest().upper(),
                   observed_subcarriers=51,runtime=identity,model_state_unchanged=True,
                   training_performed=False,external_normalization_fitted=False,rows=rows,
                   elapsed_seconds=time.perf_counter()-start,
                   total_gpu_memory_bytes=int(total_gpu),
                   peak_gpu_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
                   peak_gpu_reserved_bytes=int(torch.cuda.max_memory_reserved(device)))
    return validate_result(payload,p,mode,entry["run"],binding_sha,evaluator_sha,expected_digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight","qualification","full"),required=True)
    parser.add_argument("--run",choices=RUNS)
    args = parser.parse_args()
    os.chdir(ROOT)
    p = load_protocol()
    if args.mode == "preflight":
        require(args.run is None,"Preflight does not accept a run")
        preflight(p)
        return
    require(args.run is not None,"Specify one measurement run")
    binding_sha = require_binding()
    evaluator_sha = sha(SCRIPT)
    verify_protected(p)
    entry = run_entry(p,args.run)
    verify_record(entry)
    print(f"PASS: raw run {args.run} fingerprint",flush=True)
    # Full evaluation requires committed qualification files BEFORE any ML import.
    if args.mode == "full":
        for run in RUNS:
            path = result_path("qualification",run)
            require(path.is_file(),f"LOCKED: missing qualification {run}")
            unchanged_tracked(path)
            q = read_envelope(path,committed=True)
            require(q["status"]=="PASS" and q["binding_sha256"]==binding_sha
                    and q["evaluator_sha256"]==evaluator_sha
                    and q["protocol_sha256"]==PROTOCOL_SHA,
                    f"LOCKED: invalid qualification binding {run}")
        for run in RUNS[:RUNS.index(args.run)]:
            path = result_path("full",run)
            require(path.is_file(),f"LOCKED: preceding full run {run} missing")
            unchanged_tracked(path)
            validate_result(read_envelope(path,committed=True),p,"full",run,
                            binding_sha,evaluator_sha,run_entry(p,run)["ordered_binary_mask_sha256"])
    # Review gate passed. Runtime imports begin only here.
    import torch
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    from torch.utils.data import DataLoader
    from scripts.evaluate_multimask import runtime_identity
    from scripts.evaluate_final_test import load_cnn,load_scaleformer
    from scripts.evaluate_frequency_transformer_test import load_transformer
    from src.data.dichasus import CSINormalizer
    from src.data.dichasus_external import ExternalCSIDataset
    from src.data.masking import make_frequency_mask
    from src.metrics.nmse import AggregateNMSE
    from src.models.interpolation import frequency_linear_interpolate

    require(torch.cuda.is_available() and torch.cuda.current_device()==0,
            "CUDA:0 required; no fallback")
    identity = runtime_identity(torch,tf)
    require(identity==p["execution"]["runtime_reference"],"Frozen runtime identity mismatch")
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(.75,device)
    free,total = torch.cuda.mem_get_info(device)
    require(free>=536870912,"Free GPU memory below frozen threshold")
    prefix = expected_prefix_digest(torch,make_frequency_mask,16)
    if args.mode=="full":
        for run in RUNS:
            validate_result(read_envelope(result_path("qualification",run),committed=True),
                            p,"qualification",run,binding_sha,evaluator_sha,prefix)
    mask_sha = prefix if args.mode=="qualification" else entry["ordered_binary_mask_sha256"]
    path = result_path(args.mode,args.run)
    if path.exists():
        unchanged_tracked(path)
        validate_result(read_envelope(path,committed=True),p,args.mode,args.run,
                        binding_sha,evaluator_sha,mask_sha)
        verify_record(entry)
        verify_protected(p)
        print("PASS: validated existing committed result; no inference repeated")
        return
    require(not path.with_suffix(".json.tmp").exists(),"Interrupted result temp file exists")
    loaders = dict(cnn=load_cnn,transformer=load_transformer,scaleformer=load_scaleformer)
    torch.cuda.reset_peak_memory_stats(device)
    models = {key:loaders[key[0]](key[1],device) for key in KEYS if key[0]!="interpolation"}
    for key,model in models.items():
        require(sum(t.numel() for t in model.parameters())==p["models"]["expected_parameters"][key[0]]
                and all(not m.training for m in model.modules()),f"Invalid model: {key}")
        model.requires_grad_(False)
    api = (torch,DataLoader,ExternalCSIDataset,CSINormalizer,AggregateNMSE,
           frequency_linear_interpolate,make_frequency_mask)
    payload = evaluate_run(p,entry,args.mode,identity,binding_sha,evaluator_sha,mask_sha,
                           models,api,total)
    verify_record(entry)
    verify_protected(p)
    require(sha(SCRIPT)==evaluator_sha and sha(BINDING)==binding_sha,"Evaluator or binding changed")
    require(not git("status","--porcelain"),"Unexpected repository changes during execution")
    publish(path,payload)
    print(f"PASS: {path}")
    print(f"SHA-256: {sha(path)}")
    print(f"A5 EXTERNAL {args.mode.upper()} {args.run}: PASSED")


if __name__ == "__main__":
    main()
