from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'results/revision_a2/frozen_protocol.json'
OUTPUT = ROOT / 'results/revision_a2/assignments'
PROTOCOL_SHA256 = '15117C3C1DABF3BF93F0F589349A21E0C2D3A87AB6AF32703327448C403216E9'
SCHEMA = 'scaleformer_multimask_assignment_v1'
SEEDS = (7, 42, 123)
ADDITIONAL = tuple(100_000_000 + 100_000 * i for i in range(1, 21))
SPLITS = {'val': ('0056', 5220), 'test': ('0057', 5001)}
KEYS = [('interpolation', None)] + [(m, s) for m in ('cnn', 'transformer', 'scaleformer') for s in SEEDS]
METRICS = ('full', 'missing')
SMOKE_SAMPLES = 16


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return json.load(f)


def payload_hash(payload):
    raw = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest().upper()


def verify_integrity(protocol):
    require(sha256_file(PROTOCOL) == PROTOCOL_SHA256, 'Frozen protocol fingerprint mismatch')
    records = (protocol['models']['checkpoints'] + [protocol['evaluation']['normalization']]
               + protocol['dataset']['files'] + protocol['source_fingerprints']
               + protocol['original_result_fingerprints'])
    require(len(records) == 35, f'Unexpected integrity record count: {len(records)}')
    for record in records:
        path = ROOT / record['path']
        require(path.is_file(), f'Missing frozen file: {path}')
        require(path.stat().st_size == record['bytes'], f'Size mismatch: {path}')
        require(sha256_file(path) == record['sha256'], f'SHA-256 mismatch: {path}')
    print(f'PASS: {len(records)} frozen input fingerprints and protocol', flush=True)


def load_protocol():
    require(sha256_file(PROTOCOL) == PROTOCOL_SHA256, 'Frozen protocol fingerprint mismatch')
    p = read_json(PROTOCOL)
    require(p['experiment_id'] == 'SCALEFORMER_REVISION_A2_MULTIMASK_V1', 'Wrong protocol')
    require(tuple(p['mask_protocol']['additional_base_seeds']) == ADDITIONAL, 'Wrong seed schedule')
    require(p['mask_protocol']['primary_reproduction_base_seed'] == 42, 'Wrong primary seed')
    require(tuple(p['models']['training_seeds']) == SEEDS, 'Wrong training seeds')
    require(p['evaluation']['batch_size'] == 8, 'Wrong batch size')
    require(p['evaluation']['learned_model_autocast'] == 'float16', 'Wrong inference precision')
    return p


def csv_rows(name):
    with (ROOT / 'results/csv' / name).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def reproduction_references(split):
    refs = {('interpolation', None): ((-25.8060, -25.5839) if split == 'val' else (-25.7545, -25.5322))}
    if split == 'val':
        for method, filename in [('cnn', 'cnn_validation_3seed.csv'),
                                 ('transformer', 'frequency_transformer_validation_3seed.csv'),
                                 ('scaleformer', 'scaleformer_validation_3seed.csv')]:
            for row in csv_rows(filename):
                refs[(method, int(row['seed']))] = (float(row['full_nmse_db']), float(row['missing_nmse_db']))
    else:
        for row in csv_rows('final_test_0057_per_seed.csv'):
            for method in ('cnn', 'scaleformer'):
                refs[(method, int(row['seed']))] = (float(row[f'{method}_full_nmse_db']), float(row[f'{method}_missing_nmse_db']))
        for row in csv_rows('frequency_transformer_final_test_0057_per_seed.csv'):
            refs[('transformer', int(row['seed']))] = (float(row['full_nmse_db']), float(row['missing_nmse_db']))
    require(set(refs) == set(KEYS), 'Incomplete original reference results')
    return refs


def reproduction_check(rows, split, protocol):
    refs = reproduction_references(split)
    for row in rows:
        key = (row['method'], row['training_seed'])
        tol = protocol['evaluation']['interpolation_reproduction_tolerance_db' if key[0] == 'interpolation' else 'neural_reproduction_tolerance_db']
        for metric, expected in zip(METRICS, refs[key]):
            actual = row[f'{metric}_nmse_db']
            require(abs(actual - expected) <= tol,
                    f'Reproduction failed: {split} {key} {metric}: actual {actual:.8f}, expected {expected:.8f}, tolerance {tol}')


def runtime_identity(torch, tf):
    return {'python': sys.version, 'platform': platform.platform(), 'torch': str(torch.__version__),
            'tensorflow': str(tf.__version__), 'cuda': str(torch.version.cuda),
            'gpu': torch.cuda.get_device_name(0), 'cudnn': torch.backends.cudnn.version(),
            'device_capability': list(torch.cuda.get_device_capability(0)),
            'batch_size': 8, 'learned_precision': 'cuda_fp16_autocast',
            'interpolation_precision': 'float32'}


def path_for(split, mode, base):
    return OUTPUT / split / f'{mode}_{base}.json'


def expected_count(split, mode):
    return SMOKE_SAMPLES if mode == 'smoke' else SPLITS[split][1]


def expected_mask_digest(torch, make_frequency_mask, base, count):
    h = hashlib.sha256()
    for i in range(count):
        row = make_frequency_mask(32, 1024, 0.05, pattern='random', seed=base + i)[0]
        h.update(row.to(torch.uint8).contiguous().numpy().tobytes())
    return h.hexdigest().upper()


def validate_payload(p, split, mode, base, protocol, identity, evaluator_sha, mask_sha):
    expected = {'schema': SCHEMA, 'protocol_sha256': PROTOCOL_SHA256, 'evaluator_sha256': evaluator_sha,
                'runtime': identity, 'split': split, 'run': SPLITS[split][0], 'mode': mode,
                'base_seed': base, 'num_samples': expected_count(split, mode), 'mask_sha256': mask_sha,
                'observed_subcarriers': 51, 'status': 'PASS'}
    for k, v in expected.items():
        require(p.get(k) == v, f'Invalid saved assignment field: {k}')
    rows = p['rows']
    require(isinstance(rows, list) and len(rows) == len(KEYS), 'Wrong result count')
    require({(r['method'], r['training_seed']) for r in rows} == set(KEYS), 'Missing or duplicate result keys')
    for r in rows:
        err = r['max_observed_error']
        require(math.isfinite(err) and 0 <= err <= protocol['evaluation']['maximum_observed_error'], 'Invalid observed error')
        for metric in METRICS:
            n, d, db = (r[f'{metric}_numerator'], r[f'{metric}_denominator'], r[f'{metric}_nmse_db'])
            require(all(math.isfinite(v) for v in (n, d, db)) and n >= 0 and d > 0, 'Invalid metric energy')
            require(abs(db - 10 * math.log10(max(n / max(d, 1e-15), 1e-15))) <= 1e-9, 'NMSE/energy inconsistency')
    for metric in METRICS:
        reference = rows[0][f'{metric}_denominator']
        require(all(math.isclose(r[f'{metric}_denominator'], reference, rel_tol=1e-12, abs_tol=1e-12) for r in rows), 'Target-energy mismatch across methods')
    require(math.isfinite(p['elapsed_seconds']) and p['elapsed_seconds'] >= 0, 'Invalid elapsed time')
    require(isinstance(p['peak_gpu_allocated_bytes'], int) and p['peak_gpu_allocated_bytes'] > 0, 'Invalid GPU memory record')
    if mode == 'reproduce':
        reproduction_check(rows, split, protocol)
    return p


def read_completed(path, **kwargs):
    envelope = read_json(path)
    p = envelope['payload']
    require(envelope['payload_sha256'] == payload_hash(p), f'Corrupted result: {path}')
    return validate_payload(p, **kwargs)


def save_completed(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.exists(), f'Refusing overwrite: {path}')
    tmp = path.with_suffix('.json.tmp')
    require(not tmp.exists(), f'Interrupted temporary file exists: {tmp}; inspect before removing')
    with tmp.open('x', encoding='utf-8', newline='\n') as f:
        json.dump({'payload': payload, 'payload_sha256': payload_hash(payload)}, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    # Atomic publication without replacing an existing result (NTFS supports hard links).
    os.link(tmp, path)
    tmp.unlink()


def evaluate(split, mode, base, protocol, identity, evaluator_sha, mask_sha, models, api):
    torch, DataLoader, DichasusDataset, CSINormalizer, AggregateNMSE, interpolate = api
    count = expected_count(split, mode)
    device = torch.device('cuda:0')
    normalizer = CSINormalizer(ROOT / protocol['evaluation']['normalization']['path'])
    dataset = DichasusDataset(data_root=ROOT / 'data/dichasus_005x', split=split,
                            normalization_path=ROOT / protocol['evaluation']['normalization']['path'],
                            density=0.05, pattern='random', seed=base, shuffle_buffer=0)
    require(len(dataset) == SPLITS[split][1], 'Dataset length mismatch')
    loader = DataLoader(dataset, batch_size=8, num_workers=0, pin_memory=True)
    metrics = {key: {m: AggregateNMSE(missing_only=(m == 'missing')) for m in METRICS} for key in KEYS}
    errors = {key: 0.0 for key in KEYS}
    mask_digest = hashlib.sha256()
    processed = 0
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    print(f'START: {split} / {mode} / base {base} / {count} samples', flush=True)
    with torch.inference_mode():
        for batch in loader:
            target_cpu = batch['target'].float()
            observed_cpu = batch['observed'].float()
            mask_cpu = batch['mask'].float()
            n = target_cpu.shape[0]
            require(tuple(target_cpu.shape) == (n, 2, 32, 1024), 'Target shape mismatch')
            require(observed_cpu.shape == target_cpu.shape and tuple(mask_cpu.shape) == (n, 1, 32, 1024), 'Input shape mismatch')
            require(torch.equal(batch['sample_index'], torch.arange(processed, processed + n)), 'Nonsequential sample indices')
            require(torch.isfinite(target_cpu).all().item() and torch.isfinite(observed_cpu).all().item(), 'Nonfinite CSI')
            require(((mask_cpu == 0) | (mask_cpu == 1)).all().item(), 'Nonbinary mask')
            first = mask_cpu[:, 0, 0, :]
            require(torch.equal(mask_cpu[:, 0], first[:, None, :].expand(-1, 32, -1)), 'Mask not shared across antennas')
            require((first.sum(dim=1) == 51).all().item(), 'Wrong observed frequency count')
            require(torch.equal(observed_cpu, target_cpu * mask_cpu), 'Observed CSI does not match masked reference')
            mask_digest.update(first.to(torch.uint8).contiguous().numpy().tobytes())
            observed = observed_cpu.to(device, non_blocking=True)
            target = target_cpu.to(device, non_blocking=True)
            mask = mask_cpu.to(device, non_blocking=True)
            interpolated = interpolate(observed, mask)
            require(interpolated.dtype == torch.float32, 'Interpolation precision changed')
            target_physical = normalizer.denormalize_tensor(target_cpu)
            observed_index = mask.expand_as(target).bool()
            for key in KEYS:
                if key[0] == 'interpolation':
                    pred = interpolated
                else:
                    with torch.amp.autocast(device_type='cuda', dtype=torch.float16, enabled=True):
                        pred = models[key](interpolated, mask)
                require(pred.shape == target.shape and torch.isfinite(pred).all().item(), f'Invalid prediction: {key}')
                err = (pred[observed_index] - target[observed_index]).abs().max().item()
                require(math.isfinite(err) and err <= protocol['evaluation']['maximum_observed_error'], f'Observed values changed: {key}, error={err}')
                errors[key] = max(errors[key], err)
                pred_physical = normalizer.denormalize_tensor(pred.detach().float().cpu())
                for metric in METRICS:
                    metrics[key][metric].update(prediction=pred_physical, target=target_physical, mask=mask_cpu)
                del pred, pred_physical
            processed += n
            require(processed <= count, 'Unexpected excess samples')
            if processed % 800 == 0 or processed == count:
                print(f'  Processed {processed}/{count}', flush=True)
            if mode == 'smoke' and processed == count:
                break
    torch.cuda.synchronize(device)
    require(processed == count, f'Wrong processed sample count: {processed}')
    require(mask_digest.hexdigest().upper() == mask_sha, 'Actual mask sequence differs from expected sequence')
    rows = []
    for key in KEYS:
        row = {'method': key[0], 'training_seed': key[1], 'max_observed_error': errors[key]}
        for metric in METRICS:
            a = metrics[key][metric]
            row.update({f'{metric}_nmse_db': float(a.compute_db()), f'{metric}_numerator': float(a.numerator), f'{metric}_denominator': float(a.denominator)})
        rows.append(row)
        print(f'  {key[0]:14s} seed={str(key[1]):>4s} missing={row["missing_nmse_db"]:.6f} dB observed_error={errors[key]:.3e}', flush=True)
    payload = {'schema': SCHEMA, 'protocol_sha256': PROTOCOL_SHA256, 'evaluator_sha256': evaluator_sha,
               'runtime': identity, 'split': split, 'run': SPLITS[split][0], 'mode': mode, 'base_seed': base,
               'num_samples': processed, 'mask_sha256': mask_digest.hexdigest().upper(), 'observed_subcarriers': 51,
               'status': 'PASS', 'rows': rows, 'elapsed_seconds': time.perf_counter() - start,
               'peak_gpu_allocated_bytes': int(torch.cuda.max_memory_allocated(device))}
    return validate_payload(payload, split, mode, base, protocol, identity, evaluator_sha, mask_sha)


def main():
    parser = argparse.ArgumentParser(description='Frozen SCALE-Former multiple-mask evaluator')
    parser.add_argument('--split', choices=('val', 'test'), required=True)
    parser.add_argument('--mode', choices=('smoke', 'reproduce', 'full'), required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    protocol = load_protocol()
    verify_integrity(protocol)
    evaluator_sha = sha256_file(Path(__file__))

    import torch
    import tensorflow as tf
    from torch.utils.data import DataLoader
    from scripts.evaluate_final_test import load_cnn, load_scaleformer
    from scripts.evaluate_frequency_transformer_test import load_transformer
    from src.data.dichasus import CSINormalizer, DichasusDataset
    from src.data.masking import make_frequency_mask
    from src.metrics.nmse import AggregateNMSE
    from src.models.interpolation import frequency_linear_interpolate

    require(torch.cuda.is_available(), 'Frozen protocol requires CUDA; no silent CPU fallback')
    require(torch.cuda.current_device() == 0, 'Expected CUDA device 0')
    identity = runtime_identity(torch, tf)
    print(json.dumps(identity, indent=2), flush=True)
    api = (torch, DataLoader, DichasusDataset, CSINormalizer, AggregateNMSE, frequency_linear_interpolate)

    def validation_args(split, mode, base):
        return dict(split=split, mode=mode, base=base, protocol=protocol, identity=identity,
                    evaluator_sha=evaluator_sha, mask_sha=expected_mask_digest(torch, make_frequency_mask, base, expected_count(split, mode)))

    def require_completed(split, mode, base):
        path = path_for(split, mode, base)
        require(path.is_file(), f'Prerequisite missing: {path}')
        return read_completed(path, **validation_args(split, mode, base))

    if args.mode == 'reproduce':
        require_completed(args.split, 'smoke', 42)
    elif args.mode == 'full':
        for split in SPLITS:
            require_completed(split, 'smoke', 42)
            require_completed(split, 'reproduce', 42)
        if args.split == 'test':
            for base in ADDITIONAL:
                require_completed('val', 'full', base)

    bases = ADDITIONAL if args.mode == 'full' else (42,)
    models = None
    for base in bases:
        kwargs = validation_args(args.split, args.mode, base)
        path = path_for(args.split, args.mode, base)
        if path.exists():
            read_completed(path, **kwargs)
            print(f'RESUME: validated existing {path.name}', flush=True)
            continue
        if models is None:
            loaders = {'cnn': load_cnn, 'transformer': load_transformer, 'scaleformer': load_scaleformer}
            models = {(method, seed): loaders[method](seed, torch.device('cuda:0')) for method, seed in KEYS if method != 'interpolation'}
            require(all(not model.training for model in models.values()), 'A model is not in evaluation mode')
            print('PASS: all nine checkpoints loaded in evaluation mode', flush=True)
        payload = evaluate(models=models, api=api, **kwargs)
        verify_integrity(protocol)
        require(sha256_file(Path(__file__)) == evaluator_sha, 'Evaluator modified during execution')
        save_completed(path, payload)
        print(f'PASS: saved {path}', flush=True)
        print(f'  Peak GPU allocated: {payload["peak_gpu_allocated_bytes"] / 2**20:.2f} MiB', flush=True)
    verify_integrity(protocol)
    require(sha256_file(Path(__file__)) == evaluator_sha, 'Evaluator modified during execution')
    print(f'REVISION A2 {args.mode.upper()} {args.split.upper()}: PASSED ({len(bases)} assignment(s))', flush=True)


if __name__ == '__main__':
    main()
