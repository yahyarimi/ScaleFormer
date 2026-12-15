"""Freeze A5 cross-campaign evaluation before any model loading or inference."""
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path

ROOT = Path.cwd()
OUT = Path('results/revision_a5/frozen_external_protocol.json')
A2 = Path('results/revision_a2/frozen_protocol.json')
CAMPAIGN = Path('results/revision_a5/validation/consolidated_campaign_validation.json')
AUDIT = Path('results/revision_a5/validation/model_input_dependency_audit.json')
INVENTORY = Path('results/revision_a5/acquisition/consolidated_inventory.json')
REFERENCE = Path('results/revision_a2/assignments/test/reproduce_42.json')
COUNTS = {'0152': 13496, '0153': 14297, '0154': 15233,
          '0155': 16137, '0157': 14511, '0158': 13131}
SEEDS = [7, 42, 123]
KEYS = {('interpolation', None)} | {(m, s) for m in ('cnn', 'transformer', 'scaleformer') for s in SEEDS}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest().upper()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def git(*args):
    return subprocess.check_output(['git', '--no-pager', *args], encoding='utf-8').strip()


def payload_hash(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest().upper()


def main():
    require(not OUT.exists(), 'Protocol already exists; refusing overwrite.')
    head = git('rev-parse', 'HEAD')
    require(head == git('rev-parse', 'origin/main'), 'Repository not synchronized.')
    require(git('status', '--porcelain').splitlines() == ['?? scripts/freeze_external_protocol.py'], 'Expected only new freeze script.')
    require(shutil.disk_usage(ROOT).free >= 5 * 1024**3, 'Storage below reserve.')
    expected = {
        str(A2): '15117C3C1DABF3BF93F0F589349A21E0C2D3A87AB6AF32703327448C403216E9',
        str(CAMPAIGN): 'B0C57CDD142686933DD47909A79FFF5186917CD25FFF252A3056F25594A188DA',
        str(AUDIT): '6D2498B157B965C076CBF1AF1B5EC8C41E7B19F72837C22D22CC2E292C29401E',
        str(INVENTORY): '857C2FB2F5CDE1FF3816BFD6A14DD2D197004FAF7009B58207F2FBD82FEC9646',
        'scripts/audit_external_dependencies.py': '2C3964FFCA8CE19C64F9C494DE7CBEA9CA55332BD7DA18716E15FD36A653AF53',
    }
    records = {}
    def bind(path, fingerprint, size=None):
        p = Path(path)
        key = p.as_posix()
        require(p.is_file(), f'Missing protected input: {p}')
        n = p.stat().st_size
        require(size is None or n == size, f'Size mismatch: {p}')
        require(sha(p) == fingerprint, f'SHA-256 mismatch: {p}')
        record = {'path': key, 'bytes': n, 'sha256': fingerprint}
        require(key not in records or records[key] == record, f'Conflicting fingerprint: {p}')
        records[key] = record
    for path, digest in expected.items():
        bind(path, digest)
    a2, campaign, audit, inventory = map(read, (A2, CAMPAIGN, AUDIT, INVENTORY))
    require(campaign['status'] == 'COMPLETE_CAMPAIGN_VALIDATION_PASSED' and campaign['validated_runs'] == 6 and campaign['verified_raw_records'] == campaign['verified_preprocessed_records'] == 86805 and campaign['excluded_records'] == 0 and all(v == 0 for v in campaign['validation_violations'].values()), 'Invalid campaign validation.')
    require(audit['status'] == 'STATIC_DEPENDENCY_AUDIT_PASSED' and audit['model_input_dependency_static_audit_completed'] is True and audit['verified_source_count'] == 32 and audit['verified_checkpoint_count'] == 9 and len(audit['reviewed_batch_paths']) == 12 and len(audit['verified_signatures']) == 5 and len(audit['verified_operations']) == 20, 'Invalid static audit.')
    for evidence in (campaign, audit):
        for field in ('model_loaded', 'model_inference_performed', 'training_performed', 'external_normalization_fitted', 'external_evaluation_authorized'):
            require(evidence[field] is False, f'Unexpected historical action: {field}')
    require(audit['runtime_dependency_qualification_completed'] is False, 'Unexpected runtime qualification.')
    require(audit['consolidated_campaign_sha256'] == sha(CAMPAIGN) and audit['original_protocol_sha256'] == sha(A2), 'Audit provenance mismatch.')
    require(inventory['status'] == 'ACQUISITION_INVENTORY_VERIFIED' and inventory['expected_runs'] == list(COUNTS), 'Inventory mismatch.')
    require(a2['mask_protocol']['primary_reproduction_base_seed'] == 42 and a2['mask_protocol']['observed_subcarriers'] == 51 and a2['mask_protocol']['requested_density'] == 0.05 and a2['models']['training_seeds'] == SEEDS, 'Original masking or training seeds mismatch.')
    ev = a2['evaluation']
    require(ev['batch_size'] == 8 and ev['num_workers'] == 0 and ev['learned_model_autocast'] == 'float16' and ev['interpolation_precision'] == 'float32' and ev['maximum_observed_error'] == 1e-6, 'Original evaluation configuration mismatch.')
    original = a2['models']['checkpoints'] + [ev['normalization']] + a2['dataset']['files'] + a2['source_fingerprints'] + a2['original_result_fingerprints']
    require(len(original) == 35 and audit['checkpoint_fingerprints'] == a2['models']['checkpoints'], 'Original fingerprint inventory mismatch.')
    print('===== 1. PROTECTED SOURCE AND ORIGINAL EXPERIMENT FINGERPRINTS =====', flush=True)
    for item in original:
        bind(item['path'], item['sha256'], item['bytes'])
    for path, digest in audit['source_fingerprints'].items():
        bind(path, digest)
    print('PASS: 35 A2 protected inputs, 32 reviewed sources, 9 checkpoints (overlap deduplicated)', flush=True)
    bind('scripts/audit_external_inventory.py', inventory['inventory_script_sha256'])
    bind('scripts/audit_external_campaign.py', campaign['campaign_audit_script_sha256'])
    bind('scripts/consolidate_external_validation.py', campaign['consolidation_script_sha256'])
    bind('data/dichasus_005x/spec.json', inventory['original_specification_sha256'])
    bind('data/dichasus_015x/spec.json', inventory['external_specification_sha256'])
    print('===== 2. EXTERNAL CAMPAIGN EVIDENCE =====', flush=True)
    by_run = {r['run']: r for r in inventory['runs']}
    require(len(inventory['runs']) == len(campaign['runs']) == 6 and set(by_run) == set(COUNTS), 'Run inventory mismatch.')
    runs = []
    for r in campaign['runs']:
        run = r['run']
        entry = by_run[run]
        require(r['status'] == 'PASSED' and r['publisher_record_count'] == r['verified_raw_records'] == r['verified_preprocessed_records'] == COUNTS[run] and r['publisher_count_difference'] == 0, f'Count mismatch: {run}')
        require(r['file'] == entry['file'] and r['file_bytes'] == entry['bytes'] and r['file_sha256'] == entry['sha256'], f'File provenance mismatch: {run}')
        require(Path(r['file']).stat().st_size == r['file_bytes'], f'File size changed: {run}')
        require(git('ls-files', '--', r['file']) == '', f'Raw file tracked: {run}')
        bind(r['validation_report'], r['validation_report_sha256'])
        bind(entry['acquisition_receipt'], entry['acquisition_receipt_sha256'])
        runs.append({'run': run, 'path': r['file'], 'bytes': r['file_bytes'], 'sha256': r['file_sha256'], 'records': COUNTS[run], 'ordered_binary_mask_sha256': r['ordered_binary_mask_sha256']})
        print(f'PASS: {run} | {COUNTS[run]:,} records', flush=True)
    require([r['run'] for r in runs] == list(COUNTS) and sum(r['records'] for r in runs) == 86805 and sum(r['bytes'] for r in runs) == 22799940885, 'Campaign totals mismatch.')
    print('===== 3. MATCHED IN-DOMAIN REFERENCE =====', flush=True)
    envelope = read(REFERENCE)
    ref = envelope['payload']
    require(payload_hash(ref) == envelope['payload_sha256'], 'Original reproduction payload hash mismatch.')
    require(ref['protocol_sha256'] == sha(A2) and ref['evaluator_sha256'] == audit['source_fingerprints']['scripts/evaluate_multimask.py'] and ref['split'] == 'test' and ref['run'] == '0057' and ref['mode'] == 'reproduce' and ref['base_seed'] == 42 and ref['num_samples'] == 5001 and ref['status'] == 'PASS', 'Original reproduction identity mismatch.')
    require(len(ref['rows']) == 10 and {(r['method'], r['training_seed']) for r in ref['rows']} == KEYS, 'Reference method matrix mismatch.')
    for row in ref['rows']:
        require(0 <= row['max_observed_error'] <= 1e-6, 'Reference observed error invalid.')
        for metric in ('full', 'missing'):
            n, d, db = (row[f'{metric}_{suffix}'] for suffix in ('numerator', 'denominator', 'nmse_db'))
            require(all(math.isfinite(x) for x in (n, d, db)) and n >= 0 and d > 0 and abs(db - 10*math.log10(max(n/max(d, 1e-15), 1e-15))) <= 1e-9, 'Reference metric mismatch.')
    bind(REFERENCE, sha(REFERENCE))
    print('PASS: original 0057 base-42 reproduction (10 result rows)', flush=True)
    protocol = {
        'experiment_id': 'SCALEFORMER_REVISION_A5_EXTERNAL_V1',
        'revision': 'A5.5.1', 'status': 'DESIGN_FROZEN_BEFORE_EXTERNAL_INFERENCE',
        'git_baseline': head, 'freeze_script_sha256': sha(__file__),
        'objective': 'Zero-shot cross-campaign sparse CSI reconstruction using original frozen checkpoints and training normalization.',
        'dataset': {'name': 'DICHASUS-015x', 'doi': '10.18419/DARUS-2202', 'version': '1.0', 'runs': runs, 'records': 86805, 'bytes': 22799940885, 'selection': 'all six published runs; no exclusions', 'num_antennas': 32, 'num_subcarriers': 1024},
        'mask': {'pattern': 'random', 'requested_density': 0.05, 'observed_subcarriers': 51, 'actual_density': 51/1024, 'base_seed': 42, 'seed_rule': '42 + run-local zero-based index', 'shared_across_antennas': True, 'shared_across_methods_and_training_seeds': True, 'sequence_restarts_each_run': True, 'digest': 'SHA-256 of ordered contiguous uint8 full masks (1,32,1024) matching per-run audit', 'additional_mask_seeds': [], 'no_performance_based_mask_selection': True},
        'models': {'methods': ['interpolation','cnn','transformer','scaleformer'], 'training_seeds': SEEDS, 'expected_parameters': a2['models']['expected_parameters'], 'checkpoints': a2['models']['checkpoints'], 'prediction_contract': 'frequency_linear_interpolate(observed, mask); learned_model(interpolated, mask)', 'eval_mode': True, 'no_parameter_updates': True},
        'execution': {'device': 'cuda:0', 'batch_size': 8, 'num_workers': 0, 'pin_memory': True, 'drop_last': False, 'shuffle': False, 'learned_autocast': 'float16', 'interpolation_precision': 'float32', 'metric_device': 'cpu', 'metric_input_precision': 'float32', 'inference_mode': True, 'normalization': ev['normalization'], 'minimum_storage_gib': 5, 'cuda_process_memory_fraction_limit': 0.75, 'minimum_cuda_free_bytes_before_model_loading': 512*1024**2, 'report_peak_allocated_and_reserved_bytes': True, 'oom_policy': 'stop, preserve verified results; no silent batch size or device changes', 'verify_external_run_sha256_before_and_after_each_run': True, 'verify_protected_input_hashes_before_and_after_execution': True, 'atomic_no_overwrite_results': True, 'validate_resume_artifacts': True, 'save_reconstructed_tensors': False, 'runtime_reference': ref['runtime']},
        'metrics': {'primary': 'missing_nmse_db', 'secondary': 'full_nmse_db', 'max_observed_error': 1e-6, 'observed_error_domain': 'normalized', 'implementation': 'src/metrics/nmse.py AggregateNMSE', 'domain': 'original measured CSI scale via fixed training denormalization', 'aggregation': 'sum squared errors and reference energies before ratio and dB', 'retain_numerators_denominators': True, 'denominator_match_rel_tol': 1e-12, 'denominator_match_abs_tol': 1e-12, 'require_finite_predictions': True},
        'qualification': {'runs': list(COUNTS), 'samples_per_run': 16, 'selection': 'first 16 records of each run; no performance selection', 'normal_prediction_count': 960, 'require_all_nine_checkpoints': True, 'require_exact_indices_and_masks': True, 'counterfactual': 'through the same prediction pathway, perturb finite missing target values by +1 in normalized domain, remask; require changed reference, identical observed and mask inputs, and identical predictions within max absolute 1e-6 for every method and seed; perturb observed value as positive control for observation preservation', 'smoke_scores_not_used_for_tuning_or_final_statistics': True, 'require_committed_qualification_before_full': True},
        'full_evaluation': {'run_order': list(COUNTS), 'records': 86805, 'methods_per_record': 10, 'sample_level_reconstructions': 868050, 'result_rows_per_run': 10, 'total_result_rows': 60, 'include_partial_final_batch': True, 'no_selective_reporting': True},
        'analysis': {'in_domain_reference': {'path': REFERENCE.as_posix(), 'sha256': sha(REFERENCE), 'run': '0057', 'records': 5001, 'base_seed': 42, 'note': 'separate measured run, not paired sample-by-sample with external campaign'}, 'pooled_per_checkpoint': 'sum run numerators / sum run denominators, then convert to dB', 'architecture_summary': 'mean dB and sample SD across three frozen training seeds; interpolation single result', 'run_level_summary': 'per-run results and unweighted descriptive mean across six run-level dB values, separate from energy-weighted pooled NMSE', 'paired_gain': 'baseline minus SCALE-Former in dB for same run and training seed; interpolation compared to each learned seed; retain losses', 'domain_shift': 'external minus in-domain reproduced 0057 NMSE in dB for same method and training seed', 'interpretation': 'descriptive cross-campaign results, not independent records or causal effect of LoS; shared mask sequences across runs; single external mask assignment; no significance claims from record or seed counts'},
        'restrictions': {'training': False, 'fine_tuning': False, 'external_normalization_fitting': False, 'hyperparameter_tuning': False, 'checkpoint_selection': False, 'performance_based_exclusion': False, 'modify_original_artifacts': False},
        'protected_input_fingerprints': list(records.values()), 'raw_external_files_rehashed_in_freeze': False,
        'evaluator_implementation_reviewed': False, 'runtime_qualification_completed': False,
        'model_loaded': False, 'model_inference_performed': False, 'training_performed': False, 'external_normalization_fitted': False,
        'external_evaluation_authorized': False,
        'next_gate': 'implement and review evaluator; bind its fingerprint before any qualification inference; authorize full evaluation only after separate committed qualification evidence',
    }
    require(git('rev-parse', 'HEAD') == head, 'HEAD changed.')
    for p in (A2, CAMPAIGN, AUDIT, INVENTORY):
        require(sha(p) == records[p.as_posix()]['sha256'], f'Input changed: {p}')
    with OUT.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(protocol, f, indent=2, allow_nan=False)
        f.write('\n')
    print('===== 4. FROZEN DESIGN =====')
    print('Protected unique file fingerprints:', len(records))
    print('External runs:', len(runs), '| Records:', 86805)
    print('Training seeds:', SEEDS, '| Mask base seed: 42')
    print('Full result rows: 60 | Sample-level reconstructions: 868050')
    print('Qualification only after evaluator review; full evaluation locked.')
    print('Protocol:', OUT)
    print('Protocol SHA-256:', sha(OUT))
    print('Freeze script SHA-256:', sha(__file__))
    print('A5.5.1 EXTERNAL EVALUATION DESIGN FREEZE: PASSED')


if __name__ == '__main__':
    main()
