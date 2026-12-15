"""A5.4.7.2: fingerprint-bound static source dependency verification.

No project modules are imported, no checkpoint is deserialized, and no
measurement data is decoded. Run from the ScaleFormer repository root.
"""
import ast
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

BASELINE = "bcca0c35c98d85f9b61b5255f60ed9ed3885103f"
PROTECTED = "d1f5884"
EXPORT_HASH = "7E22C1DCB161C378CD60C479182B86B18040A16943D8BD10D248E7516FC403B2"
CAMPAIGN_HASH = "B0C57CDD142686933DD47909A79FFF5186917CD25FFF252A3056F25594A188DA"
PROTOCOL_HASH = "15117C3C1DABF3BF93F0F589349A21E0C2D3A87AB6AF32703327448C403216E9"
NORM_HASH = "B0CD7750F470D78B4BEBF86E0BB622E17809B17051BDD4346740B2788C14A9CA"
CAMPAIGN = Path("results/revision_a5/validation/consolidated_campaign_validation.json")
PROTOCOL = Path("results/revision_a2/frozen_protocol.json")
NORM = Path("results/csv/training_normalization.json")
REPORT = Path("results/revision_a5/validation/model_input_dependency_audit.json")
SCRIPT = "scripts/audit_external_dependencies.py"
SOURCE_HASHES = {'scripts/analyze_multimask.py': '4B30206D76B7887AE5DC0D144BEF1FF0DA3165A7E7BE76D325593628D7AEB269',
 'scripts/audit_external_dataset.py': '92011F78360F6D06D57B23472D1BD3388C7713CCC0D43721207D71230730310D',
 'scripts/compute_training_stats.py': '735EA2F64347D8185DA50B4E81CE1987BC2FB61ACB7E5F8B2B279C3518C58D15',
 'scripts/evaluate_final_test.py': 'C8CC8CC9E82E8FEDB56DFB77173EDD9CA7B2647DD3B79102A3CC7F759EE270F3',
 'scripts/evaluate_frequency_transformer_test.py': 'B37D73E7C3EAA42521B71CF05585FC97799ED5BBBA249BA9511C1C4AE013A5D6',
 'scripts/evaluate_interpolation.py': '1DD89FCFC9547508F283393B4D2429AC1C76630AFD9EC5D1A8F2FA02BD8580A7',
 'scripts/evaluate_multimask.py': 'D95E8AD84503A4DA266F4D891C614AFB6D6C9B36EF32426083327D700AE83F17',
 'scripts/evaluate_scaleformer_robustness.py': 'DD33EE652D46C7FE04B650A323A6A3910D9DFA854C2EF542DB76D35FACF7D671',
 'scripts/evaluate_scaleformer_scalability.py': '6F41E01D0D81DC750787CE546059904CA0DA89E026C93A950FB1F453E9818181',
 'scripts/freeze_multimask_protocol.py': '4CCA6AD50F4C5AAE07EAFB2B238EA6FF92867BA44AB00508370270FF86AF8825',
 'scripts/refine_multimask_figures.py': '90DB4E92D4CBE5F215F7C06EE3DF9BD1A894E1285AB2E613A110294C42617061',
 'scripts/sweep_interpolation.py': '79A76A63B5E2638EE278DF55DD4A4A79FB1FBBA22A6A4FAE57C5564A0CB0C8E1',
 'scripts/train_cnn.py': '429F2B7C4B63F016DD9FA17A98D9542CB21527153C0E1438B2494E7D8D0B38CC',
 'scripts/train_frequency_transformer.py': 'FC1642F5690D9B841B300A659E813D2AECBEC3EAFD4F8ADE80DC44F46FF4BF19',
 'scripts/train_frequency_transformer1.py': '58DDBE67A52CD85A27E2DF410C9EF2E393953E2ACDAC8DBCF1B83B9F9EC94A3B',
 'scripts/train_scaleformer.py': 'A9E3F45C3A5C74780A5EC7242333A32E71146EDCFC36F0F91DC7D4DECDB245A4',
 'scripts/train_scaleformer_ablation.py': 'F2CDEB7DDE7571AB634CC7E3081B226453CEAE24931C2633F9AC4B4DB6FC956B',
 'scripts/verify_external_adapter.py': '87544AC123E3EF3B530D6E9660FE2DB16BD02313A4C754318C9F6A01305A9727',
 'src/__init__.py': 'E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855',
 'src/data/__init__.py': 'E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855',
 'src/data/dichasus.py': 'E756D8F3E9259635FE4C5CE49E392F91E0FAC44548A8D31023325BB1EAE12126',
 'src/data/dichasus_external.py': 'D880B5DB2ED3FE370C58009F68AFCC172553431A86B494616BDD7B6E51F683EC',
 'src/data/masking.py': 'C259C7CB088AAC75E3A0582B02EA791E26029ABF2A3DE0E85CC303591DACA9EF',
 'src/metrics/__init__.py': 'E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855',
 'src/metrics/nmse.py': 'D03803B3F0C9F64AD02161247BB23D352BCB6AB5278A8C146CE53DE666028D47',
 'src/models/__init__.py': 'E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855',
 'src/models/cnn_baseline.py': '63A1523EC219B8171D4620AF9608D9AD09CA2492F772CF7F6112B6EA2C14B7AF',
 'src/models/frequency_transformer_baseline.py': '6472AA13D35396C6DEEF746DFCD48C3339A3DBCE511B3A4F785738F8F09E88B7',
 'src/models/interpolation.py': 'BB88663933A0426ABDCFB86253C1A09373AA98AE1C5B5816F2F3F9190972DDCF',
 'src/models/scaleformer.py': 'D1224897E9BBD773E84B518D1243149FBE260E1735A74787AC60AF5C82A39D68',
 'src/training/__init__.py': 'E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855',
 'src/utils/__init__.py': 'E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855'}
# Exact relevant AST call sites and batch accesses from the reviewed export.
EXPECTED_FLOWS = {'scripts/evaluate_final_test.py': {'batch_accesses': [(458, 'observed'), (465, 'target'), (472, 'mask')],
                                    'prediction_and_loss_calls': [(509,
                                                                   'frequency_linear_interpolate(observed, mask)'),
                                                                  (599, 'model(interpolated, mask)'),
                                                                  (686, 'model(interpolated, mask)')]},
 'scripts/evaluate_frequency_transformer_test.py': {'batch_accesses': [(446, 'observed'),
                                                                       (456, 'target'),
                                                                       (466, 'mask')],
                                                    'prediction_and_loss_calls': [(505,
                                                                                   'frequency_linear_interpolate(observed, '
                                                                                   'mask)'),
                                                                                  (588,
                                                                                   'model(interpolated, mask)')]},
 'scripts/evaluate_interpolation.py': {'batch_accesses': [(86, 'observed'), (90, 'target'), (94, 'mask')],
                                       'prediction_and_loss_calls': [(99,
                                                                      'frequency_linear_interpolate(observed, '
                                                                      'mask)')]},
 'scripts/evaluate_multimask.py': {'batch_accesses': [(203, 'target'),
                                                      (204, 'observed'),
                                                      (205, 'mask'),
                                                      (209, 'sample_index')],
                                   'prediction_and_loss_calls': [(220, 'interpolate(observed, mask)'),
                                                                 (229, 'models[key](interpolated, mask)')]},
 'scripts/evaluate_scaleformer_robustness.py': {'batch_accesses': [(294, 'observed'),
                                                                   (301, 'target'),
                                                                   (308, 'mask')],
                                                'prediction_and_loss_calls': [(343,
                                                                               'frequency_linear_interpolate(observed, '
                                                                               'mask)'),
                                                                              (426, 'model(interpolated, mask)')]},
 'scripts/evaluate_scaleformer_scalability.py': {'batch_accesses': [(429, 'target'),
                                                                    (433, 'sample_index'),
                                                                    (461, 'mask')],
                                                 'prediction_and_loss_calls': [(547,
                                                                                'frequency_linear_interpolate(observed, '
                                                                                'mask)'),
                                                                               (628,
                                                                                'model(interpolated, mask)')]},
 'scripts/sweep_interpolation.py': {'batch_accesses': [(128, 'observed'), (129, 'target'), (130, 'mask')],
                                    'prediction_and_loss_calls': [(133,
                                                                   'frequency_linear_interpolate(observed, '
                                                                   'mask)')]},
 'scripts/train_cnn.py': {'batch_accesses': [(111, 'observed'),
                                             (118, 'target'),
                                             (125, 'mask'),
                                             (506, 'observed'),
                                             (513, 'target'),
                                             (520, 'mask')],
                          'prediction_and_loss_calls': [(133, 'frequency_linear_interpolate(observed, mask)'),
                                                        (144, 'model(interpolated, mask)'),
                                                        (149, 'missing_region_mse(prediction, target, mask)'),
                                                        (528, 'frequency_linear_interpolate(observed, mask)'),
                                                        (543, 'model(interpolated, mask)'),
                                                        (548, 'missing_region_mse(prediction, target, mask)')]},
 'scripts/train_frequency_transformer.py': {'batch_accesses': [(124, 'observed'),
                                                               (125, 'target'),
                                                               (126, 'mask'),
                                                               (369, 'observed'),
                                                               (370, 'target'),
                                                               (371, 'mask')],
                                            'prediction_and_loss_calls': [(128,
                                                                           'frequency_linear_interpolate(observed, '
                                                                           'mask)'),
                                                                          (135, 'model(interpolated, mask)'),
                                                                          (136,
                                                                           'missing_region_mse(prediction, '
                                                                           'target, mask)'),
                                                                          (373,
                                                                           'frequency_linear_interpolate(observed, '
                                                                           'mask)'),
                                                                          (382, 'model(interpolated, mask)'),
                                                                          (383,
                                                                           'missing_region_mse(prediction, '
                                                                           'target, mask)')]},
 'scripts/train_frequency_transformer1.py': {'batch_accesses': [(127, 'observed'),
                                                                (134, 'target'),
                                                                (141, 'mask'),
                                                                (578, 'observed'),
                                                                (585, 'target'),
                                                                (592, 'mask')],
                                             'prediction_and_loss_calls': [(149,
                                                                            'frequency_linear_interpolate(observed, '
                                                                            'mask)'),
                                                                           (160, 'model(interpolated, mask)'),
                                                                           (165,
                                                                            'missing_region_mse(prediction, '
                                                                            'target, mask)'),
                                                                           (600,
                                                                            'frequency_linear_interpolate(observed, '
                                                                            'mask)'),
                                                                           (615, 'model(interpolated, mask)'),
                                                                           (620,
                                                                            'missing_region_mse(prediction, '
                                                                            'target, mask)')]},
 'scripts/train_scaleformer.py': {'batch_accesses': [(110, 'observed'),
                                                     (117, 'target'),
                                                     (124, 'mask'),
                                                     (612, 'observed'),
                                                     (619, 'target'),
                                                     (626, 'mask')],
                                  'prediction_and_loss_calls': [(132,
                                                                 'frequency_linear_interpolate(observed, mask)'),
                                                                (143, 'model(interpolated, mask)'),
                                                                (148,
                                                                 'missing_region_mse(prediction, target, mask)'),
                                                                (634,
                                                                 'frequency_linear_interpolate(observed, mask)'),
                                                                (649, 'model(interpolated, mask)'),
                                                                (654,
                                                                 'missing_region_mse(prediction, target, mask)')]},
 'scripts/train_scaleformer_ablation.py': {'batch_accesses': [(110, 'observed'),
                                                              (117, 'target'),
                                                              (124, 'mask'),
                                                              (625, 'observed'),
                                                              (632, 'target'),
                                                              (639, 'mask')],
                                           'prediction_and_loss_calls': [(132,
                                                                          'frequency_linear_interpolate(observed, '
                                                                          'mask)'),
                                                                         (143, 'model(interpolated, mask)'),
                                                                         (148,
                                                                          'missing_region_mse(prediction, target, '
                                                                          'mask)'),
                                                                         (647,
                                                                          'frequency_linear_interpolate(observed, '
                                                                          'mask)'),
                                                                         (662, 'model(interpolated, mask)'),
                                                                         (667,
                                                                          'missing_region_mse(prediction, target, '
                                                                          'mask)')]}}

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest().upper()

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def git(*args):
    return subprocess.check_output(["git", "--no-pager", *args], encoding="utf-8").strip()

def function(tree, class_name, name):
    scope = tree
    if class_name is not None:
        scope = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    return next(n for n in scope.body if isinstance(n, ast.FunctionDef) and n.name == name)

def check_node(tree, statement, label):
    expected = ast.dump(ast.parse(statement).body[0], include_attributes=False)
    nodes = [n for n in ast.walk(tree) if ast.dump(n, include_attributes=False) == expected]
    require(bool(nodes), f"Reviewed operation missing: {label}")
    return [n.lineno for n in nodes]

def flow_records(tree):
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    keys = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "batch" and isinstance(node.ctx, ast.Load):
            parent = parents[node]
            require(isinstance(parent, ast.Subscript) and parent.value is node
                    and isinstance(parent.slice, ast.Constant) and isinstance(parent.slice.value, str),
                    "Unexpected indirect or dynamic batch access.")
            keys.append((parent.lineno, parent.slice.value))
    calls = sorted((n.lineno, ast.unparse(n)) for n in ast.walk(tree)
                   if isinstance(n, ast.Call) and ast.unparse(n.func) in
                   ("model", "frequency_linear_interpolate", "interpolate", "models[key]", "missing_region_mse"))
    return {"batch_accesses": sorted(keys), "prediction_and_loss_calls": calls}

def verify_static(trees):
    evidence = {}
    for path, expected in EXPECTED_FLOWS.items():
        actual = flow_records(trees[path])
        require(actual == expected, f"Reviewed dataflow call sites changed: {path}")
        require({key for _, key in actual["batch_accesses"]} <=
                {"observed", "target", "mask", "sample_index"}, f"Unauthorized batch field: {path}")
        evidence[path] = actual
        print(f"PASS: {path} (reviewed batch accesses and call sites)")

    signatures = [
        ("src/models/interpolation.py", None, "frequency_linear_interpolate", ["observed", "mask"]),
        ("src/models/cnn_baseline.py", "ResidualFrequencyCNN", "forward", ["self", "interpolated", "mask"]),
        ("src/models/frequency_transformer_baseline.py", "FrequencyTransformerBaseline", "forward", ["self", "interpolated", "mask"]),
        ("src/models/scaleformer.py", "ScaleFormer", "forward", ["self", "interpolated", "mask"]),
        ("src/models/scaleformer.py", "CoordinateEncoder", "forward", ["self", "num_antennas", "num_subcarriers", "device", "dtype"]),
    ]
    signature_evidence = []
    for path, cls, name, expected in signatures:
        node = function(trees[path], cls, name)
        a = node.args
        require([p.arg for p in a.posonlyargs + a.args] == expected and
                not a.kwonlyargs and a.vararg is None and a.kwarg is None,
                f"Unexpected signature: {path}:{cls}:{name}")
        signature_evidence.append(dict(path=path, class_name=cls, function=name,
                                       arguments=expected, lines=[node.lineno, node.end_lineno]))

    operations = [
        ("src/data/dichasus_external.py", 'CSI_FEATURES = {"csi": tf.io.FixedLenFeature([], tf.string)}', "CSI-only parser"),
        ("src/data/dichasus_external.py", "normalized = self.normalizer.normalize(raw)", "Fixed normalizer"),
        ("src/data/dichasus_external.py", "observed = apply_observation_mask(target, mask)", "External observation construction"),
        ("src/data/dichasus.py", "observed = apply_observation_mask(target, mask)", "Original observation construction"),
        ("src/data/masking.py", "return csi * mask.unsqueeze(0)", "Elementwise observation masking"),
        ("src/data/dichasus.py", "normalized[0] = (csi[..., 0] - self.mean_real) / self.std_real", "Fixed real normalization"),
        ("src/data/dichasus.py", "normalized[1] = (csi[..., 1] - self.mean_imag) / self.std_imag", "Fixed imaginary normalization"),
        ("scripts/evaluate_scaleformer_scalability.py", "observed = target * mask", "Reduced-grid simulated measurements"),
        ("scripts/evaluate_multimask.py", "interpolated = interpolate(observed, mask)", "Primary interpolation"),
        ("scripts/evaluate_multimask.py", "pred = models[key](interpolated, mask)", "Primary prediction"),
        ("scripts/evaluate_multimask.py", "target_physical = normalizer.denormalize_tensor(target_cpu)", "Reference denormalization"),
        ("scripts/evaluate_multimask.py", "pred_physical = normalizer.denormalize_tensor(pred.detach().float().cpu())", "Prediction denormalization"),
        ("scripts/evaluate_multimask.py", "metrics[key][metric].update(prediction=pred_physical, target=target_physical, mask=mask_cpu)", "Metric-only reference"),
        ("src/models/cnn_baseline.py", "residual = residual * missing_frequency_mask", "CNN missing-only correction"),
        ("src/models/frequency_transformer_baseline.py", "reconstruction = interpolated + residual * missing_mask", "Transformer missing-only correction"),
        ("src/models/scaleformer.py", "prediction = interpolated + residual * missing_mask", "SCALE-Former missing-only correction"),
        ("src/metrics/nmse.py", "error = error * missing_mask", "Missing-region numerator"),
        ("src/metrics/nmse.py", "target = target * missing_mask", "Missing-region denominator"),
        ("src/metrics/nmse.py", "self.numerator += float(numerator.detach().cpu().item())", "Aggregate numerator"),
        ("src/metrics/nmse.py", "self.denominator += float(denominator.detach().cpu().item())", "Aggregate denominator"),
    ]
    op_evidence = []
    for path, statement, label in operations:
        op_evidence.append(dict(path=path, check=label, source=statement,
                                lines=check_node(trees[path], statement, label)))

    iterator = function(trees["src/data/dichasus_external.py"], "ExternalCSIDataset", "__iter__")
    yields = [n.value for n in ast.walk(iterator) if isinstance(n, ast.Yield)]
    require(len(yields) == 1 and isinstance(yields[0], ast.Dict)
            and [k.value for k in yields[0].keys] == ["observed", "target", "mask", "sample_index"],
            "Unexpected external adapter outputs.")

    print("PASS: All five reviewed function signatures")
    print("PASS: Masking, normalization, prediction and metric operations")
    print("PASS: CSI-only adapter output contract")
    return evidence, signature_evidence, op_evidence

def main():
    require(not REPORT.exists(), "Report already exists; refusing overwrite.")
    require(git("rev-parse", "HEAD") == BASELINE, "Unexpected baseline.")
    require(git("rev-parse", "origin/main") == BASELINE, "Repository not synchronized.")
    require(git("status", "--porcelain").splitlines() == ["?? " + SCRIPT],
            "Expected only the new untracked audit script.")
    require(shutil.disk_usage(Path.cwd()).free >= 5 * 1024**3, "Storage below reserve.")

    print("===== 1. SOURCE EVIDENCE AND PROTECTED INPUTS =====")
    export = Path.cwd().parent / "ScaleFormer_A5_4_7_source_evidence.txt"
    require(export.stat().st_size == 528398 and sha256(export) == EXPORT_HASH,
            "Source export fingerprint mismatch.")
    for path, expected in [(CAMPAIGN, CAMPAIGN_HASH), (PROTOCOL, PROTOCOL_HASH), (NORM, NORM_HASH)]:
        require(sha256(path) == expected, f"Protected input changed: {path}")
    campaign = read_json(CAMPAIGN)
    require(campaign["status"] == "COMPLETE_CAMPAIGN_VALIDATION_PASSED"
            and campaign["validated_runs"] == 6 and campaign["verified_raw_records"] == 86805
            and campaign["verified_preprocessed_records"] == 86805
            and campaign["external_evaluation_authorized"] is False, "Invalid campaign evidence.")
    protocol = read_json(PROTOCOL)
    norm = read_json(NORM)
    require(norm["training_runs"] == ["0053", "0054", "0055"] and norm["num_records"] == 15940,
            "Training normalization provenance mismatch.")
    original = set(git("ls-tree", "-r", "--name-only", PROTECTED).splitlines())
    original_sources = sorted(set(SOURCE_HASHES) & original)
    require(len(SOURCE_HASHES) == 32 and len(original_sources) == 29, "Source inventory mismatch.")
    require(not git("diff", "--name-only", PROTECTED, "--", *original_sources),
            "Original reviewed source changed from protected baseline.")

    trees = {}
    for path, expected in SOURCE_HASHES.items():
        require(sha256(path) == expected, f"Reviewed source bytes changed: {path}")
        trees[path] = ast.parse(Path(path).read_text(encoding="utf-8-sig"), filename=path)
    print("PASS: 32 exact source fingerprints and 29 protected original sources")

    print("\n===== 2. FROZEN CHECKPOINT FINGERPRINTS (NO LOADING) =====")
    checkpoints = protocol["models"]["checkpoints"]
    require(len(checkpoints) == 9 and len({c["path"] for c in checkpoints}) == 9,
            "Unexpected checkpoint inventory.")
    for c in checkpoints:
        require(Path(c["path"]).stat().st_size == c["bytes"] and sha256(c["path"]) == c["sha256"],
                f"Checkpoint fingerprint mismatch: {c['path']}")
        print(f"PASS: {c['path']}")

    print("\n===== 3. STATIC DEPENDENCY VERIFICATION =====")
    flows, signatures, operations = verify_static(trees)

    print("\n===== 4. FINAL INTEGRITY =====")
    for path, expected in SOURCE_HASHES.items():
        require(sha256(path) == expected, f"Source changed during audit: {path}")
    for path, expected in [(CAMPAIGN, CAMPAIGN_HASH), (PROTOCOL, PROTOCOL_HASH), (NORM, NORM_HASH)]:
        require(sha256(path) == expected, f"Protected input changed: {path}")
    require(git("rev-parse", "HEAD") == BASELINE, "HEAD changed during audit.")
    report = {
        "revision": "A5.4.7.2",
        "status": "STATIC_DEPENDENCY_AUDIT_PASSED",
        "git_baseline": BASELINE,
        "protected_baseline": PROTECTED,
        "source_evidence_sha256": EXPORT_HASH,
        "consolidated_campaign_sha256": CAMPAIGN_HASH,
        "original_protocol_sha256": PROTOCOL_HASH,
        "normalization_sha256": NORM_HASH,
        "audit_script_sha256": sha256(__file__),
        "verified_source_count": len(SOURCE_HASHES),
        "verified_original_source_count": len(original_sources),
        "source_fingerprints": SOURCE_HASHES,
        "verified_checkpoint_count": len(checkpoints),
        "checkpoint_fingerprints": checkpoints,
        "reviewed_batch_paths": flows,
        "verified_signatures": signatures,
        "verified_operations": operations,
        "static_source_review_findings": {
            "primary_prediction_inputs": ["interpolated_observed_csi", "mask"],
            "interpolation_inputs": ["observed_csi", "mask"],
            "external_adapter_fields": ["observed", "target", "mask", "sample_index"],
            "reference_role": "construct simulated sparse observations; training loss; evaluation metrics and integrity checks",
            "coordinates": "internally generated antenna and frequency grid indices; not receiver localization",
            "metadata_required_by_reviewed_prediction_paths": [],
            "normalization": "fixed original training statistics; elementwise",
            "metric": "original measured scale; aggregate numerator and denominator; full and missing regions",
            "scalability_evaluator": "separate reduced-grid experiment; constructs sparse input as target times mask; not selected for external primary evaluation",
        },
        "scope_limitations": [
            "Fingerprint-bound manual source review plus targeted AST checks, not a general-purpose formal information-flow proof.",
            "Checkpoint bytes verified, but checkpoint contents not deserialized or tested.",
            "Source contract verified for existing code; future external evaluator requires separate review and runtime qualification.",
            "No external raw files decoded or rehashed in this step; prior campaign evidence retained.",
            "No runtime counterfactual invariance tests conducted.",
        ],
        "model_input_dependency_static_audit_completed": True,
        "runtime_dependency_qualification_completed": False,
        "model_loaded": False,
        "model_inference_performed": False,
        "training_performed": False,
        "external_normalization_fitted": False,
        "external_evaluation_authorized": False,
    }
    with REPORT.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Verified source files:", len(SOURCE_HASHES))
    print("Verified original source files:", len(original_sources))
    print("Verified batch-consuming scripts:", len(flows))
    print("Verified checkpoint fingerprints:", len(checkpoints))
    print("Targeted operation checks:", len(operations))
    print("Report:", REPORT)
    print("Report SHA-256:", sha256(REPORT))
    print("A5.4.7.2 STATIC MODEL-INPUT DEPENDENCY AUDIT: PASSED")

if __name__ == "__main__":
    main()
