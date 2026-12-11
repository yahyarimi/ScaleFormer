from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

EXPECTED_BASE_COMMIT = "d5d473b"

OUTPUT = (
    ROOT
    / "results"
    / "revision_a2"
    / "frozen_protocol.json"
)

TRAINING_SEEDS = [7, 42, 123]

PRIMARY_MASK_BASE_SEED = 42

ADDITIONAL_MASK_BASE_SEEDS = [
    100_000_000 + 100_000 * i
    for i in range(1, 21)
]

EXPECTED_CHECKPOINT_HASHES = {
    "checkpoints/cnn_seed7_best.pt":
        "5F546CACCE72FA4A6260E7D13ECD811C77709CEDA55022129C63A0CC9D4E210C",

    "checkpoints/frequency_transformer_seed7_bs4_best.pt":
        "0FFFB5E90354C50D7820C2749C17E0404124C3A959C9F0C3386629A783B4323B",

    "checkpoints/scaleformer_seed7_bs4_best.pt":
        "D90FA45C6AF8863F625D7274F55D641B8BF9644E2AC8B82FE7A4F9A4409BCF6D",

    "checkpoints/cnn_seed42_best.pt":
        "6884A725A73029C87EE3CF9663648BDA30D3C885921B29BDFA7ECDAF22671872",

    "checkpoints/frequency_transformer_seed42_bs4_best.pt":
        "E2ED32BEAAB968A0641D55020DA8C942238AEA6E247F3A984DB6644A9DE1DD2E",

    "checkpoints/scaleformer_seed42_bs4_best.pt":
        "679F54B769BA617EC4D5FC253639C9C863AC08FD9582E4E7860E04E26CA0BE92",

    "checkpoints/cnn_seed123_best.pt":
        "94CCFA22950B6B2068EC5D85D1BB62AB7C691A070B4DE1B8757E97D6D6744415",

    "checkpoints/frequency_transformer_seed123_bs4_best.pt":
        "E26E0F8AD0BBB99F11FACE5F032E39D21D018D39F2B88A1D4C860329EA9E1A20",

    "checkpoints/scaleformer_seed123_bs4_best.pt":
        "ECE472D53ADD4597F583700E2CD4366FD16DDDA0B397D3C6F0350738B6919611",
}

NORMALIZATION_PATH = (
    "results/csv/training_normalization.json"
)

EXPECTED_NORMALIZATION_HASH = (
    "B0CD7750F470D78B4BEBF86E0BB622E17809B17051BDD4346740B2788C14A9CA"
)

SOURCE_FILES = [
    "src/data/dichasus.py",
    "src/data/masking.py",
    "src/metrics/nmse.py",
    "src/models/interpolation.py",
    "src/models/cnn_baseline.py",
    "src/models/frequency_transformer_baseline.py",
    "src/models/scaleformer.py",
    "scripts/evaluate_final_test.py",
    "scripts/evaluate_frequency_transformer_test.py",
    "scripts/evaluate_scaleformer_robustness.py",
    "scripts/train_frequency_transformer.py",
]

ORIGINAL_RESULTS = [
    "results/csv/final_test_0057_per_seed.csv",
    "results/csv/final_test_0057_summary.csv",
    "results/csv/final_test_0057_summary.json",
    "results/csv/frequency_transformer_final_test_0057_per_seed.csv",
    "results/csv/frequency_transformer_final_test_0057_summary.csv",
    "results/csv/frequency_transformer_final_test_0057_summary.json",
    "results/csv/cnn_validation_3seed.csv",
    "results/csv/scaleformer_validation_3seed.csv",
    "results/csv/frequency_transformer_validation_3seed.csv",
    "results/csv/validation_interpolation_sweep.csv",
    "results/paper/primary_results.csv",
    "results/paper/master_results.json",
]

DATA_FILES = [
    "data/dichasus_005x/dichasus-0056.tfrecords",
    "data/dichasus_005x/dichasus-0057.tfrecords",
]


def sha256_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest().upper()


def file_record(relative_path: str) -> dict:
    path = ROOT / relative_path

    return {
        "path": relative_path,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def verify_expected_hash(
    relative_path: str,
    expected: str,
) -> dict:

    record = file_record(relative_path)

    if record["sha256"] != expected.upper():
        raise RuntimeError(
            f"SHA-256 mismatch: {relative_path}\n"
            f"Expected: {expected}\n"
            f"Actual:   {record['sha256']}"
        )

    print(f"PASS: {relative_path}")

    return record


def git_head() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
    ).strip()


def verify_seed_ranges() -> None:

    max_samples = 5220

    all_base_seeds = [
        PRIMARY_MASK_BASE_SEED,
        *ADDITIONAL_MASK_BASE_SEEDS,
    ]

    if len(ADDITIONAL_MASK_BASE_SEEDS) != 20:
        raise RuntimeError(
            "Expected exactly 20 additional base seeds."
        )

    if len(set(all_base_seeds)) != 21:
        raise RuntimeError("Duplicate base seed.")

    ranges = sorted(
        (
            seed,
            seed + max_samples - 1,
        )
        for seed in all_base_seeds
    )

    for previous, current in zip(
        ranges,
        ranges[1:],
    ):
        if previous[1] >= current[0]:
            raise RuntimeError(
                "Overlapping evaluation seed ranges."
            )

    print(
        "PASS: 21 non-overlapping base-seed "
        "ranges within each evaluation split."
    )


def main() -> None:

    print("=" * 85)
    print("SCALE-FORMER REVISION A2: PROTOCOL FREEZE")
    print("=" * 85)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen protocol: {OUTPUT}"
        )

    head = git_head()

    if not head.startswith(EXPECTED_BASE_COMMIT):
        raise RuntimeError(
            f"Unexpected baseline commit: {head}"
        )

    print(f"PASS: Baseline Git commit {head}")

    verify_seed_ranges()

    print("\n--- Checkpoint integrity ---")

    checkpoints = [
        verify_expected_hash(path, expected)
        for path, expected
        in EXPECTED_CHECKPOINT_HASHES.items()
    ]

    if len(checkpoints) != 9:
        raise RuntimeError(
            "Expected exactly nine checkpoints."
        )

    print("\n--- Normalization integrity ---")

    normalization = verify_expected_hash(
        NORMALIZATION_PATH,
        EXPECTED_NORMALIZATION_HASH,
    )

    print("\n--- Original source fingerprints ---")

    sources = []

    for path in SOURCE_FILES:
        sources.append(file_record(path))
        print(f"RECORDED: {path}")

    print("\n--- Original result fingerprints ---")

    original_results = []

    for path in ORIGINAL_RESULTS:
        original_results.append(file_record(path))
        print(f"RECORDED: {path}")

    print("\n--- Evaluation dataset fingerprints ---")

    datasets = []

    for path in DATA_FILES:
        datasets.append(file_record(path))
        print(f"RECORDED: {path}")

    protocol = {
        "experiment_id": (
            "SCALEFORMER_REVISION_A2_MULTIMASK_V1"
        ),
        "baseline_git_commit": head,
        "status": "FROZEN_BEFORE_ADDITIONAL_EVALUATION",
        "objective": (
            "Measure sensitivity of frozen reconstruction "
            "models to alternative deterministic per-sample "
            "random frequency-mask assignments."
        ),
        "dataset": {
            "name": "DICHASUS-005x",
            "training_runs": ["0053", "0054", "0055"],
            "validation_run": "0056",
            "validation_samples": 5220,
            "final_test_run": "0057",
            "final_test_samples": 5001,
            "num_antennas": 32,
            "num_subcarriers": 1024,
            "files": datasets,
        },
        "mask_protocol": {
            "pattern": "random",
            "requested_density": 0.05,
            "observed_subcarriers": 51,
            "actual_density": 51 / 1024,
            "frequency_shared_across_antennas": True,
            "sample_seed_rule": (
                "base_seed + sample_index"
            ),
            "primary_reproduction_base_seed": (
                PRIMARY_MASK_BASE_SEED
            ),
            "additional_base_seeds": (
                ADDITIONAL_MASK_BASE_SEEDS
            ),
            "exclude_primary_seed_from_robustness_statistics":
                True,
            "same_assignments_across_methods": True,
            "shuffle_buffer": 0,
        },
        "models": {
            "methods": [
                "Linear interpolation",
                "Residual Frequency CNN",
                "Full-Attention Transformer",
                "SCALE-Former",
            ],
            "training_seeds": TRAINING_SEEDS,
            "expected_parameters": {
                "cnn": 60160,
                "transformer": 108928,
                "scaleformer": 100034,
            },
            "checkpoints": checkpoints,
        },
        "evaluation": {
            "device": "cuda",
            "batch_size": 8,
            "num_workers": 0,
            "learned_model_autocast": "float16",
            "interpolation_precision": "float32",
            "inference_mode": True,
            "normalization": normalization,
            "metrics": [
                "full_nmse_db",
                "missing_nmse_db",
                "max_observed_error",
            ],
            "primary_metric": "missing_nmse_db",
            "maximum_observed_error": 1e-6,
            "interpolation_reproduction_tolerance_db": 0.001,
            "neural_reproduction_tolerance_db": 0.01,
            "require_finite_outputs": True,
            "require_exact_sample_count": True,
            "require_sequential_sample_indices": True,
        },
        "analysis_plan": {
            "retain_every_training_seed_mask_seed_result":
                True,
            "analyze_validation_and_test_separately": True,
            "per_mask_statistic": (
                "Mean NMSE in dB across three training seeds "
                "for each learned architecture"
            ),
            "mask_uncertainty": (
                "Sample SD across 20 mask-assignment means"
            ),
            "training_seed_uncertainty": (
                "Sample SD across the three training-seed "
                "means over mask assignments"
            ),
            "paired_comparison": (
                "Transformer minus SCALE-Former missing "
                "NMSE for each base-seed assignment"
            ),
            "report_win_tie_loss_counts": True,
            "report_best_and_worst_assignments": True,
            "treat_60_crossed_results_as_independent": False,
            "retain_negative_results": True,
        },
        "restrictions": {
            "retraining": False,
            "fine_tuning": False,
            "hyperparameter_tuning": False,
            "selective_reporting": False,
            "modify_original_results": False,
            "modify_original_evaluators": False,
            "overwrite_frozen_protocol": False,
        },
        "execution": {
            "incremental_result_saving": True,
            "resume_completed_assignments": True,
            "validate_resume_artifacts": True,
            "recheck_fingerprints_before_evaluation": True,
            "recheck_fingerprints_after_evaluation": True,
            "original_seed_reproduction_required": True,
            "gpu_smoke_test_required": True,
        },
        "source_fingerprints": sources,
        "original_result_fingerprints": original_results,
    }

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT.open(
        "x",
        encoding="utf-8",
    ) as file:
        json.dump(
            protocol,
            file,
            indent=4,
            allow_nan=False,
        )

        file.write("\n")

    print("\n" + "=" * 85)
    print("PROTOCOL FREEZE SUMMARY")
    print("=" * 85)

    print(f"Verified checkpoints     : {len(checkpoints)}")
    print(f"Source fingerprints      : {len(sources)}")
    print(f"Original result records  : {len(original_results)}")
    print(f"Dataset fingerprints     : {len(datasets)}")
    print(f"Original base seed       : {PRIMARY_MASK_BASE_SEED}")
    print(f"Additional base seeds    : {len(ADDITIONAL_MASK_BASE_SEEDS)}")
    print(f"First additional seed    : {ADDITIONAL_MASK_BASE_SEEDS[0]}")
    print(f"Last additional seed     : {ADDITIONAL_MASK_BASE_SEEDS[-1]}")
    print("Retraining               : PROHIBITED")
    print("Original result changes  : PROHIBITED")
    print("Additional evaluations   : NOT STARTED")
    print(f"Protocol path            : {OUTPUT}")
    print(f"Protocol SHA-256         : {sha256_file(OUTPUT)}")

    print("\nREVISION A2 PROTOCOL FREEZE: PASSED")
    print("=" * 85)


if __name__ == "__main__":
    main()
