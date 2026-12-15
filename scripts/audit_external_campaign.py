"""Reusable full-record CSI audit for the external campaign."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import tensorflow as tf
import torch

from src.data.dichasus_external import (
    ExternalCSIDataset,
    stream_raw_csi,
)

from scripts.verify_external_adapter import validate_sample

from scripts.audit_external_dataset import (
    require,
    sha256,
    load_json,
)


INVENTORY = Path(
    "results/revision_a5/acquisition/consolidated_inventory.json"
)

VALIDATION = Path(
    "results/revision_a5/validation"
)

NORM = Path(
    "results/csv/training_normalization.json"
)

PROTOCOL = Path(
    "results/revision_a2/frozen_protocol.json"
)

ADAPTER = Path(
    "src/data/dichasus_external.py"
)

VERIFIER = Path(
    "scripts/verify_external_adapter.py"
)

INVENTORY_SCRIPT = Path(
    "scripts/audit_external_inventory.py"
)

RUNS = ("0153", "0154", "0155", "0157", "0158")

SEED = 42
DENSITY = 0.05
RESERVE_BYTES = 5 * 1024**3


def verify_inputs(inventory, entry):

    adapter_report = load_json(
        VALIDATION / "adapter_verification.json"
    )

    require(
        adapter_report["status"] == "PASSED",
        "Adapter verification incomplete.",
    )

    checks = {
        NORM:
            inventory["original_normalization_sha256"],

        PROTOCOL:
            inventory["original_protocol_sha256"],

        ADAPTER:
            inventory["adapter_sha256"],

        VERIFIER:
            adapter_report["verification_script_sha256"],

        INVENTORY_SCRIPT:
            inventory["inventory_script_sha256"],

        Path("data/dichasus_005x/spec.json"):
            inventory["original_specification_sha256"],

        Path("data/dichasus_015x/spec.json"):
            inventory["external_specification_sha256"],

        Path(entry["acquisition_receipt"]):
            entry["acquisition_receipt_sha256"],

        Path(entry["file"]):
            entry["sha256"],
    }

    for path, expected in checks.items():

        require(
            sha256(path) == expected,
            f"Input fingerprint mismatch: {path}",
        )

        print(f"PASS: {path}", flush=True)


def audit_run(run):

    print("=" * 72)
    print(f"A5.4.5 COMPLETE DATASET AUDIT: DICHASUS-{run}")
    print("=" * 72)

    torch.set_num_threads(1)

    require(
        not tf.config.list_physical_devices("GPU"),
        "TensorFlow GPU must be disabled.",
    )

    require(
        not torch.cuda.is_available(),
        "PyTorch CUDA must be disabled.",
    )

    report_path = (
        VALIDATION / f"full_dataset_audit_{run}.json"
    )

    require(
        not report_path.exists(),
        f"Validation report already exists: {report_path}",
    )

    require(
        shutil.disk_usage(Path.cwd()).free >= RESERVE_BYTES,
        "Insufficient storage with safety reserve.",
    )

    inventory_hash = sha256(INVENTORY)
    inventory = load_json(INVENTORY)

    require(
        inventory["status"]
        == "ACQUISITION_INVENTORY_VERIFIED",
        "Invalid consolidated inventory.",
    )

    require(
        inventory["expected_runs"]
        == ["0152", "0153", "0154", "0155", "0157", "0158"],
        "Unexpected campaign run selection.",
    )

    entries = [
        item for item in inventory["runs"]
        if item["run"] == run
    ]

    require(
        len(entries) == 1,
        "Missing or duplicate inventory entry.",
    )

    entry = entries[0]

    require(
        entry["acquisition_integrity"] == "PASSED",
        "Acquisition verification incomplete.",
    )

    path = Path(entry["file"])

    require(
        path.stat().st_size == entry["bytes"],
        "Unexpected dataset size.",
    )

    print("\n===== 1. INPUT INTEGRITY =====")

    verify_inputs(inventory, entry)

    count = 0

    component_sum = np.zeros(
        2, dtype=np.float64
    )

    component_sq_sum = np.zeros(
        2, dtype=np.float64
    )

    component_min = np.full(2, np.inf)
    component_max = np.full(2, -np.inf)

    energies = []

    print("\n===== 2. COMPLETE RAW CSI SCAN =====")

    for index, tensor in enumerate(stream_raw_csi(path)):

        raw = tensor.numpy()

        require(
            raw.shape == (32, 1024, 2),
            f"Invalid CSI shape at record {index}.",
        )

        require(
            raw.dtype == np.float32,
            f"Invalid CSI dtype at record {index}.",
        )

        require(
            np.isfinite(raw).all(),
            f"Nonfinite CSI at record {index}.",
        )

        values = raw.reshape(-1, 2).astype(np.float64)
        squares = np.square(values)

        energy = float(squares.sum())

        require(
            np.isfinite(energy) and energy > 0,
            f"Invalid CSI energy at record {index}.",
        )

        component_sum += values.sum(axis=0)
        component_sq_sum += squares.sum(axis=0)

        component_min = np.minimum(
            component_min,
            values.min(axis=0),
        )

        component_max = np.maximum(
            component_max,
            values.max(axis=0),
        )

        energies.append(energy)
        count += 1

        if count % 1000 == 0:
            print(
                f"Raw records verified: {count:,}",
                flush=True,
            )

    require(count > 0, "External run is empty.")

    print(f"PASS: All {count:,} raw records decoded")

    values_per_component = count * 32 * 1024

    means = component_sum / values_per_component

    variances = (
        component_sq_sum / values_per_component
        - np.square(means)
    )

    require(
        np.isfinite(variances).all()
        and (variances >= 0).all(),
        "Invalid component variances.",
    )

    stds = np.sqrt(variances)

    statistics = {}

    for i, name in enumerate(("real", "imag")):

        statistics[name] = {
            "mean": float(means[i]),
            "std": float(stds[i]),
            "min": float(component_min[i]),
            "max": float(component_max[i]),
            "values": values_per_component,
        }

    energy_values = np.asarray(
        energies, dtype=np.float64
    )

    energy_statistics = {
        "mean": float(energy_values.mean()),
        "std": float(energy_values.std()),
        "min": float(energy_values.min()),
        "median": float(np.median(energy_values)),
        "max": float(energy_values.max()),
        "p05": float(np.percentile(energy_values, 5)),
        "p95": float(np.percentile(energy_values, 95)),
    }

    print("\n===== RAW COMPONENT STATISTICS =====")
    print(json.dumps(statistics, indent=2))

    print("\n===== CSI ENERGY STATISTICS =====")
    print(json.dumps(energy_statistics, indent=2))

    print("\n===== 3. COMPLETE PREPROCESSING SCAN =====")

    dataset = ExternalCSIDataset(
        file_path=path,
        normalization_path=NORM,
        density=DENSITY,
        seed=SEED,
        expected_count=count,
    )

    require(
        len(dataset) == count,
        "Unexpected adapter length.",
    )

    adapter_count = 0
    mask_digest = hashlib.sha256()

    for index, sample in enumerate(dataset):

        validate_sample(sample, index)

        mask_digest.update(
            sample["mask"]
            .to(torch.uint8)
            .contiguous()
            .numpy()
            .tobytes()
        )

        adapter_count += 1

        if adapter_count % 1000 == 0:

            print(
                f"Preprocessed records verified: "
                f"{adapter_count:,}/{count:,}",
                flush=True,
            )

    require(
        adapter_count == count,
        "Raw and preprocessed record counts differ.",
    )

    print(
        f"PASS: All {adapter_count:,} "
        "preprocessed records verified"
    )

    print("\n===== 4. FINAL INPUT INTEGRITY =====")

    verify_inputs(inventory, entry)

    require(
        sha256(INVENTORY) == inventory_hash,
        "Consolidated inventory changed during audit.",
    )

    free_bytes = shutil.disk_usage(
        Path.cwd()
    ).free

    require(
        free_bytes >= RESERVE_BYTES,
        "Storage fell below safety reserve.",
    )

    git_baseline = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
        encoding="utf-8",
    ).strip()

    report = {
        "revision": "A5.4.5",
        "status": "PASSED",
        "dataset": "DICHASUS-015x",
        "run": run,
        "git_baseline": git_baseline,

        "file": path.as_posix(),
        "file_bytes": entry["bytes"],
        "file_sha256": entry["sha256"],

        "inventory_sha256": inventory_hash,

        "normalization_sha256":
            inventory["original_normalization_sha256"],

        "original_protocol_sha256":
            inventory["original_protocol_sha256"],

        "adapter_sha256":
            inventory["adapter_sha256"],

        "audit_script_sha256": sha256(__file__),

        "raw_records": count,
        "preprocessed_records": adapter_count,
        "record_count_verified": True,

        "raw_tensor_shape": [32, 1024, 2],
        "raw_tensor_dtype": "float32",

        "values_per_component": values_per_component,

        "invalid_shape_records": 0,
        "nonfinite_records": 0,
        "zero_energy_records": 0,
        "invalid_preprocessing_records": 0,

        "observed_frequencies": 51,
        "requested_density": DENSITY,
        "actual_density": 51 / 1024,
        "mask_base_seed": SEED,

        "ordered_binary_mask_sha256":
            mask_digest.hexdigest().upper(),

        "raw_component_statistics": statistics,
        "raw_energy_statistics": energy_statistics,

        "raw_component_sums":
            component_sum.tolist(),

        "raw_component_squared_sums":
            component_sq_sum.tolist(),

        "raw_energy_sum":
            float(energy_values.sum()),

        "raw_energy_squared_sum":
            float(np.square(energy_values).sum()),

        "statistics_std_ddof": 0,
        "statistics_for_descriptive_analysis_only": True,

        "available_storage_gib":
            free_bytes / 1024**3,

        "external_normalization_fitted": False,
        "model_loaded": False,
        "model_inference_performed": False,
        "training_performed": False,

        "tensorflow_version": tf.__version__,
        "torch_version": str(torch.__version__),
    }

    with report_path.open("x", encoding="utf-8") as f:

        json.dump(
            report,
            f,
            indent=2,
            allow_nan=False,
        )

        f.write("\n")

    print("\n===== 5. FINAL AUDIT REPORT =====")
    print(json.dumps(report, indent=2))

    print(f"\nA5.4.5 RUN {run} COMPLETE DATASET AUDIT: PASSED")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run",
        required=True,
        choices=RUNS,
    )

    args = parser.parse_args()

    audit_run(args.run)


if __name__ == "__main__":
    main()
