"""Complete CPU-only external CSI integrity audit."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import hashlib
from pathlib import Path

import numpy as np
import tensorflow as tf
import torch

from src.data.dichasus_external import (
    ExternalCSIDataset,
    stream_raw_csi,
)

from scripts.verify_external_adapter import validate_sample


ROOT = Path("data/dichasus_015x")
FILE = ROOT / "dichasus-0152.tfrecords"

NORM = Path("results/csv/training_normalization.json")

ACQUISITION = Path(
    "results/revision_a5/acquisition/acquisition_0152.json"
)

ADAPTER_REPORT = Path(
    "results/revision_a5/validation/adapter_verification.json"
)

REPORT = Path(
    "results/revision_a5/validation/full_dataset_audit_0152.json"
)

EXPECTED_BYTES = 3544818872

EXPECTED_HASH = (
    "44719D15310BCCC9271788B22597D0AAEB15B7544587EC7CC9BA171F96850737"
)

NORM_HASH = (
    "B0CD7750F470D78B4BEBF86E0BB622E17809B17051BDD4346740B2788C14A9CA"
)

PROTOCOL = Path(
    "results/revision_a2/frozen_protocol.json"
)

PROTOCOL_HASH = (
    "15117C3C1DABF3BF93F0F589349A21E0C2D3A87AB6AF32703327448C403216E9"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest().upper()


def load_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def main():

    print("=" * 72)
    print("A5.4.1 COMPLETE EXTERNAL DATASET INTEGRITY AUDIT")
    print("=" * 72)

    require(not REPORT.exists(), "Audit report already exists.")

    torch.set_num_threads(1)

    require(
        not tf.config.list_physical_devices("GPU"),
        "TensorFlow GPU must remain disabled.",
    )

    require(
        not torch.cuda.is_available(),
        "PyTorch CUDA must remain disabled during this audit.",
    )

    acquisition = load_json(ACQUISITION)
    adapter_report = load_json(ADAPTER_REPORT)

    require(
        acquisition["status"] == "ACQUISITION_VERIFIED",
        "Acquisition receipt is invalid.",
    )

    require(
        acquisition["measurement_file"]["sha256"]
        == EXPECTED_HASH,
        "Unexpected acquisition fingerprint.",
    )

    require(
        adapter_report["status"] == "PASSED",
        "Adapter verification is incomplete.",
    )

    require(
        sha256("src/data/dichasus_external.py")
        == adapter_report["adapter_sha256"],
        "Adapter implementation changed.",
    )

    require(
        sha256("scripts/verify_external_adapter.py")
        == adapter_report["verification_script_sha256"],
        "Adapter verification implementation changed.",
    )

    require(
        FILE.stat().st_size == EXPECTED_BYTES,
        "Unexpected external file size.",
    )

    print("\n===== INPUT INTEGRITY =====")

    require(
        sha256(FILE) == EXPECTED_HASH,
        "External dataset fingerprint changed.",
    )

    require(
        sha256(NORM) == NORM_HASH,
        "Original normalization changed.",
    )

    require(
        sha256(PROTOCOL) == PROTOCOL_HASH,
        "Original protocol changed.",
    )

    print("PASS: External dataset fingerprint")
    print("PASS: Original normalization fingerprint")
    print("PASS: Original frozen protocol")
    print("PASS: Verified adapter implementation")

    count = 0

    component_sum = np.zeros(2, dtype=np.float64)
    component_sq_sum = np.zeros(2, dtype=np.float64)

    component_min = np.full(2, np.inf)
    component_max = np.full(2, -np.inf)

    energies = []

    print("\n===== PASS 1: COMPLETE RAW CSI SCAN =====")

    for index, tensor in enumerate(stream_raw_csi(FILE)):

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

    require(count > 0, "External dataset is empty.")

    print(f"\nPASS: All {count:,} raw records decoded")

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

    energy_values = np.asarray(
        energies,
        dtype=np.float64,
    )

    statistics = {}

    for index, name in enumerate(("real", "imag")):

        statistics[name] = {
            "mean": float(means[index]),
            "std": float(stds[index]),
            "min": float(component_min[index]),
            "max": float(component_max[index]),
            "values": values_per_component,
        }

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

    print("\n===== PASS 2: COMPLETE ADAPTER SCAN =====")

    dataset = ExternalCSIDataset(
        file_path=FILE,
        normalization_path=NORM,
        density=0.05,
        seed=42,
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
        f"\nPASS: All {adapter_count:,} "
        "preprocessed records verified"
    )

    print("\n===== FINAL INPUT INTEGRITY =====")

    require(
        sha256(FILE) == EXPECTED_HASH,
        "Dataset changed during validation.",
    )

    require(
        sha256(NORM) == NORM_HASH,
        "Normalization changed during validation.",
    )

    require(
        sha256(PROTOCOL) == PROTOCOL_HASH,
        "Original protocol changed during validation.",
    )

    print("PASS: All input fingerprints preserved")

    report = {
        "revision": "A5.4.1",
        "status": "PASSED",
        "dataset": "DICHASUS-015x",
        "run": "0152",
        "file": FILE.as_posix(),
        "file_bytes": EXPECTED_BYTES,
        "file_sha256": EXPECTED_HASH,
        "normalization_sha256": NORM_HASH,
        "original_protocol_sha256": PROTOCOL_HASH,
        "adapter_sha256": sha256(
            "src/data/dichasus_external.py"
        ),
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
        "requested_density": 0.05,
        "actual_density": 51 / 1024,
        "mask_base_seed": 42,
        "ordered_binary_mask_sha256":
            mask_digest.hexdigest().upper(),
        "raw_component_statistics": statistics,
        "raw_energy_statistics": energy_statistics,
        "statistics_std_ddof": 0,
        "statistics_for_descriptive_analysis_only": True,
        "external_normalization_fitted": False,
        "model_loaded": False,
        "model_inference_performed": False,
        "training_performed": False,
        "tensorflow_version": tf.__version__,
        "torch_version": str(torch.__version__),
    }

    REPORT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    print("\n===== FINAL AUDIT REPORT =====")
    print(json.dumps(report, indent=2))

    print("\nA5.4.1 COMPLETE DATASET AUDIT: PASSED")


if __name__ == "__main__":
    main()
