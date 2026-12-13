"""CPU-only verification of external CSI preprocessing."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import hashlib
from itertools import islice
from pathlib import Path

import torch
import tensorflow as tf

from src.data.dichasus import DichasusDataset
from src.data.dichasus_external import ExternalCSIDataset


N = 32
SEED = 42
DENSITY = 0.05

NORM = Path("results/csv/training_normalization.json")
SOURCE = Path("data/dichasus_005x")
EXTERNAL = Path("data/dichasus_015x/dichasus-0152.tfrecords")

REPORT = Path("results/revision_a5/validation/adapter_verification.json")

NORM_HASH = (
    "B0CD7750F470D78B4BEBF86E0BB622E17809B17051BDD4346740B2788C14A9CA"
)

EXTERNAL_HASH = (
    "44719D15310BCCC9271788B22597D0AAEB15B7544587EC7CC9BA171F96850737"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest().upper()


def validate_sample(sample, index):

    target = sample["target"]
    observed = sample["observed"]
    mask = sample["mask"]

    require(
        tuple(target.shape) == (2, 32, 1024),
        "Invalid target shape.",
    )

    require(
        tuple(observed.shape) == (2, 32, 1024),
        "Invalid observed shape.",
    )

    require(
        tuple(mask.shape) == (1, 32, 1024),
        "Invalid mask shape.",
    )

    require(target.dtype == torch.float32, "Invalid target dtype.")
    require(observed.dtype == torch.float32, "Invalid observed dtype.")

    require(
        sample["sample_index"].item() == index,
        "Incorrect sample ordering.",
    )

    require(
        torch.isfinite(target).all().item(),
        "Nonfinite target.",
    )

    require(
        torch.isfinite(observed).all().item(),
        "Nonfinite observations.",
    )

    require(
        ((mask == 0) | (mask == 1)).all().item(),
        "Mask is not binary.",
    )

    require(
        (mask.sum(dim=-1) == 51).all().item(),
        "Incorrect observed frequency count.",
    )

    require(
        torch.equal(
            mask,
            mask[:, :1, :].expand_as(mask),
        ),
        "Different frequency masks across antennas.",
    )

    measured = mask.bool().expand_as(target)

    require(
        torch.equal(observed[measured], target[measured]),
        "Measured-value preservation failed.",
    )

    require(
        torch.count_nonzero(observed[~measured]).item() == 0,
        "Missing locations are not zero.",
    )


def compare_samples(a, b, index):

    for key in ("target", "observed", "mask", "sample_index"):
        require(
            torch.equal(a[key], b[key]),
            f"Tensor mismatch: record {index}, field {key}",
        )


def main():

    require(not REPORT.exists(), "Report already exists.")

    print("=" * 70)
    print("A5.3.4 EXTERNAL ADAPTER VERIFICATION")
    print("=" * 70)

    require(
        not tf.config.list_physical_devices("GPU"),
        "TensorFlow GPU must be disabled.",
    )

    require(sha256(NORM) == NORM_HASH, "Normalization changed.")

    print("PASS: Original normalization fingerprint")

    require(
        EXTERNAL.stat().st_size == 3544818872,
        "External dataset size changed.",
    )

    print("Verifying external measurement fingerprint...")

    require(
        sha256(EXTERNAL) == EXTERNAL_HASH,
        "External dataset fingerprint changed.",
    )

    print("PASS: External measurement fingerprint")

    original = DichasusDataset(
        data_root=SOURCE,
        split="val",
        normalization_path=NORM,
        density=DENSITY,
        pattern="random",
        seed=SEED,
    )

    source_adapter = ExternalCSIDataset(
        file_path=SOURCE / "dichasus-0056.tfrecords",
        normalization_path=NORM,
        density=DENSITY,
        seed=SEED,
        expected_count=5220,
    )

    checked = 0

    print("\n===== ORIGINAL PREPROCESSING EQUIVALENCE =====")

    for index, (a, b) in enumerate(
        islice(zip(original, source_adapter), N)
    ):
        validate_sample(a, index)
        validate_sample(b, index)
        compare_samples(a, b, index)
        checked += 1

    require(checked == N, "Insufficient original records.")

    print(f"PASS: {checked}/{N} original records")
    print("Target tensors: EXACT MATCH")
    print("Observed tensors: EXACT MATCH")
    print("Mask tensors: EXACT MATCH")
    print("Sample indices: EXACT MATCH")

    external = ExternalCSIDataset(
        file_path=EXTERNAL,
        normalization_path=NORM,
        density=DENSITY,
        seed=SEED,
    )

    print("\n===== EXTERNAL RECORD VALIDATION =====")

    checked_external = 0

    for index, sample in enumerate(islice(external, N)):
        validate_sample(sample, index)
        checked_external += 1

    require(
        checked_external == N,
        "Insufficient external records.",
    )

    print(f"PASS: {checked_external}/{N} external records")

    print("\n===== EXTERNAL DETERMINISM =====")

    repeated = 0

    for index, (a, b) in enumerate(
        islice(zip(external, external), N)
    ):
        compare_samples(a, b, index)
        repeated += 1

    require(repeated == N, "Incomplete determinism check.")

    print(f"PASS: {repeated}/{N} repeated records")

    report = {
        "revision": "A5.3.4",
        "status": "PASSED",
        "original_records_compared": checked,
        "external_records_validated": checked_external,
        "external_determinism_records": repeated,
        "original_preprocessing_exact_match": True,
        "target_exact_match": True,
        "observed_exact_match": True,
        "mask_exact_match": True,
        "sample_index_exact_match": True,
        "external_determinism_exact_match": True,
        "external_run": "0152",
        "external_sha256": EXTERNAL_HASH,
        "normalization_sha256": NORM_HASH,
        "adapter_sha256": sha256(
            "src/data/dichasus_external.py"
        ),
        "verification_script_sha256": sha256(__file__),
        "mask_base_seed": SEED,
        "requested_density": DENSITY,
        "observed_frequencies": 51,
        "full_external_count_verified": False,
        "full_external_integrity_verified": False,
        "external_normalization_fitted": False,
        "model_loaded": False,
        "model_inference_performed": False,
        "training_performed": False,
        "tensorflow_version": tf.__version__,
        "torch_version": str(torch.__version__),
    }

    REPORT.parent.mkdir(parents=True, exist_ok=True)

    REPORT.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== VERIFICATION REPORT =====")
    print(json.dumps(report, indent=2))

    print("\nA5.3.4 EXTERNAL ADAPTER VERIFICATION: PASSED")


if __name__ == "__main__":
    main()
