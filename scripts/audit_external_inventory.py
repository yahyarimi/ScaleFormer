"""Consolidated acquisition integrity audit for DICHASUS-015x."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path


ROOT = Path("data/dichasus_015x")
ACQUISITION = Path("results/revision_a5/acquisition")
VALIDATION = Path("results/revision_a5/validation")

REPORT = ACQUISITION / "consolidated_inventory.json"

NORM = Path("results/csv/training_normalization.json")
PROTOCOL = Path("results/revision_a2/frozen_protocol.json")

NORM_HASH = (
    "B0CD7750F470D78B4BEBF86E0BB622E17809B17051BDD4346740B2788C14A9CA"
)

PROTOCOL_HASH = (
    "15117C3C1DABF3BF93F0F589349A21E0C2D3A87AB6AF32703327448C403216E9"
)

SPEC_HASH = (
    "98F3573CFF1050B36E3B7C5FA0B2878501E2BC4840DF60D05787A95986AE0A46"
)

ORIGINAL_SPEC_HASH = (
    "B8AEF22CFFB746C800FB86EFEC08C895CE5263A6DC3F362104084D0A6246D972"
)

EXPECTED = {
    "0152": {
        "id": 68404,
        "bytes": 3544818872,
        "md5": "1484c239cf6286a11adeece654006864",
        "sha256": "44719D15310BCCC9271788B22597D0AAEB15B7544587EC7CC9BA171F96850737",
        "acquisition_commit": "3333f18",
    },
    "0153": {
        "id": 68405,
        "bytes": 3755207129,
        "md5": "ca63ee98f9d972b00531f3cccea76769",
        "sha256": "D883A098D3FBA304D38B3456B7BC6ECAB8BF98E4BC6097148F118F6C0692157B",
        "acquisition_commit": "01402ea",
    },
    "0154": {
        "id": 68406,
        "bytes": 4001054081,
        "md5": "c50fbaa700bfaabd1f30d143c0ecfada",
        "sha256": "0FBC9F17E0C86D877D76A951167755C1B0C1894AE8793ED55C09540A8173B30C",
        "acquisition_commit": "5819c29",
    },
    "0155": {
        "id": 68407,
        "bytes": 4238496009,
        "md5": "342961451b55b015d282f4015808f50d",
        "sha256": "13BEFB60BC01F721BDBFD835140E6467EBD1E5E396EA6F7FCEC13F1355F48BDD",
        "acquisition_commit": "9c8452e",
    },
    "0157": {
        "id": 68408,
        "bytes": 3811415727,
        "md5": "23784e763380f3386ab45fef3dde12a4",
        "sha256": "887534F10B6159DA1336C422F92A41750B1010E134AD499AE6AE48021FFF1955",
        "acquisition_commit": "3172ade",
    },
    "0158": {
        "id": 68409,
        "bytes": 3448949067,
        "md5": "8cb7461e3d62da46f02de3f9756ab3ca",
        "sha256": "0A3B8DF48A518904F3B34E7AD7F42DD1AD4623D5BEC2A5C8E71E290EBC3B6F59",
        "acquisition_commit": "ccf57c6",
    },
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_json(path):
    return Path(path).read_text(
        encoding="utf-8-sig"
    )


def read_json(path):
    return json.loads(load_json(path))


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest().upper()


def calculate_checksums(path):
    """Calculate both fingerprints in one streaming pass."""

    md5 = hashlib.md5()
    sha = hashlib.sha256()

    with Path(path).open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            md5.update(chunk)
            sha.update(chunk)

    return md5.hexdigest(), sha.hexdigest().upper()


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        text=True,
    ).strip()


def verify_git_exclusion(path):

    result = subprocess.run(
        ["git", "check-ignore", "-q", "--", str(path)]
    )

    require(
        result.returncode == 0,
        f"Raw data path is not ignored: {path}",
    )

    require(
        not git("ls-files", "--", str(path)),
        f"Raw data is tracked by Git: {path}",
    )


def verify_original_inputs():

    checks = {
        NORM: NORM_HASH,
        PROTOCOL: PROTOCOL_HASH,
        ROOT / "spec.json": SPEC_HASH,
        Path("data/dichasus_005x/spec.json"):
            ORIGINAL_SPEC_HASH,
    }

    for path, expected_hash in checks.items():

        require(
            sha256(path) == expected_hash,
            f"Fingerprint mismatch: {path}",
        )

        print(f"PASS: {path}")


def main():

    print("=" * 72)
    print("A5.4.4 CONSOLIDATED EXTERNAL ACQUISITION AUDIT")
    print("=" * 72)

    require(not REPORT.exists(), "Inventory already exists.")

    head = git("rev-parse", "HEAD")

    require(
        head.startswith("ccf57c6"),
        "Unexpected repository baseline.",
    )

    print("\n===== 1. ORIGINAL INPUT INTEGRITY =====")

    verify_original_inputs()

    adapter_report = read_json(
        VALIDATION / "adapter_verification.json"
    )

    require(
        adapter_report["status"] == "PASSED",
        "Adapter verification incomplete.",
    )

    require(
        sha256("src/data/dichasus_external.py")
        == adapter_report["adapter_sha256"],
        "External adapter changed.",
    )

    require(
        sha256("scripts/verify_external_adapter.py")
        == adapter_report["verification_script_sha256"],
        "Adapter verification script changed.",
    )

    print("PASS: Verified adapter implementation")

    print("\n===== 2. COMPLETE FILE INVENTORY =====")

    expected_files = {
        f"dichasus-{run}.tfrecords"
        for run in EXPECTED
    }

    actual_files = {
        path.name
        for path in ROOT.glob("*.tfrecords")
        if path.is_file()
    }

    require(
        actual_files == expected_files,
        "External measurement inventory mismatch.",
    )

    expected_receipts = {
        f"acquisition_{run}.json"
        for run in EXPECTED
    }

    actual_receipts = {
        path.name
        for path in ACQUISITION.glob("acquisition_*.json")
    }

    require(
        actual_receipts == expected_receipts,
        "Acquisition receipt inventory mismatch.",
    )

    require(
        not list(ROOT.glob("*.tfrecords.part")),
        "Unresolved partial measurement downloads exist.",
    )

    print("PASS: Exactly six external measurement files")
    print("PASS: Exactly six acquisition receipts")
    print("PASS: No partial measurement downloads")

    print("\n===== 3. COMPLETE FINGERPRINT VERIFICATION =====")

    inventory = []
    total_bytes = 0

    for run, expected in EXPECTED.items():

        filename = f"dichasus-{run}.tfrecords"

        file_path = ROOT / filename

        receipt_path = (
            ACQUISITION / f"acquisition_{run}.json"
        )

        receipt = read_json(receipt_path)
        measurement = receipt["measurement_file"]

        print(f"\n--- DICHASUS-{run} ---", flush=True)

        require(
            receipt["status"] == "ACQUISITION_VERIFIED",
            f"Invalid acquisition status: {run}",
        )

        require(
            receipt["dataset"] == "DICHASUS-015x"
            and receipt["dataset_doi"] == "10.18419/DARUS-2202"
            and receipt["dataset_version"] == "1.0",
            f"Unexpected dataset provenance: {run}",
        )

        require(
            measurement["publisher_file_id"] == expected["id"]
            and measurement["filename"] == filename
            and measurement["bytes"] == expected["bytes"]
            and measurement["publisher_md5"] == expected["md5"]
            and measurement["verified_md5"] == expected["md5"]
            and measurement["sha256"] == expected["sha256"],
            f"Acquisition receipt mismatch: {run}",
        )

        require(
            receipt["original_protocol_sha256"] == PROTOCOL_HASH
            and receipt["original_normalization_sha256"] == NORM_HASH
            and receipt["specification"]["sha256"] == SPEC_HASH,
            f"Original input provenance mismatch: {run}",
        )

        require(
            file_path.stat().st_size == expected["bytes"],
            f"File size mismatch: {run}",
        )

        verify_git_exclusion(file_path)

        committed_receipt = subprocess.check_output(
            ["git", "cat-file", "blob",
             f'{expected["acquisition_commit"]}:{receipt_path.as_posix()}']
        ).decode("utf-8-sig")

        require(
            json.loads(committed_receipt.lstrip("\ufeff")) == receipt,
            f"Committed receipt differs from local receipt: {run}",
        )

        print("PASS: Receipt and Git provenance")
        print("PASS: Exact byte count")
        print("PASS: Raw data excluded from Git")

        print("Calculating MD5 and SHA-256...", flush=True)

        md5, sha = calculate_checksums(file_path)

        require(
            md5 == expected["md5"],
            f"Publisher MD5 mismatch: {run}",
        )

        require(
            sha == expected["sha256"],
            f"SHA-256 mismatch: {run}",
        )

        print("PASS: Publisher MD5")
        print("PASS: Acquisition SHA-256")

        inventory.append({
            "run": run,
            "file": file_path.as_posix(),
            "publisher_file_id": expected["id"],
            "bytes": expected["bytes"],
            "publisher_md5": md5,
            "sha256": sha,
            "acquisition_receipt": receipt_path.as_posix(),
            "acquisition_receipt_sha256": sha256(receipt_path),
            "acquisition_commit": expected["acquisition_commit"],
            "acquisition_integrity": "PASSED",
            "record_level_validation": "PENDING",
            "verified_record_count": None,
        })

        total_bytes += expected["bytes"]

    require(
        total_bytes == 22799940885,
        "Total dataset byte count mismatch.",
    )

    print("\n===== 4. EXISTING RUN 0152 VALIDATION =====")

    audit_path = VALIDATION / "full_dataset_audit_0152.json"
    audit = read_json(audit_path)

    require(
        audit["status"] == "PASSED"
        and audit["raw_records"] == 13496
        and audit["preprocessed_records"] == 13496
        and audit["record_count_verified"] is True
        and audit["file_sha256"] == EXPECTED["0152"]["sha256"]
        and audit["normalization_sha256"] == NORM_HASH
        and audit["original_protocol_sha256"] == PROTOCOL_HASH,
        "Run 0152 validation evidence is invalid.",
    )

    for key in (
        "invalid_shape_records",
        "nonfinite_records",
        "zero_energy_records",
        "invalid_preprocessing_records",
    ):
        require(
            audit[key] == 0,
            f"Run 0152 contains validation violations: {key}",
        )

    require(
        sha256("scripts/audit_external_dataset.py")
        == audit["audit_script_sha256"],
        "Original dataset audit implementation changed.",
    )

    inventory[0]["record_level_validation"] = "PASSED"
    inventory[0]["verified_record_count"] = 13496
    inventory[0]["validation_report"] = audit_path.as_posix()
    inventory[0]["validation_report_sha256"] = sha256(audit_path)

    print("PASS: Existing 13,496-record validation evidence")

    print("\n===== 5. STORAGE SAFETY =====")

    free_bytes = shutil.disk_usage(ROOT.resolve()).free

    require(
        free_bytes >= 5 * 1024**3,
        "Available storage below the 5 GiB safety reserve.",
    )

    print("Total dataset bytes:", total_bytes)
    print("Total dataset GiB:", total_bytes / 1024**3)
    print("Remaining storage GiB:", free_bytes / 1024**3)

    print("\n===== 6. FINAL INPUT INTEGRITY =====")

    verify_original_inputs()

    report = {
        "revision": "A5.4.4",
        "status": "ACQUISITION_INVENTORY_VERIFIED",
        "dataset": "DICHASUS-015x",
        "dataset_doi": "10.18419/DARUS-2202",
        "dataset_version": "1.0",
        "git_baseline": head,
        "expected_runs": list(EXPECTED),
        "acquired_runs": len(inventory),
        "checksum_verified_runs": len(inventory),
        "record_level_validated_runs": 1,
        "record_level_pending_runs": 5,
        "verified_records_so_far": 13496,
        "total_campaign_record_count": None,
        "total_measurement_bytes": total_bytes,
        "total_measurement_gib": total_bytes / 1024**3,
        "available_storage_gib": free_bytes / 1024**3,
        "minimum_storage_reserve_gib": 5,
        "original_normalization_sha256": NORM_HASH,
        "original_protocol_sha256": PROTOCOL_HASH,
        "original_specification_sha256": ORIGINAL_SPEC_HASH,
        "external_specification_sha256": SPEC_HASH,
        "adapter_sha256": adapter_report["adapter_sha256"],
        "inventory_script_sha256": sha256(__file__),
        "selection_policy": (
            "All six published measurement runs; "
            "no performance-based exclusion"
        ),
        "model_loaded": False,
        "model_inference_performed": False,
        "training_performed": False,
        "external_normalization_fitted": False,
        "runs": inventory,
    }

    REPORT.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("\n===== 7. CONSOLIDATED INVENTORY =====")
    print(json.dumps(report, indent=2))

    print("\nA5.4.4 CONSOLIDATED ACQUISITION AUDIT: PASSED")


if __name__ == "__main__":
    main()
