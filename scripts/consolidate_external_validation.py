"""Consolidate complete external CSI campaign validation."""

import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path


VALIDATION = Path(
    "results/revision_a5/validation"
)

INVENTORY = Path(
    "results/revision_a5/acquisition/consolidated_inventory.json"
)

REPORT = VALIDATION / "consolidated_campaign_validation.json"

NORM = Path("results/csv/training_normalization.json")
PROTOCOL = Path("results/revision_a2/frozen_protocol.json")

ADAPTER = Path("src/data/dichasus_external.py")

ORIGINAL_AUDIT = Path(
    "scripts/audit_external_dataset.py"
)

CAMPAIGN_AUDIT = Path(
    "scripts/audit_external_campaign.py"
)

EXPECTED_COUNTS = {
    "0152": 13496,
    "0153": 14297,
    "0154": 15233,
    "0155": 16137,
    "0157": 14511,
    "0158": 13131,
}

EXPECTED_TOTAL = 86805

EXPECTED_BYTES = 22799940885

INVENTORY_HASH = (
    "857C2FB2F5CDE1FF3816BFD6A14DD2D197004FAF7009B58207F2FBD82FEC9646"
)

CAMPAIGN_AUDIT_HASH = (
    "EF566AC17FAC0E52D429FED0B94A79D0B85E3601C69C1F4B8038732E78040B55"
)

ORIGINAL_AUDIT_HASH = (
    "92011F78360F6D06D57B23472D1BD3388C7713CCC0D43721207D71230730310D"
)

ORIGINAL_0152_REPORT_HASH = (
    "D4290CBA536CB8D75FDD1BC2CEF8391328A70D37C97795D722AF0883BAAF3E1F"
)

PUBLISHER_URL = (
    "https://dichasus.github.io/datasets/data/dichasus-015x/"
)

VIOLATIONS = (
    "invalid_shape_records",
    "nonfinite_records",
    "zero_energy_records",
    "invalid_preprocessing_records",
)

DISALLOWED_ACTIONS = (
    "model_loaded",
    "model_inference_performed",
    "training_performed",
    "external_normalization_fitted",
)


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256(path):

    with Path(path).open("rb") as f:

        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest().upper()


def git(*args):

    return subprocess.check_output(
        ["git", *args],
        encoding="utf-8",
    ).strip()


def verify_hash(path, expected):

    require(
        sha256(path) == expected,
        f"Fingerprint mismatch: {path}",
    )


def close(a, b):

    return math.isclose(
        a, b, rel_tol=1e-9, abs_tol=1e-10
    )


def make_moment(count, stats, total=None, squared=None):

    mean = float(stats["mean"])
    std = float(stats["std"])
    minimum = float(stats["min"])
    maximum = float(stats["max"])

    require(
        count > 0
        and all(math.isfinite(x) for x in (
            mean, std, minimum, maximum
        ))
        and std >= 0
        and minimum <= mean <= maximum,
        "Invalid descriptive statistics.",
    )

    reconstructed = total is None and squared is None

    if reconstructed:

        total = count * mean
        squared = count * (std**2 + mean**2)

    require(
        total is not None
        and squared is not None
        and math.isfinite(total)
        and math.isfinite(squared)
        and squared >= 0,
        "Invalid statistical moments.",
    )

    require(
        close(total / count, mean),
        "Statistical sum disagrees with reported mean.",
    )

    require(
        close(
            squared / count,
            std**2 + mean**2,
        ),
        "Squared sum disagrees with reported variance.",
    )

    return {
        "count": count,
        "sum": total,
        "squared_sum": squared,
        "min": minimum,
        "max": maximum,
        "reconstructed": reconstructed,
    }


def pool(moments):

    count = sum(m["count"] for m in moments)

    total = math.fsum(
        m["sum"] for m in moments
    )

    squared = math.fsum(
        m["squared_sum"] for m in moments
    )

    mean = total / count

    variance = squared / count - mean**2

    require(
        math.isfinite(variance) and variance >= 0,
        "Invalid pooled variance.",
    )

    return {
        "count": count,
        "sum": total,
        "squared_sum": squared,
        "mean": mean,
        "std": math.sqrt(variance),
        "min": min(m["min"] for m in moments),
        "max": max(m["max"] for m in moments),
        "std_ddof": 0,
    }


def main():

    print("=" * 72)
    print("A5.4.6 CONSOLIDATED CAMPAIGN VALIDATION")
    print("=" * 72)

    require(
        not REPORT.exists(),
        "Consolidation report already exists.",
    )

    require(
        git("rev-parse", "HEAD")
        == git("rev-parse", "origin/main"),
        "Repository not synchronized.",
    )

    print("\n===== 1. PROTECTED INPUT INTEGRITY =====")

    verify_hash(INVENTORY, INVENTORY_HASH)
    verify_hash(CAMPAIGN_AUDIT, CAMPAIGN_AUDIT_HASH)
    verify_hash(ORIGINAL_AUDIT, ORIGINAL_AUDIT_HASH)

    inventory = read_json(INVENTORY)

    require(
        inventory["status"]
        == "ACQUISITION_INVENTORY_VERIFIED",
        "Invalid acquisition inventory.",
    )

    require(
        inventory["expected_runs"]
        == list(EXPECTED_COUNTS),
        "Unexpected campaign selection.",
    )

    require(
        inventory["acquired_runs"] == 6
        and inventory["checksum_verified_runs"] == 6
        and inventory["total_measurement_bytes"] == EXPECTED_BYTES,
        "Invalid acquisition completeness evidence.",
    )

    verify_hash(
        NORM, inventory["original_normalization_sha256"]
    )

    verify_hash(
        PROTOCOL, inventory["original_protocol_sha256"]
    )

    verify_hash(
        ADAPTER, inventory["adapter_sha256"]
    )

    verify_hash(
        "scripts/audit_external_inventory.py",
        inventory["inventory_script_sha256"],
    )

    verify_hash(
        "data/dichasus_005x/spec.json",
        inventory["original_specification_sha256"],
    )

    verify_hash(
        "data/dichasus_015x/spec.json",
        inventory["external_specification_sha256"],
    )

    verify_hash(
        VALIDATION / "full_dataset_audit_0152.json",
        ORIGINAL_0152_REPORT_HASH,
    )

    print("PASS: All protected input fingerprints")

    print("\n===== 2. VALIDATION REPORT INVENTORY =====")

    expected_reports = {
        f"full_dataset_audit_{run}.json"
        for run in EXPECTED_COUNTS
    }

    actual_reports = {
        p.name
        for p in VALIDATION.glob(
            "full_dataset_audit_*.json"
        )
    }

    require(
        actual_reports == expected_reports,
        "Unexpected validation report inventory.",
    )

    entries = {
        item["run"]: item
        for item in inventory["runs"]
    }

    require(
        len(inventory["runs"]) == 6
        and set(entries) == set(EXPECTED_COUNTS),
        "Unexpected acquisition entries.",
    )

    print("PASS: Exactly six validation reports")

    real_moments = []
    imag_moments = []
    energy_moments = []

    total_records = 0
    total_preprocessed = 0
    total_bytes = 0

    violations = {
        key: 0 for key in VIOLATIONS
    }

    runs = []

    print("\n===== 3. PER-RUN EVIDENCE RECONCILIATION =====")

    for run, expected_count in EXPECTED_COUNTS.items():

        print(f"\n--- DICHASUS-{run} ---")

        path = (
            VALIDATION / f"full_dataset_audit_{run}.json"
        )

        audit = read_json(path)
        entry = entries[run]

        require(
            git("ls-files", "--", path.as_posix()),
            f"Uncommitted validation report: {run}",
        )

        committed = subprocess.check_output([
            "git",
            "cat-file",
            "blob",
            f"HEAD:{path.as_posix()}",
        ])

        require(
            json.loads(
                committed.decode("utf-8-sig")
            ) == audit,
            f"Committed report differs: {run}",
        )

        require(
            audit["status"] == "PASSED"
            and audit["run"] == run,
            f"Validation incomplete: {run}",
        )

        require(
            audit["raw_records"] == expected_count
            and audit["preprocessed_records"] == expected_count
            and audit["record_count_verified"] is True,
            f"Publisher record count mismatch: {run}",
        )

        require(
            audit["file_sha256"] == entry["sha256"]
            and audit["file_bytes"] == entry["bytes"]
            and audit["normalization_sha256"]
                == inventory["original_normalization_sha256"]
            and audit["original_protocol_sha256"]
                == inventory["original_protocol_sha256"]
            and audit["adapter_sha256"]
                == inventory["adapter_sha256"],
            f"Audit provenance mismatch: {run}",
        )

        verify_hash(
            entry["acquisition_receipt"],
            entry["acquisition_receipt_sha256"],
        )

        require(
            Path(entry["file"]).stat().st_size
            == entry["bytes"],
            f"Measurement size changed: {run}",
        )

        expected_audit_hash = (
            ORIGINAL_AUDIT_HASH
            if run == "0152"
            else CAMPAIGN_AUDIT_HASH
        )

        require(
            audit["audit_script_sha256"]
            == expected_audit_hash,
            f"Audit implementation mismatch: {run}",
        )

        if run != "0152":

            require(
                audit["inventory_sha256"]
                == INVENTORY_HASH,
                f"Inventory provenance mismatch: {run}",
            )

        for key in VIOLATIONS:

            require(
                audit[key] == 0,
                f"Validation violation: {run}, {key}",
            )

            violations[key] += audit[key]

        for key in DISALLOWED_ACTIONS:

            require(
                audit[key] is False,
                f"Unexpected experimental action: {run}, {key}",
            )

        require(
            audit["raw_tensor_shape"] == [32, 1024, 2]
            and audit["raw_tensor_dtype"] == "float32"
            and audit["observed_frequencies"] == 51
            and audit["requested_density"] == 0.05
            and audit["actual_density"] == 51 / 1024
            and audit["mask_base_seed"] == 42
            and audit["statistics_std_ddof"] == 0
            and audit["statistics_for_descriptive_analysis_only"]
                is True,
            f"Preprocessing protocol mismatch: {run}",
        )

        mask_hash = audit["ordered_binary_mask_sha256"]

        require(
            len(mask_hash) == 64
            and all(
                c in "0123456789ABCDEF"
                for c in mask_hash
            ),
            f"Invalid mask fingerprint: {run}",
        )

        component_count = expected_count * 32 * 1024

        require(
            audit["values_per_component"]
            == component_count,
            f"Component count mismatch: {run}",
        )

        stats = audit["raw_component_statistics"]
        energy = audit["raw_energy_statistics"]

        require(
            stats["real"]["values"] == component_count
            and stats["imag"]["values"] == component_count,
            f"Component statistics count mismatch: {run}",
        )

        if run == "0152":

            real = make_moment(
                component_count, stats["real"]
            )

            imag = make_moment(
                component_count, stats["imag"]
            )

            energy_moment = make_moment(
                expected_count, energy
            )

            moment_source = (
                "reconstructed_from_saved_population_statistics"
            )

        else:

            sums = audit["raw_component_sums"]
            squared = audit["raw_component_squared_sums"]

            real = make_moment(
                component_count,
                stats["real"],
                sums[0],
                squared[0],
            )

            imag = make_moment(
                component_count,
                stats["imag"],
                sums[1],
                squared[1],
            )

            energy_moment = make_moment(
                expected_count,
                energy,
                audit["raw_energy_sum"],
                audit["raw_energy_squared_sum"],
            )

            moment_source = "retained_streaming_moments"

        require(
            energy_moment["min"] > 0,
            f"Nonpositive minimum energy: {run}",
        )

        require(
            close(
                real["squared_sum"] + imag["squared_sum"],
                energy_moment["sum"],
            ),
            f"Component and energy moments disagree: {run}",
        )

        real_moments.append(real)
        imag_moments.append(imag)
        energy_moments.append(energy_moment)

        total_records += audit["raw_records"]
        total_preprocessed += audit["preprocessed_records"]
        total_bytes += entry["bytes"]

        runs.append({
            "run": run,
            "publisher_record_count": expected_count,
            "verified_raw_records": audit["raw_records"],
            "verified_preprocessed_records":
                audit["preprocessed_records"],
            "publisher_count_difference": (
                audit["raw_records"] - expected_count
            ),
            "file": entry["file"],
            "file_bytes": entry["bytes"],
            "file_sha256": entry["sha256"],
            "publisher_md5": entry["publisher_md5"],
            "validation_report": path.as_posix(),
            "validation_report_sha256": sha256(path),
            "audit_script_sha256": expected_audit_hash,
            "ordered_binary_mask_sha256": mask_hash,
            "raw_component_statistics": stats,
            "raw_energy_statistics": energy,
            "moment_source": moment_source,
            "status": "PASSED",
        })

        print(
            f"PASS: Publisher and decoded count = "
            f"{expected_count:,}"
        )

        print("PASS: Acquisition and validation provenance")
        print("PASS: Frozen preprocessing configuration")
        print("PASS: Statistical consistency")
        print("PASS: Zero numerical violations")

    print("\n===== 4. CAMPAIGN COMPLETENESS =====")

    require(
        total_records == EXPECTED_TOTAL
        and total_preprocessed == EXPECTED_TOTAL,
        "Incomplete campaign record counts.",
    )

    require(
        total_bytes == EXPECTED_BYTES,
        "Unexpected campaign byte count.",
    )

    require(
        all(value == 0 for value in violations.values()),
        "Campaign contains numerical violations.",
    )

    print(f"PASS: All {total_records:,} raw records")
    print(f"PASS: All {total_preprocessed:,} preprocessed records")
    print("PASS: Complete agreement with publisher counts")

    print("\n===== 5. WEIGHTED CAMPAIGN STATISTICS =====")

    pooled_real = pool(real_moments)
    pooled_imag = pool(imag_moments)
    pooled_energy = pool(energy_moments)

    require(
        pooled_real["count"]
        == pooled_imag["count"]
        == total_records * 32 * 1024,
        "Unexpected pooled component counts.",
    )

    require(
        pooled_energy["count"] == total_records,
        "Unexpected pooled energy count.",
    )

    require(
        close(
            pooled_real["squared_sum"]
            + pooled_imag["squared_sum"],
            pooled_energy["sum"],
        ),
        "Pooled component and energy moments disagree.",
    )

    pooled = {
        "real": pooled_real,
        "imag": pooled_imag,
        "energy": pooled_energy,
    }

    print(json.dumps(pooled, indent=2))

    print("\n===== 6. FINAL INTEGRITY AND STORAGE =====")

    verify_hash(INVENTORY, INVENTORY_HASH)
    verify_hash(CAMPAIGN_AUDIT, CAMPAIGN_AUDIT_HASH)
    verify_hash(ORIGINAL_AUDIT, ORIGINAL_AUDIT_HASH)

    for item in runs:

        verify_hash(
            item["validation_report"],
            item["validation_report_sha256"],
        )

    verify_hash(
        NORM, inventory["original_normalization_sha256"]
    )

    verify_hash(
        PROTOCOL, inventory["original_protocol_sha256"]
    )

    free_bytes = shutil.disk_usage(Path.cwd()).free

    require(
        free_bytes >= 5 * 1024**3,
        "Storage below safety reserve.",
    )

    report = {
        "revision": "A5.4.6",
        "status": "COMPLETE_CAMPAIGN_VALIDATION_PASSED",
        "dataset": "DICHASUS-015x",
        "dataset_doi": "10.18419/DARUS-2202",
        "dataset_version": "1.0",
        "publisher_count_source": PUBLISHER_URL,
        "publisher_counts_verified_date": "2026-12-16",
        "git_baseline": git("rev-parse", "HEAD"),
        "inventory_sha256": INVENTORY_HASH,
        "consolidation_script_sha256": sha256(__file__),
        "original_audit_script_sha256": ORIGINAL_AUDIT_HASH,
        "campaign_audit_script_sha256": CAMPAIGN_AUDIT_HASH,
        "normalization_sha256":
            inventory["original_normalization_sha256"],
        "original_protocol_sha256":
            inventory["original_protocol_sha256"],
        "adapter_sha256": inventory["adapter_sha256"],
        "published_runs": 6,
        "validated_runs": 6,
        "publisher_total_records": EXPECTED_TOTAL,
        "verified_raw_records": total_records,
        "verified_preprocessed_records": total_preprocessed,
        "publisher_record_count_difference": 0,
        "excluded_records": 0,
        "total_measurement_bytes": total_bytes,
        "total_measurement_gib": total_bytes / 1024**3,
        "complex_channel_coefficients":
            total_records * 32 * 1024,
        "raw_scalar_csi_values":
            total_records * 32 * 1024 * 2,
        "raw_tensor_shape": [32, 1024, 2],
        "raw_tensor_dtype": "float32",
        "validation_violations": violations,
        "observed_frequencies": 51,
        "requested_density": 0.05,
        "actual_density": 51 / 1024,
        "mask_base_seed": 42,
        "mask_seed_policy":
            "base seed plus run-local sample index",
        "mask_sequence_reused_across_runs": True,
        "pooled_statistics": pooled,
        "statistics_std_ddof": 0,
        "statistics_for_descriptive_analysis_only": True,
        "pooled_percentiles_computed": False,
        "moment_reconstruction_runs": ["0152"],
        "raw_files_rehashed_in_this_step": False,
        "raw_files_redecoded_in_this_step": False,
        "available_storage_gib": free_bytes / 1024**3,
        "minimum_storage_reserve_gib": 5,
        "model_loaded": False,
        "model_inference_performed": False,
        "training_performed": False,
        "external_normalization_fitted": False,
        "model_input_dependency_audit_completed": False,
        "external_evaluation_authorized": False,
        "runs": runs,
    }

    with REPORT.open("x", encoding="utf-8") as f:

        json.dump(
            report, f, indent=2, allow_nan=False
        )

        f.write("\n")

    print("\n===== 7. FINAL CONSOLIDATION SUMMARY =====")

    print("Validated runs:", report["validated_runs"])
    print("Publisher records:", EXPECTED_TOTAL)
    print("Verified raw records:", total_records)
    print("Verified preprocessed records:", total_preprocessed)
    print("Excluded records:", report["excluded_records"])
    print("Validation violations:", violations)

    print(
        "Raw scalar CSI values:",
        report["raw_scalar_csi_values"],
    )

    print("Remaining storage GiB:", free_bytes / 1024**3)
    print("Report:", REPORT)
    print("Report SHA-256:", sha256(REPORT))

    print("\nA5.4.6 CONSOLIDATED CAMPAIGN VALIDATION: PASSED")


if __name__ == "__main__":
    main()
