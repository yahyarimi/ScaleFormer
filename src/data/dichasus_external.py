"""Streaming CSI adapter for frozen cross-campaign evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import tensorflow as tf
import torch
from torch.utils.data import IterableDataset, get_worker_info

from src.data.dichasus import (
    CSINormalizer,
    NUM_ANTENNAS,
    NUM_SUBCARRIERS,
)
from src.data.masking import (
    apply_observation_mask,
    make_frequency_mask,
)


CSI_SHAPE = (NUM_ANTENNAS, NUM_SUBCARRIERS, 2)

CSI_FEATURES = {
    "csi": tf.io.FixedLenFeature([], tf.string),
}


def parse_external_csi(record):
    features = tf.io.parse_single_example(
        record,
        CSI_FEATURES,
    )

    csi = tf.io.parse_tensor(
        features["csi"],
        out_type=tf.float32,
    )

    return tf.ensure_shape(csi, CSI_SHAPE)


def stream_raw_csi(file_path: str | Path):

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(path)

    dataset = tf.data.TFRecordDataset(
        [str(path)],
        num_parallel_reads=1,
    )

    options = tf.data.Options()
    options.deterministic = True
    options.threading.private_threadpool_size = 2
    options.threading.max_intra_op_parallelism = 1

    dataset = dataset.with_options(options)

    dataset = dataset.map(
        parse_external_csi,
        num_parallel_calls=1,
        deterministic=True,
    )

    return dataset.prefetch(1)


class ExternalCSIDataset(IterableDataset):
    """Evaluation-only dataset with original preprocessing.

    One measurement run is streamed in stored record order.
    Sample indices restart from zero for each run.

    No localization metadata, external normalization fitting,
    augmentation, shuffling or epoch-dependent masking is used.
    """

    def __init__(
        self,
        file_path: str | Path,
        normalization_path: str | Path,
        density: float = 0.05,
        seed: int = 42,
        expected_count: int | None = None,
    ):
        super().__init__()

        self.file_path = Path(file_path)

        if not self.file_path.is_file():
            raise FileNotFoundError(self.file_path)

        self.normalizer = CSINormalizer(normalization_path)

        self.density = float(density)
        self.seed = int(seed)
        self.expected_count = expected_count

        if not 0 < self.density <= 1:
            raise ValueError("Invalid observation density.")

        if self.seed < 0:
            raise ValueError("Seed must be nonnegative.")

        if expected_count is not None and expected_count <= 0:
            raise ValueError("Expected count must be positive.")

    def __len__(self):
        if self.expected_count is None:
            raise TypeError(
                "Record count must be independently verified."
            )

        return self.expected_count

    def __iter__(self) -> Iterator[dict]:

        if get_worker_info() is not None:
            raise RuntimeError(
                "External evaluation requires num_workers=0."
            )

        count = 0

        for index, csi in enumerate(
            stream_raw_csi(self.file_path)
        ):
            if (
                self.expected_count is not None
                and index >= self.expected_count
            ):
                raise RuntimeError(
                    "Unexpected additional external record."
                )

            raw = csi.numpy()

            if raw.shape != CSI_SHAPE:
                raise RuntimeError(
                    f"Invalid CSI shape at record {index}."
                )

            if raw.dtype != np.float32:
                raise RuntimeError(
                    f"Invalid CSI dtype at record {index}."
                )

            if not np.isfinite(raw).all():
                raise RuntimeError(
                    f"Nonfinite CSI at record {index}."
                )

            if not np.any(raw != 0):
                raise RuntimeError(
                    f"Zero-energy CSI at record {index}."
                )

            normalized = self.normalizer.normalize(raw)

            if not np.isfinite(normalized).all():
                raise RuntimeError(
                    f"Invalid normalized CSI at record {index}."
                )

            target = torch.from_numpy(normalized)

            mask = make_frequency_mask(
                num_antennas=NUM_ANTENNAS,
                num_subcarriers=NUM_SUBCARRIERS,
                density=self.density,
                pattern="random",
                seed=self.seed + index,
            )

            observed = apply_observation_mask(
                target,
                mask,
            )

            count += 1

            yield {
                "observed": observed,
                "target": target,
                "mask": mask.unsqueeze(0),
                "sample_index": torch.tensor(
                    index,
                    dtype=torch.long,
                ),
            }

        if count == 0:
            raise RuntimeError("External measurement run is empty.")

        if (
            self.expected_count is not None
            and count != self.expected_count
        ):
            raise RuntimeError(
                f"Expected {self.expected_count} records, "
                f"received {count}."
            )
