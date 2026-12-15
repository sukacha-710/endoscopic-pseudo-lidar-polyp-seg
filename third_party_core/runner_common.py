"""Shared fixed-data, metric, checkpoint, and environment helpers for modality runs."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPOSITORY_ROOT.parent
DEFAULT_DATASET = (
    WORKSPACE_ROOT
    / "log_experiment/pointnetpp_modality_ablation/kvasir_modality_dataset.npz"
)
DEFAULT_SPLIT_CSV = (
    REPOSITORY_ROOT
    / "log/sem_seg/kvasir_pointnet2_semseg_200epochs/data_split.csv"
)
INPUT_CHANNELS = {"A": 9, "B": 12, "C": 10, "D": 13}
ALL_INPUT_CHANNELS = {
    **INPUT_CHANNELS,
    "E": 9,
    "F": 9,
    "G": 9,
    "H": 9,
    "I": 9,
    "J": 9,
    "K": 9,
}
CHANNEL_ORDER = {
    "A": ["XYZ", "zeros", "XYZ"],
    "B": ["XYZ", "zeros", "XYZ", "RGB"],
    "C": ["XYZ", "zeros", "XYZ", "relative_z"],
    "D": ["XYZ", "zeros", "XYZ", "RGB", "relative_z"],
    "E": ["XYZ", "normals", "XYZ"],
    "F": ["XYZ", "zeros", "XYZ"],
    "G": ["XYZ", "normals", "XYZ"],
    "H": ["XYZ", "normals", "XYZ"],
    "I": ["XYZ", "normals", "XYZ"],
    "J": ["XYZ", "normals", "XYZ"],
    "K": ["XYZ", "normals", "XYZ"],
}
DEFAULT_E_DATASET = (
    WORKSPACE_ROOT
    / "log_experiment/pointnetpp_modality_ef/E/kvasir_pointnetpp_E.npz"
)
DEFAULT_F_DATASET = (
    WORKSPACE_ROOT
    / "log_experiment/pointnetpp_modality_ef/F/kvasir_pointnetpp_F.npz"
)
DEFAULT_G_DATASET = (
    WORKSPACE_ROOT
    / "log_experiment/pointnetpp_modality_ef/G/kvasir_pointnetpp_G.npz"
)
DEFAULT_H_DATASET = (
    WORKSPACE_ROOT
    / "log_experiment/pointnetpp_modality_ef/H/kvasir_pointnetpp_H.npz"
)
DEFAULT_I_DATASET = Path(
    "/work/data1/stanaka/pointnetpp_ij_20261202/I/kvasir_pointnetpp_I.npz"
)
DEFAULT_J_DATASET = Path(
    "/work/data1/stanaka/pointnetpp_ij_20261202/J/kvasir_pointnetpp_J.npz"
)
DEFAULT_K_DATASET = Path(
    "/work/data1/stanaka/pointnetpp_k_boundary_20261209/dataset/kvasir_pointnetpp_K.npz"
)
EXPECTED_SAMPLES = 1000
EXPECTED_POINTS = 1024
SUPPORTED_POINT_COUNTS = {
    "A": 1024,
    "B": 1024,
    "C": 1024,
    "D": 1024,
    "E": 1024,
    "F": 2048,
    "G": 512,
    "H": 2048,
    "I": 1024,
    "J": 1024,
    "K": 1024,
}
CLASS_NAMES = ["background", "polyp"]


@dataclass(frozen=True)
class PreparedKvasir:
    sample_ids: np.ndarray
    splits: np.ndarray
    points: np.ndarray
    labels: np.ndarray
    features: dict[str, np.ndarray]
    epoch_train_features: np.ndarray | None = None
    epoch_train_labels: np.ndarray | None = None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_prepared_kvasir(
    dataset_path: Path = DEFAULT_DATASET,
    split_csv_path: Path = DEFAULT_SPLIT_CSV,
    modalities: tuple[str, ...] = ("A", "B", "C", "D"),
    *,
    include_epoch_samples: bool = False,
) -> PreparedKvasir:
    dataset_path = dataset_path.resolve()
    split_csv_path = split_csv_path.resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Prepared modality dataset not found: {dataset_path}")
    if not split_csv_path.is_file():
        raise FileNotFoundError(f"Fixed split CSV not found: {split_csv_path}")

    if not modalities or len(set(modalities)) != len(modalities):
        raise ValueError("At least one unique modality must be requested.")
    unknown = set(modalities).difference(ALL_INPUT_CHANNELS)
    if unknown:
        raise ValueError(f"Unknown modalities: {sorted(unknown)}")
    required = {"sample_ids", "split", "points", "point_labels"}
    required.update(f"features_{modality.lower()}" for modality in modalities)
    dynamic_modalities = [modality for modality in modalities if modality in {"I", "J"}]
    if include_epoch_samples and len(dynamic_modalities) != 1:
        raise ValueError("Load per-epoch training samples for exactly one of I or J.")
    if include_epoch_samples:
        modality = dynamic_modalities[0]
        required.update(
            {
                f"epoch_train_features_{modality.lower()}",
                f"epoch_train_labels_{modality.lower()}",
            }
        )
    with np.load(dataset_path) as archive:
        missing = required.difference(archive.files)
        if missing:
            raise KeyError(f"Prepared dataset is missing arrays: {sorted(missing)}")
        sample_ids = archive["sample_ids"].astype(str)
        splits = archive["split"].astype(str)
        points = np.asarray(archive["points"], dtype=np.float32)
        labels = np.asarray(archive["point_labels"], dtype=np.int64)
        features = {
            modality: np.asarray(
                archive[f"features_{modality.lower()}"], dtype=np.float32
            )
            for modality in modalities
        }
        epoch_train_features = None
        epoch_train_labels = None
        if include_epoch_samples:
            modality = dynamic_modalities[0].lower()
            epoch_train_features = np.asarray(
                archive[f"epoch_train_features_{modality}"], dtype=np.float32
            )
            epoch_train_labels = np.asarray(
                archive[f"epoch_train_labels_{modality}"], dtype=np.int64
            )

    if sample_ids.shape != (EXPECTED_SAMPLES,) or len(set(sample_ids.tolist())) != EXPECTED_SAMPLES:
        raise ValueError("The fixed Kvasir archive must contain 1000 unique sample IDs.")
    point_count = points.shape[1] if points.ndim == 3 else None
    if point_count not in {SUPPORTED_POINT_COUNTS[modality] for modality in modalities}:
        raise ValueError(
            f"Unsupported point count {point_count} for modalities {modalities}."
        )
    if splits.shape != (EXPECTED_SAMPLES,) or points.shape != (
        EXPECTED_SAMPLES,
        point_count,
        3,
    ):
        raise ValueError(
            f"Unexpected fixed archive shapes: splits={splits.shape}, points={points.shape}"
        )
    if labels.shape != (EXPECTED_SAMPLES, point_count):
        raise ValueError(f"Unexpected point-label shape: {labels.shape}")
    if not np.isin(splits, ("train", "validation")).all():
        raise ValueError("Split names must be exactly 'train' or 'validation'.")
    if np.count_nonzero(splits == "train") != 800 or np.count_nonzero(
        splits == "validation"
    ) != 200:
        raise ValueError("The fixed split must contain 800 train and 200 validation images.")
    if not np.isfinite(points).all() or not np.isin(labels, (0, 1)).all():
        raise ValueError("Prepared XYZ/labels contain non-finite values or non-binary labels.")

    for modality, channel_count in (
        (modality, ALL_INPUT_CHANNELS[modality]) for modality in modalities
    ):
        array = features[modality]
        if array.shape != (EXPECTED_SAMPLES, point_count, channel_count):
            raise ValueError(
                f"Unexpected {modality} feature shape: {array.shape}; "
                f"expected {(EXPECTED_SAMPLES, point_count, channel_count)}"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"{modality} features contain NaN or Inf.")
        if not np.array_equal(array[..., :3], points):
            raise ValueError(f"{modality} XYZ differs from the shared XYZ array.")
        if modality in INPUT_CHANNELS and not np.array_equal(
            array[..., :9], features.get("A", array[..., :9])
        ):
            raise ValueError(f"{modality} does not preserve the common A feature prefix.")
        if modality in {"E", "G", "H", "I", "J", "K"}:
            normals = array[..., 3:6]
            lengths = np.linalg.norm(normals, axis=-1)
            if np.any((lengths > 1e-5) & (np.abs(lengths - 1.0) > 1e-3)):
                raise ValueError("E normal features must be unit length or zero.")
            if not np.array_equal(array[..., 6:9], points):
                raise ValueError("E channels 7-9 must repeat XYZ.")
    if epoch_train_features is not None and epoch_train_labels is not None:
        train_count = int(np.count_nonzero(splits == "train"))
        dynamic_modality = dynamic_modalities[0]
        if (
            epoch_train_features.ndim != 4
            or epoch_train_features.shape[1:] != (train_count, point_count, 9)
            or epoch_train_labels.shape
            != epoch_train_features.shape[:3]
            or epoch_train_features.shape[0] < 1
        ):
            raise ValueError(
                "Per-epoch training samples have unexpected shapes: "
                f"features={epoch_train_features.shape}, labels={epoch_train_labels.shape}"
            )
        if (
            not np.isfinite(epoch_train_features).all()
            or not np.isin(epoch_train_labels, (0, 1)).all()
            or not np.array_equal(
                epoch_train_features[..., :3], epoch_train_features[..., 6:9]
            )
        ):
            raise ValueError(
                f"{dynamic_modality} per-epoch features or labels are invalid."
            )
        sampled_normals = epoch_train_features[..., 3:6]
        normal_lengths = np.linalg.norm(sampled_normals, axis=-1)
        if np.any((normal_lengths > 1e-5) & (np.abs(normal_lengths - 1.0) > 1e-3)):
            raise ValueError(f"{dynamic_modality} normals must be unit length or zero.")
    if "B" in features and "D" in features and not np.array_equal(
        features["B"][..., 9:12], features["D"][..., 9:12]
    ):
        raise ValueError("RGB channels differ between conditions B and D.")
    if "C" in features and "D" in features and not np.array_equal(
        features["C"][..., 9:10], features["D"][..., 12:13]
    ):
        raise ValueError("relative_z channels differ between conditions C and D.")

    with split_csv_path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != EXPECTED_SAMPLES:
        raise ValueError(f"Expected 1000 fixed split rows, got {len(rows)}.")
    indexed_rows: list[dict[str, str] | None] = [None] * EXPECTED_SAMPLES
    for row in rows:
        index = int(row["dataset_index"])
        if index < 0 or index >= EXPECTED_SAMPLES or indexed_rows[index] is not None:
            raise ValueError(f"Duplicate or out-of-range split dataset_index: {index}")
        indexed_rows[index] = row
    for index, row in enumerate(indexed_rows):
        if (
            row is None
            or row["sample_id"] != sample_ids[index]
            or row["split"] != splits[index]
        ):
            raise ValueError(f"NPZ and fixed split CSV disagree at index {index}.")

    return PreparedKvasir(
        sample_ids,
        splits,
        points,
        labels,
        features,
        epoch_train_features,
        epoch_train_labels,
    )


def make_loader(
    data: PreparedKvasir,
    modality: str,
    split: str,
    batch_size: int,
    seed: int,
    *,
    shuffle: bool,
    device: torch.device,
    epoch_index: int | None = None,
) -> DataLoader:
    if modality not in ALL_INPUT_CHANNELS:
        raise ValueError(
            f"Unknown modality {modality!r}; expected A, B, C, D, E, F, G, H, I, or J."
        )
    if split not in ("train", "validation"):
        raise ValueError("Only the fixed Kvasir train/validation splits are supported.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    indices = np.flatnonzero(data.splits == split)
    if not len(indices):
        raise ValueError(f"The fixed {split} split is empty.")
    generator = None
    if shuffle:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
    if split == "train" and data.epoch_train_features is not None:
        if epoch_index is None:
            raise ValueError("An epoch index is required for per-epoch train sampling.")
        if not 0 <= epoch_index < data.epoch_train_features.shape[0]:
            raise ValueError(
                f"Epoch index {epoch_index} is outside the prepared training samples."
            )
        feature_array = data.epoch_train_features[epoch_index]
        if data.epoch_train_labels is None:
            raise RuntimeError("Per-epoch training labels are missing.")
        label_array = data.epoch_train_labels[epoch_index]
    else:
        if epoch_index is not None:
            raise ValueError("Per-epoch samples are unavailable for this dataset.")
        feature_array = data.features[modality][indices]
        label_array = data.labels[indices]
    dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(feature_array)),
        torch.from_numpy(np.ascontiguousarray(label_array)),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )


def seed_everything(seed: int) -> None:
    if seed < 0:
        raise ValueError("seed must be non-negative.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.use_deterministic_algorithms(False)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    return device


def training_class_weights(labels: np.ndarray, train_mask: np.ndarray) -> tuple[list[int], list[float]]:
    counts = np.bincount(labels[train_mask].reshape(-1), minlength=2).astype(np.int64)
    if np.any(counts == 0):
        raise ValueError(f"Both classes must occur in the train split; counts={counts.tolist()}")
    weights = counts.sum() / (2.0 * counts)
    return counts.tolist(), weights.astype(np.float32).tolist()


def metric_summary(confusion: np.ndarray) -> dict[str, Any]:
    confusion = np.asarray(confusion, dtype=np.int64)
    if confusion.shape != (2, 2) or np.any(confusion < 0):
        raise ValueError("Confusion matrix must be a non-negative 2x2 array.")
    tn, fp = confusion[0].tolist()
    fn, tp = confusion[1].tolist()
    background_iou = tn / max(tn + fp + fn, 1)
    polyp_iou = tp / max(tp + fp + fn, 1)
    total = int(confusion.sum())
    return {
        "samples": total,
        "confusion_matrix_true_rows_predicted_columns": confusion.tolist(),
        "polyp_iou": polyp_iou,
        "polyp_precision": tp / max(tp + fp, 1),
        "polyp_recall": tp / max(tp + fn, 1),
        "background_iou": background_iou,
        "miou": (background_iou + polyp_iou) / 2.0,
        "accuracy": (tn + tp) / max(total, 1),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_weights: torch.Tensor,
    max_batches: int | None = None,
) -> dict[str, Any]:
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be positive when supplied.")
    confusion = np.zeros((2, 2), dtype=np.int64)
    weighted_loss_sum = 0.0
    weighted_denominator = 0.0
    points_seen = 0
    model.eval()
    with torch.inference_mode():
        for batch_index, (features, targets) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            features = features.to(device, non_blocking=True).transpose(2, 1).contiguous()
            targets = targets.to(device, non_blocking=True)
            log_probabilities, _ = model(features)
            flat_targets = targets.reshape(-1)
            flat_log_probabilities = log_probabilities.reshape(-1, 2)
            loss = F.nll_loss(
                flat_log_probabilities,
                flat_targets,
                weight=class_weights,
            )
            batch_weight = class_weights[flat_targets].sum().item()
            weighted_loss_sum += loss.item() * batch_weight
            weighted_denominator += batch_weight
            predictions = log_probabilities.argmax(dim=2)
            batch_confusion = torch.bincount(
                2 * flat_targets + predictions.reshape(-1),
                minlength=4,
            ).reshape(2, 2)
            confusion += batch_confusion.cpu().numpy()
            points_seen += int(flat_targets.numel())
    if points_seen == 0 or weighted_denominator == 0:
        raise RuntimeError("Evaluation loader yielded no points.")
    metrics = metric_summary(confusion)
    metrics["loss"] = weighted_loss_sum / weighted_denominator
    metrics["points_evaluated"] = points_seen
    return metrics


def environment_info(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "numpy": np.__version__,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cuda_matmul_allow_tf32": (
            torch.backends.cuda.matmul.allow_tf32
            if hasattr(torch.backends, "cuda")
            else None
        ),
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "torch_num_threads": torch.get_num_threads(),
        "num_workers": 0,
        "mixed_precision": False,
    }
    if device.type == "cuda":
        info["cuda_device_index"] = device.index
    return info


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    temporary_path = path.with_name(f".{path.name}.tmp")
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
