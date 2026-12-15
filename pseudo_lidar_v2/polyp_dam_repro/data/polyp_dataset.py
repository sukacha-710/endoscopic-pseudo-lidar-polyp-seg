"""Unified dataset & preprocessing pipeline for Polyp-DAM re-implementation.

Handles:
  - Kvasir-SEG (1,000 images): JPG images, JPG masks, DAM V1 depth .npy
  - CVC-ClinicDB (612 images): PNG images, Supervisely .png.json bitmap masks, DAM V1 depth .npy
  - ETIS-LaribPolypDB (196 images): PNG images, PNG masks, DAM V1 depth .npy

Depth preprocessing (unified across all 3 datasets):
  - Per-image min-max normalization to [0, 255] uint8
  - OpenCV COLORMAP_INFERNO (converted BGR -> RGB), matching Depth-Anything default
    visualization and Polyp-DAM Fig. 1 / Fig. 3.
  - Also supports optional `depth_repr="gray3"` (3-channel grayscale replication).
"""

from __future__ import annotations

import base64
import csv
import io
import json
import random
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


WORKSPACE = Path("/home/stanaka/research_master")

KVASIR_IMG_DIR = WORKSPACE / "dataset/2D_dataset/Kvasir-SEG/images"
KVASIR_MASK_DIR = WORKSPACE / "dataset/2D_dataset/Kvasir-SEG/masks"
KVASIR_DEPTH_DIR = WORKSPACE / "program/2D_method/polyp_DAM/Depth-Anything/output/Kvasir-SEG/depth_npy"
KVASIR_NPZ = WORKSPACE / "pseudo_lidar_v2/datasets/kvasir_R2p5_fov90_borderfix/kvasir_v2_dataset.npz"

CVC_IMG_DIR = WORKSPACE / "dataset/2D_dataset/CVC-ClinicDB/img"
CVC_ANN_DIR = WORKSPACE / "dataset/2D_dataset/CVC-ClinicDB/ann"
CVC_DEPTH_DIR = WORKSPACE / "program/2D_method/polyp_DAM/Depth-Anything/output/CVC-ClinicDB/depth_npy"
CVC_NPZ = WORKSPACE / "pseudo_lidar_v2/phase3_5/datasets/cvc_raw15_test.npz"

ETIS_IMG_DIR = WORKSPACE / "dataset/2D_dataset/ETIS/images"
ETIS_MASK_DIR = WORKSPACE / "dataset/2D_dataset/ETIS/masks"
ETIS_DEPTH_DIR = WORKSPACE / "pseudo_lidar_v2/phase4_prep/etis_depth_v1_npy"
ETIS_NPZ = WORKSPACE / "pseudo_lidar_v2/phase4_prep/datasets/etis_raw15_test.npz"

CV_FOLDS_CSV = WORKSPACE / "log_experiment/pointnetpp_cv_preflight_20261118/cv_folds_candidate.csv"
SESSILE_IDS_JSON = WORKSPACE / "pseudo_lidar_v2/phase4_prep/sessile_kvasir_ids.json"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


@dataclass(frozen=True)
class SampleRecord:
    dataset: str          # "kvasir", "cvc", "etis"
    sample_id: str        # matches NPZ sample_ids
    img_path: Path
    mask_path: Path       # .jpg/.png or .png.json (for cvc)
    depth_path: Path      # *_depth.npy
    mask_is_json: bool = False


def decode_cvc_mask(ann_path: Path, image_size: Tuple[int, int]) -> np.ndarray:
    """Decode Supervisely bitmap JSON mask (exact match to build_phase3_datasets.py)."""
    ann = json.loads(ann_path.read_text(encoding="utf-8"))
    width, height = image_size
    if ann["size"] != {"height": height, "width": width}:
        raise ValueError(f"Annotation size mismatch: {ann_path} vs {(width, height)}")
    mask = Image.new("L", image_size, 0)
    for obj in ann["objects"]:
        if obj.get("classTitle") != "polyp":
            raise ValueError(f"Unexpected class in {ann_path}: {obj.get('classTitle')!r}")
        encoded = base64.b64decode(obj["bitmap"]["data"], validate=True)
        bitmap = Image.open(io.BytesIO(zlib.decompress(encoded))).convert("L")
        x, y = obj["bitmap"]["origin"]
        mask.paste(bitmap, (x, y), bitmap)
    return (np.asarray(mask, dtype=np.uint8) > 0).astype(np.uint8)


def load_mask_binary(rec: SampleRecord, image_hw: Tuple[int, int]) -> np.ndarray:
    """Returns uint8 binary mask (H, W) in {0, 1}."""
    h, w = image_hw
    if rec.mask_is_json:
        return decode_cvc_mask(rec.mask_path, (w, h))
    m = np.asarray(Image.open(rec.mask_path).convert("L"), dtype=np.uint8)
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return (m > 127).astype(np.uint8)


def depth_npy_to_rgb(depth_path: Path, target_hw: Tuple[int, int], depth_repr: str = "inferno") -> np.ndarray:
    """Load DAM V1 depth .npy and map uniformly to 3ch uint8 RGB (H, W, 3)."""
    d = np.load(depth_path).astype(np.float32)
    if d.ndim == 3:
        d = d[:, :, 0]
    h, w = target_hw
    if d.shape != (h, w):
        d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)

    d_min = float(np.min(d))
    d_max = float(np.max(d))
    if d_max > d_min:
        d_u8 = np.clip((d - d_min) / (d_max - d_min) * 255.0, 0.0, 255.0).astype(np.uint8)
    else:
        d_u8 = np.zeros((h, w), dtype=np.uint8)

    if depth_repr == "inferno":
        bgr = cv2.applyColorMap(d_u8, cv2.COLORMAP_INFERNO)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    elif depth_repr == "gray3":
        return np.repeat(d_u8[:, :, None], 3, axis=2)
    else:
        raise ValueError(f"Unsupported depth_repr: {depth_repr}")


def build_kvasir_records() -> List[SampleRecord]:
    records = []
    for img_path in sorted(KVASIR_IMG_DIR.glob("*.jpg")):
        sid = img_path.stem
        mask_path = KVASIR_MASK_DIR / f"{sid}.jpg"
        depth_path = KVASIR_DEPTH_DIR / f"{sid}_depth.npy"
        if not mask_path.exists() or not depth_path.exists():
            raise FileNotFoundError(f"Missing Kvasir file for {sid}")
        records.append(SampleRecord("kvasir", sid, img_path, mask_path, depth_path, False))
    return records


def build_cvc_records() -> List[SampleRecord]:
    records = []
    # Sort numerically by integer ID so order matches NPZ ('1', '2', ..., '612')
    img_paths = sorted(CVC_IMG_DIR.glob("*.png"), key=lambda p: int(p.stem))
    for img_path in img_paths:
        sid = img_path.stem
        mask_path = CVC_ANN_DIR / f"{sid}.png.json"
        depth_path = CVC_DEPTH_DIR / f"{sid}_depth.npy"
        if not mask_path.exists() or not depth_path.exists():
            raise FileNotFoundError(f"Missing CVC file for {sid}")
        records.append(SampleRecord("cvc", sid, img_path, mask_path, depth_path, True))
    return records


def build_etis_records() -> List[SampleRecord]:
    records = []
    img_paths = sorted(ETIS_IMG_DIR.glob("*.png"), key=lambda p: int(p.stem))
    for img_path in img_paths:
        sid = img_path.stem
        mask_path = ETIS_MASK_DIR / f"{sid}.png"
        depth_path = ETIS_DEPTH_DIR / f"{sid}_depth.npy"
        if not mask_path.exists() or not depth_path.exists():
            raise FileNotFoundError(f"Missing ETIS file for {sid}")
        records.append(SampleRecord("etis", sid, img_path, mask_path, depth_path, False))
    return records


def load_cv_folds() -> Dict[str, int]:
    """Returns mapping {sample_id: fold_int} from cv_folds_candidate.csv."""
    mapping: Dict[str, int] = {}
    with open(CV_FOLDS_CSV, "r", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            mapping[row["sample_id"]] = int(row["fold"])
    return mapping


def load_1024_eval_metadata(dataset_name: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Returns {sample_id: (pixel_xy [1024,2], point_labels [1024])} from 3D NPZ."""
    npz_map = {
        "kvasir": KVASIR_NPZ,
        "cvc": CVC_NPZ,
        "etis": ETIS_NPZ,
    }
    z = np.load(npz_map[dataset_name], allow_pickle=True)
    sids = z["sample_ids"].astype(str)
    pxy = z["pixel_xy"].astype(np.int32)
    plab = z["point_labels"].astype(np.uint8)
    return {str(s): (pxy[i], plab[i]) for i, s in enumerate(sids)}


def make_sanity_split(seed: int = 42) -> Dict[str, List[SampleRecord]]:
    """Original Polyp-DAM / PraNet protocol split:
      - Train: Kvasir 900 + CVC 550 = 1,450 images
      - Test Kvasir: 100 images
      - Test CVC: 62 images
      - Test ETIS: 196 images (zero-shot)
    Uses deterministic shuffle (seed=42) over sorted Kvasir and CVC IDs.
    """
    kvasir = build_kvasir_records()
    cvc = build_cvc_records()
    etis = build_etis_records()

    rng = random.Random(seed)
    k_idx = list(range(len(kvasir)))
    rng.shuffle(k_idx)
    k_train = [kvasir[i] for i in sorted(k_idx[:900])]
    k_test = [kvasir[i] for i in sorted(k_idx[900:])]

    c_idx = list(range(len(cvc)))
    rng.shuffle(c_idx)
    c_train = [cvc[i] for i in sorted(c_idx[:550])]
    c_test = [cvc[i] for i in sorted(c_idx[550:])]

    return {
        "train": k_train + c_train,
        "test_kvasir": k_test,
        "test_cvc": c_test,
        "test_etis": etis,
    }


def _normalize_rgb(arr_hwc_u8: np.ndarray) -> np.ndarray:
    x = arr_hwc_u8.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))
    return (x - IMAGENET_MEAN) / IMAGENET_STD


class PolypDAMDataset(Dataset):
    """Dataset for training / evaluating M^2ixNet across rgb_depth / depth_only / rgb_only."""

    def __init__(
        self,
        records: Sequence[SampleRecord],
        input_mode: str = "rgb_depth",
        img_size: int = 352,
        augment: bool = False,
        depth_repr: str = "inferno",
        return_orig_gt: bool = False,
    ) -> None:
        self.records = list(records)
        self.input_mode = input_mode
        self.img_size = img_size
        self.augment = augment
        self.depth_repr = depth_repr
        self.return_orig_gt = return_orig_gt

    def __len__(self) -> int:
        return len(self.records)

    def _apply_augment(
        self,
        rgb: Optional[np.ndarray],
        depth_rgb: Optional[np.ndarray],
        mask: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
        # Random horizontal flip
        if random.random() < 0.5:
            if rgb is not None:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
            if depth_rgb is not None:
                depth_rgb = np.ascontiguousarray(depth_rgb[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])

        # Random vertical flip
        if random.random() < 0.5:
            if rgb is not None:
                rgb = np.ascontiguousarray(rgb[::-1, :])
            if depth_rgb is not None:
                depth_rgb = np.ascontiguousarray(depth_rgb[::-1, :])
            mask = np.ascontiguousarray(mask[::-1, :])

        # Random 90-degree rotation
        k = random.randint(0, 3)
        if k > 0:
            if rgb is not None:
                rgb = np.ascontiguousarray(np.rot90(rgb, k))
            if depth_rgb is not None:
                depth_rgb = np.ascontiguousarray(np.rot90(depth_rgb, k))
            mask = np.ascontiguousarray(np.rot90(mask, k))

        # Random small affine rotation/scale (±15 deg, scale 0.90..1.10)
        if random.random() < 0.5:
            h, w = mask.shape
            angle = random.uniform(-15.0, 15.0)
            scale = random.uniform(0.90, 1.10)
            tx = random.uniform(-0.05, 0.05) * w
            ty = random.uniform(-0.05, 0.05) * h
            mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
            mat[0, 2] += tx
            mat[1, 2] += ty
            if rgb is not None:
                rgb = cv2.warpAffine(rgb, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            if depth_rgb is not None:
                depth_rgb = cv2.warpAffine(depth_rgb, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            mask = cv2.warpAffine(mask, mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        # Mild photometric jitter on RGB only (never corrupt depth colormap)
        if rgb is not None and random.random() < 0.5:
            alpha = random.uniform(0.85, 1.15)  # contrast
            beta = random.uniform(-15.0, 15.0)  # brightness
            rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        return rgb, depth_rgb, mask

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        with Image.open(rec.img_path) as im:
            rgb_orig = np.asarray(im.convert("RGB"), dtype=np.uint8)
        orig_h, orig_w = rgb_orig.shape[:2]
        mask_orig = load_mask_binary(rec, (orig_h, orig_w))

        need_rgb = self.input_mode in ("rgb_depth", "rgb_only")
        need_depth = self.input_mode in ("rgb_depth", "depth_only")

        rgb = cv2.resize(rgb_orig, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR) if need_rgb else None
        if need_depth:
            depth_orig = depth_npy_to_rgb(rec.depth_path, (orig_h, orig_w), depth_repr=self.depth_repr)
            depth_rgb = cv2.resize(depth_orig, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        else:
            depth_rgb = None
        mask_resized = cv2.resize(mask_orig, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        if self.augment:
            rgb, depth_rgb, mask_resized = self._apply_augment(rgb, depth_rgb, mask_resized)

        parts = []
        if need_rgb:
            parts.append(_normalize_rgb(rgb))
        if need_depth:
            parts.append(_normalize_rgb(depth_rgb))
        inp = np.concatenate(parts, axis=0).astype(np.float32)

        inp_t = torch.from_numpy(inp)
        mask_t = torch.from_numpy(mask_resized.astype(np.float32)).unsqueeze(0)

        if self.return_orig_gt:
            return {
                "input": inp_t,
                "mask_resized": mask_t,
                "mask_orig": mask_orig,
                "orig_hw": (orig_h, orig_w),
                "dataset": rec.dataset,
                "sample_id": rec.sample_id,
            }
        return inp_t, mask_t
