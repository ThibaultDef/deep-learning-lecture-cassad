"""Starter kit of the EuroSAT project (Apprentissage Statistique Automatique II).

This module gives access to the data of the project and implements its metrics,
so that every team evaluates its models in exactly the same way.

Quick start
-----------
>>> import eurosat_kit as kit
>>> X_train, y_train = kit.load_split("train")       # tiles (n, 64, 64, 3), uint8
>>> V_val, y_val = kit.load_clip_embeddings("val")   # CLIP embeddings (n, 512), unit norm
>>> metrics = kit.evaluate(P_val, y_val)             # P_val: class probabilities (n, 10)
>>> table = []
>>> kit.record(table, "CNN from scratch", n_params, "Colab T4", seconds, metrics)

The kit folder is the folder of this file, unless the environment variable
EUROSAT_KIT_DIR points to another folder. It contains:

    eurosat_kit.py                this module
    splits.csv                    one row per tile: path, label, class_name, split
    images/<class>/<file>.jpg     the RGB tiles of EuroSAT
    clip_vitb32_embeddings.npz    CLIP image embeddings of all the tiles

The rows of splits.csv are in a random (but fixed) order, so the arrays returned
by load_split are not sorted by class. The images are cached as .npz files in
~/.cache/eurosat_kit (or in $EUROSAT_CACHE_DIR) after the first call.

Only NumPy, pandas and Pillow are needed to import this module. The two CLIP
helpers at the end (clip_preprocess, clip_embed_images) also need PyTorch.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    # classes, categories, costs and target
    "CLASSES", "CATEGORIES", "CATEGORY_NAMES", "PI",
    "ACTIONS", "COST_MATRIX", "K_BUDGET", "TARGET_ERR", "TARGET_PREC",
    # data
    "SPLITS", "kit_dir", "read_splits", "load_split", "load_clip_embeddings",
    # metrics
    "category_proba", "predict_category", "inter_category_error",
    "precision_at_k", "calibration_bins", "expected_calibration_error",
    "evaluate", "record", "TABLE_COLUMNS",
    # CLIP helpers
    "clip_preprocess", "clip_embed_images",
]

# ---------------------------------------------------------------------------
# Classes, business categories, costs and target (Section 1 of the statement)
# ---------------------------------------------------------------------------

#: The 10 EuroSAT classes. A label y is an index in this list.
CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]

#: The 4 business categories. A category k is an index in this list.
CATEGORIES = ["A", "B", "C", "D"]
CATEGORY_NAMES = {
    "A": "artificial land",
    "B": "forest",
    "C": "convertible land",
    "D": "water",
}

_CATEGORY_OF_CLASS = {
    "AnnualCrop": "C", "Forest": "B", "HerbaceousVegetation": "C",
    "Highway": "A", "Industrial": "A", "Pasture": "C", "PermanentCrop": "C",
    "Residential": "A", "River": "D", "SeaLake": "D",
}

#: The map pi of Table 1: PI[y] is the index in CATEGORIES of the category of class y.
PI = np.array([CATEGORIES.index(_CATEGORY_OF_CLASS[c]) for c in CLASSES])

#: Actions of TerraCarbon, in the order of the rows of COST_MATRIX.
ACTIONS = ["discard", "monitor", "audit"]

#: Cost matrix L(a, k) of Table 2, in thousands of euros.
#: Rows: ACTIONS (discard, monitor, audit). Columns: CATEGORIES (A, B, C, D).
COST_MATRIX = np.array([
    [0.0, 2.0, 6.0, 0.0],    # discard
    [1.0, 0.0, 6.0, 1.0],    # monitor
    [20.0, 3.0, 0.0, 3.0],   # audit
])

# Keep these three values equal to the macros \Kbudget, \targetErr and
# \targetPrec of the statement.
#: Number of field audits per batch.
K_BUDGET = 500
#: Maximal inter-category error of the target.
TARGET_ERR = 0.02
#: Minimal precision at K_BUDGET for category C of the target.
TARGET_PREC = 0.99

SPLITS = ("train", "val", "test")
SPLITS_FILE = "splits.csv"
EMBEDDINGS_FILE = "clip_vitb32_embeddings.npz"
IMAGES_DIR = "images"
IMAGE_SHAPE = (64, 64, 3)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def kit_dir() -> Path:
    """Folder of the kit: $EUROSAT_KIT_DIR if it is set, else the folder of this file."""
    return Path(os.environ.get("EUROSAT_KIT_DIR", Path(__file__).resolve().parent)).expanduser()


def _cache_dir() -> Path:
    default = Path.home() / ".cache" / "eurosat_kit"
    path = Path(os.environ.get("EUROSAT_CACHE_DIR", default)).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _check_split(split: str) -> None:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}.")


def read_splits() -> pd.DataFrame:
    """Return the table splits.csv: one row per tile, columns path, label, class_name, split.

    Useful to count the tiles of each class in each split without loading the images.
    """
    path = kit_dir() / SPLITS_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Set the environment variable EUROSAT_KIT_DIR to the "
            f"folder of the kit, i.e. the folder that contains {SPLITS_FILE}."
        )
    table = pd.read_csv(path)
    missing = {"path", "label", "class_name", "split"} - set(table.columns)
    if missing:
        raise ValueError(f"{path} lacks the columns {sorted(missing)}.")
    return table


def _split_rows(split: str) -> pd.DataFrame:
    _check_split(split)
    table = read_splits()
    return table[table["split"] == split]


def _read_image(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if array.shape != IMAGE_SHAPE:
        raise ValueError(f"{path}: expected an image of shape {IMAGE_SHAPE}, got {array.shape}.")
    return array


def load_split(split: str) -> tuple[np.ndarray, np.ndarray]:
    """Images and labels of a split.

    Parameters
    ----------
    split : "train", "val" or "test"
        Use the test set only once, at the end of Exercise 4.

    Returns
    -------
    X : array of shape (n, 64, 64, 3) and dtype uint8
        The RGB tiles, pixel values in [0, 255].
    y : array of shape (n,) and dtype int64
        The labels, indices in CLASSES.
    """
    rows = _split_rows(split)
    paths = rows["path"].to_numpy(dtype=str)
    y = rows["label"].to_numpy(dtype=np.int64)

    cache = _cache_dir() / f"rgb_{split}.npz"
    if cache.is_file():
        with np.load(cache) as data:
            if np.array_equal(data["paths"], paths):
                return data["X"], y

    print(f"Reading the {len(paths)} images of the {split} split "
          "(first call only: they are cached afterwards)...")
    root = kit_dir()
    X = np.stack([_read_image(root / p) for p in paths])
    try:
        np.savez(cache, X=X, paths=paths)
    except OSError as error:  # read-only home folder: no cache, no problem
        print(f"Warning: cannot write the cache {cache} ({error}).")
    return X, y


def load_clip_embeddings(split: str) -> tuple[np.ndarray, np.ndarray]:
    """CLIP image embeddings and labels of a split.

    The embeddings were computed by make_clip_embeddings.py with the image encoder
    of openai/clip-vit-base-patch32, after resizing the tiles to 224 x 224 pixels,
    and normalized to unit Euclidean norm. Their rows are in the same order as the
    images returned by load_split(split).

    Returns
    -------
    V : array of shape (n, 512) and dtype float32
    y : array of shape (n,) and dtype int64
    """
    rows = _split_rows(split)
    path = kit_dir() / EMBEDDINGS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: run make_clip_embeddings.py first.")
    with np.load(path) as data:
        V = data[f"V_{split}"].astype(np.float32)
        y = data[f"y_{split}"].astype(np.int64)
        paths = data[f"paths_{split}"]
    if not np.array_equal(paths, rows["path"].to_numpy(dtype=str)):
        raise ValueError(
            f"{path} does not match {SPLITS_FILE}: recompute the embeddings with "
            "make_clip_embeddings.py."
        )
    return V, y


# ---------------------------------------------------------------------------
# Metrics (Section 3 of the statement)
# ---------------------------------------------------------------------------


def _check_proba(P) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != len(CLASSES):
        raise ValueError(f"P must have shape (n, {len(CLASSES)}), got {P.shape}.")
    if not np.all(np.isfinite(P)) or P.min() < 0 or not np.allclose(P.sum(axis=1), 1, atol=1e-3):
        raise ValueError(
            "P must contain class probabilities (non-negative rows summing to 1). "
            "If you have logits, apply a softmax first."
        )
    return P


def _check_labels(y, n: int) -> np.ndarray:
    y = np.asarray(y).ravel().astype(np.int64)
    if len(y) != n:
        raise ValueError(f"y has {len(y)} labels for {n} predictions.")
    if y.min() < 0 or y.max() >= len(CLASSES):
        raise ValueError(f"The labels must be integers in [0, {len(CLASSES) - 1}].")
    return y


def _category_index(category) -> int:
    if isinstance(category, str) and category in CATEGORIES:
        return CATEGORIES.index(category)
    if isinstance(category, (int, np.integer)) and 0 <= category < len(CATEGORIES):
        return int(category)
    raise ValueError(f"category must be one of {CATEGORIES} or an index, got {category!r}.")


def category_proba(P) -> np.ndarray:
    """Category probabilities q(k | x) = sum of p(y | x) over the classes y of category k.

    P: class probabilities, shape (n, 10). Returns an array of shape (n, 4), whose
    columns follow CATEGORIES (A, B, C, D).
    """
    P = _check_proba(P)
    membership = np.zeros((len(CLASSES), len(CATEGORIES)))
    membership[np.arange(len(CLASSES)), PI] = 1.0
    return P @ membership


def predict_category(P) -> np.ndarray:
    """Predicted category argmax_k q(k | x), as indices in CATEGORIES."""
    return category_proba(P).argmax(axis=1)


def inter_category_error(P, y) -> float:
    """Proportion of tiles whose predicted category differs from the true category pi(y)."""
    y = _check_labels(y, len(np.asarray(P)))
    return float(np.mean(predict_category(P) != PI[y]))


def precision_at_k(scores, y, K: int = K_BUDGET, category="C") -> float:
    """Precision at K of a ranking score for a category.

    The K tiles with the largest scores are selected, and the function returns the
    proportion of them whose true category is `category` ("A", "B", "C" or "D").
    Any score works: a probability q(C | x), a keyword similarity, an expected saving...
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    y = _check_labels(y, len(scores))
    if not 1 <= K <= len(scores):
        raise ValueError(f"K must be between 1 and the number of tiles ({len(scores)}), got {K}.")
    top = np.argsort(-scores, kind="stable")[:K]
    return float(np.mean(PI[y[top]] == _category_index(category)))


def calibration_bins(P, y, n_bins: int = 15) -> pd.DataFrame:
    """Statistics of the reliability diagram of the class probabilities P.

    The confidences c = max_y p(y | x) are split into n_bins bins of equal width;
    bin m contains the confidences in (m / n_bins, (m + 1) / n_bins]. Returns one
    row per bin with its bounds, its number of tiles, its accuracy and its mean
    confidence (NaN for an empty bin).
    """
    P = _check_proba(P)
    y = _check_labels(y, len(P))
    confidence = P.max(axis=1)
    correct = (P.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    index = np.clip(np.searchsorted(edges, confidence, side="left") - 1, 0, n_bins - 1)
    rows = []
    for m in range(n_bins):
        mask = index == m
        count = int(mask.sum())
        rows.append({
            "lower": edges[m],
            "upper": edges[m + 1],
            "count": count,
            "accuracy": correct[mask].mean() if count else np.nan,
            "confidence": confidence[mask].mean() if count else np.nan,
        })
    return pd.DataFrame(rows)


def expected_calibration_error(P, y, n_bins: int = 15) -> float:
    """ECE = sum over the bins of |B_m| / n * |acc(B_m) - conf(B_m)|."""
    bins = calibration_bins(P, y, n_bins)
    used = bins[bins["count"] > 0]
    weights = used["count"] / bins["count"].sum()
    return float(np.sum(weights * np.abs(used["accuracy"] - used["confidence"])))


def evaluate(P, y, K: int = K_BUDGET) -> dict:
    """The metrics of the gain/cost table for class probabilities P of shape (n, 10).

    Returns a dictionary with the accuracy on the 10 classes, the inter-category
    error, the precision at K for category C (tiles ranked by q(C | x)), K, and the
    expected calibration error (15 bins).
    """
    P = _check_proba(P)
    y = _check_labels(y, len(P))
    q_C = category_proba(P)[:, CATEGORIES.index("C")]
    return {
        "accuracy": float(np.mean(P.argmax(axis=1) == y)),
        "inter_category_error": inter_category_error(P, y),
        "precision_at_k": precision_at_k(q_C, y, K, "C"),
        "K": int(K),
        "ece": expected_calibration_error(P, y),
    }


TABLE_COLUMNS = [
    "step", "trainable_params", "hardware", "time_s", "accuracy",
    "inter_category_error", "precision_at_k", "K", "ece", "target_met",
]


def record(table: list, step: str, n_params: int, hardware: str, seconds: float,
           metrics: dict) -> pd.DataFrame:
    """Add a row to the gain/cost table, and return the whole table as a DataFrame.

    Parameters
    ----------
    table : list
        The gain/cost table, as a list of rows: start with `table = []`. If a row
        with the same `step` already exists, it is replaced (so re-running a cell
        does not duplicate rows).
    step : str
        Name of the step, e.g. "CNN from scratch".
    n_params : int
        Number of parameters updated by the training (0 for zero-shot CLIP).
    hardware : str
        Hardware used, e.g. "CPU" or "Colab T4".
    seconds : float
        Training time in seconds.
    metrics : dict
        Output of evaluate() on the validation set.
    """
    if not isinstance(table, list):
        raise TypeError("table must be a list: start with table = [].")
    error = float(metrics["inter_category_error"])
    precision = float(metrics["precision_at_k"])
    K = int(metrics.get("K", K_BUDGET))
    row = {
        "step": str(step),
        "trainable_params": int(n_params),
        "hardware": str(hardware),
        "time_s": float(seconds),
        "accuracy": float(metrics["accuracy"]),
        "inter_category_error": error,
        "precision_at_k": precision,
        "K": K,
        "ece": float(metrics.get("ece", np.nan)),
        "target_met": bool(K == K_BUDGET and error <= TARGET_ERR and precision >= TARGET_PREC),
    }
    for i, old in enumerate(table):
        if old["step"] == row["step"]:
            table[i] = row
            break
    else:
        table.append(row)
    return pd.DataFrame(table, columns=TABLE_COLUMNS)


# ---------------------------------------------------------------------------
# CLIP helpers (need PyTorch)
# ---------------------------------------------------------------------------

#: Input size of the image encoder of openai/clip-vit-base-patch32.
CLIP_IMAGE_SIZE = 224


def clip_preprocess(X, mean, std, size: int = CLIP_IMAGE_SIZE):
    """Turn uint8 tiles of shape (n, 64, 64, 3) into CLIP pixel values (n, 3, size, size).

    Bicubic upsampling to size x size, scaling to [0, 1], then normalization with the
    mean and standard deviation of the CLIP image processor (processor.image_mean and
    processor.image_std). The embeddings of the kit were computed with this function:
    use it in Exercise 3, Part D, so that the fine-tuned encoder sees the same inputs.

    X may be a NumPy array or a torch tensor, on any device. Returns a float32 torch
    tensor on the device of X.
    """
    import torch
    import torch.nn.functional as F

    x = torch.as_tensor(X)
    if x.ndim != 4 or x.shape[-1] != 3:
        raise ValueError(f"X must have shape (n, height, width, 3), got {tuple(x.shape)}.")
    x = x.permute(0, 3, 1, 2).float().div(255.0)
    x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
    mean = torch.as_tensor(mean, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    std = torch.as_tensor(std, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def clip_embed_images(vision, pixel_values):
    """Normalized CLIP image embeddings v(x), shape (n, 512).

    `vision` is a transformers.CLIPVisionModelWithProjection. The embedding is the
    projection (layer `visual_projection`) of the pooled output of the Vision
    Transformer (`vision_model`), normalized to unit Euclidean norm. Gradients flow
    through this function: use it for the fine-tuning of Exercise 3, Part D.
    """
    import torch.nn.functional as F

    pooled = vision.vision_model(pixel_values=pixel_values).pooler_output
    return F.normalize(vision.visual_projection(pooled), dim=-1)
