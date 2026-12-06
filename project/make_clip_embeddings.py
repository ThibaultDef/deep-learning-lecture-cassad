#!/usr/bin/env python3
"""Build the data of the EuroSAT starter kit (instructor script, to run once).

Steps
-----
1. Copy the RGB tiles of EuroSAT into <kit>/images/<class>/.
2. Write <kit>/splits.csv: a stratified split into training (70 %), validation
   (15 %) and test (15 %) sets, with a fixed seed. The rows are shuffled, so that
   the arrays of the students are not sorted by class.
3. Compute the CLIP image embeddings of all the tiles with the image encoder of
   openai/clip-vit-base-patch32, normalize them, and save them in
   <kit>/clip_vitb32_embeddings.npz.
4. Run sanity checks.

Usage
-----
    python make_clip_embeddings.py --source /content/eurosat-dataset --kit-dir /content/eurosat_kit

--source is the folder of the Kaggle download
(https://www.kaggle.com/datasets/apollo2506/eurosat-dataset), or any folder that
contains one sub-folder of JPEG tiles per EuroSAT class (AnnualCrop, Forest, ...).
The 13-band version of the Kaggle download (.tif files) is ignored.

With a GPU (Google Colab is enough), step 3 takes a few minutes; on a CPU, count
half an hour or more. For a quick dry run, add --limit-per-class 50 and use
another --kit-dir.

Then add 00_getting_started.ipynb to the kit folder, zip it, and give the archive
to the students. They do not need this script.

Requirements: numpy, pandas, pillow, scikit-learn, torch, transformers.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import eurosat_kit as kit  # noqa: E402  (the module lives next to this script)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
DEFAULT_MODEL = "openai/clip-vit-base-patch32"


# ---------------------------------------------------------------------------
# Steps 1 and 2: images and splits
# ---------------------------------------------------------------------------


def _image_files(directory: Path) -> list[Path]:
    return sorted(f for f in directory.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)


def find_class_dirs(source: Path) -> dict[str, Path]:
    """Find, below `source`, the folder of JPEG tiles of each class."""
    candidates: dict[str, list[Path]] = {name: [] for name in kit.CLASSES}
    for directory in [source, *source.rglob("*")]:
        if directory.is_dir() and directory.name in candidates and _image_files(directory):
            candidates[directory.name].append(directory)
    problems = {name: dirs for name, dirs in candidates.items() if len(dirs) != 1}
    if problems:
        lines = [f"  {name}: {[str(d) for d in dirs] or 'not found'}" for name, dirs in problems.items()]
        raise SystemExit(
            f"Expected exactly one folder of images per class below {source}:\n" + "\n".join(lines)
            + "\nPass a more specific --source."
        )
    return {name: dirs[0] for name, dirs in candidates.items()}


def copy_images(source: Path, kit_dir: Path, limit_per_class: int | None) -> None:
    """Step 1: copy the tiles into <kit>/images/<class>/."""
    copied = 0
    for name, directory in find_class_dirs(source).items():
        files = _image_files(directory)
        if limit_per_class:
            files = files[:limit_per_class]
        target = kit_dir / kit.IMAGES_DIR / name
        target.mkdir(parents=True, exist_ok=True)
        for file in files:
            destination = target / file.name
            if not destination.exists():
                shutil.copy2(file, destination)
                copied += 1
    print(f"[1/4] {copied} images copied into {kit_dir / kit.IMAGES_DIR}.")


def list_kit_images(kit_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Relative paths and labels of the tiles of the kit, sorted by class and file name."""
    paths, labels = [], []
    for label, name in enumerate(kit.CLASSES):
        directory = kit_dir / kit.IMAGES_DIR / name
        if not directory.is_dir():
            raise SystemExit(f"{directory} not found: pass --source to copy the images first.")
        for file in _image_files(directory):
            paths.append(file.relative_to(kit_dir).as_posix())
            labels.append(label)
    return np.array(paths), np.array(labels, dtype=np.int64)


def make_splits(kit_dir: Path, seed: int) -> pd.DataFrame:
    """Step 2: stratified split 70 % / 15 % / 15 %, written to <kit>/splits.csv."""
    from sklearn.model_selection import train_test_split

    paths, labels = list_kit_images(kit_dir)
    index = np.arange(len(paths))
    index_train, index_rest = train_test_split(
        index, train_size=0.70, stratify=labels, random_state=seed)
    index_val, index_test = train_test_split(
        index_rest, train_size=0.50, stratify=labels[index_rest], random_state=seed)
    split = np.empty(len(paths), dtype=object)
    split[index_train], split[index_val], split[index_test] = "train", "val", "test"

    table = pd.DataFrame({
        "path": paths,
        "label": labels,
        "class_name": np.array(kit.CLASSES)[labels],
        "split": split,
    })
    # Shuffle the rows (with a fixed seed): the arrays of load_split are then not sorted by class.
    table = table.iloc[np.random.default_rng(seed).permutation(len(table))].reset_index(drop=True)
    table.to_csv(kit_dir / kit.SPLITS_FILE, index=False)
    counts = table["split"].value_counts()
    print(f"[2/4] {kit_dir / kit.SPLITS_FILE} written: "
          + ", ".join(f"{s} {counts.get(s, 0)}" for s in kit.SPLITS) + " tiles.")
    return table


# ---------------------------------------------------------------------------
# Step 3: CLIP embeddings
# ---------------------------------------------------------------------------


def load_vision_encoder(model_name: str, device: str):
    """Image encoder of CLIP, and the normalization constants of its image processor."""
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    processor = CLIPImageProcessor.from_pretrained(model_name)
    vision = CLIPVisionModelWithProjection.from_pretrained(model_name).to(device).eval()
    return vision, processor.image_mean, processor.image_std


def compute_embeddings(X: np.ndarray, encoder, batch_size: int, device: str) -> np.ndarray:
    """Normalized CLIP embeddings of the uint8 tiles X, shape (n, projection_dim)."""
    import torch

    vision, mean, std = encoder
    size = vision.config.image_size
    chunks = []
    start_time = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(X), batch_size):
            batch = torch.from_numpy(X[start:start + batch_size]).to(device)
            pixel_values = kit.clip_preprocess(batch, mean, std, size)
            chunks.append(kit.clip_embed_images(vision, pixel_values).float().cpu().numpy())
            done = min(start + batch_size, len(X))
            if done == len(X) or (start // batch_size) % 10 == 0:
                print(f"      {done}/{len(X)} tiles ({time.perf_counter() - start_time:.0f} s)")
    return np.concatenate(chunks).astype(np.float32)


def embed_all_splits(kit_dir: Path, model_name: str, batch_size: int, device: str,
                     encoder=None) -> dict[str, np.ndarray]:
    """Step 3: embeddings of the three splits, saved in <kit>/clip_vitb32_embeddings.npz."""
    if encoder is None:
        encoder = load_vision_encoder(model_name, device)
    arrays: dict[str, np.ndarray] = {"model_name": np.array(model_name)}
    splits = kit.read_splits()
    for split in kit.SPLITS:
        print(f"[3/4] Embedding the {split} split...")
        X, y = kit.load_split(split)
        arrays[f"V_{split}"] = compute_embeddings(X, encoder, batch_size, device)
        arrays[f"y_{split}"] = y
        arrays[f"paths_{split}"] = splits.loc[splits["split"] == split, "path"].to_numpy(dtype=str)
    path = kit_dir / kit.EMBEDDINGS_FILE
    np.savez(path, **arrays)
    print(f"      Embeddings saved in {path}.")
    return arrays


# ---------------------------------------------------------------------------
# Step 4: sanity checks
# ---------------------------------------------------------------------------


def sanity_checks() -> None:
    """Shapes, norms and alignment of the embeddings, and 1-nearest-neighbour accuracy."""
    V = {}
    for split in kit.SPLITS:
        V[split], y = kit.load_clip_embeddings(split)  # also checks the alignment with splits.csv
        norms = np.linalg.norm(V[split], axis=1)
        if not np.allclose(norms, 1.0, atol=1e-3):
            raise SystemExit(f"The {split} embeddings are not normalized (norms in [{norms.min()}, {norms.max()}]).")
        print(f"[4/4] {split}: embeddings {V[split].shape}, labels {np.bincount(y, minlength=len(kit.CLASSES))}")

    # 1-nearest neighbour (cosine similarity) from the validation set to the training set:
    # a classifier which is not used in the project, to check that the embeddings make sense.
    _, y_train = kit.load_clip_embeddings("train")
    _, y_val = kit.load_clip_embeddings("val")
    predictions = []
    for start in range(0, len(V["val"]), 1000):
        similarity = V["val"][start:start + 1000] @ V["train"].T
        predictions.append(y_train[similarity.argmax(axis=1)])
    accuracy = np.mean(np.concatenate(predictions) == y_val)
    print(f"      1-NN accuracy on the validation set: {accuracy:.3f} "
          "(far above 0.1 if the embeddings are meaningful).")


# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None, encoder=None) -> None:
    """Command-line entry point. `encoder` replaces the CLIP encoder in tests (leave it to None)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=None,
                        help="Folder of the EuroSAT download (needed unless <kit>/images exists).")
    parser.add_argument("--kit-dir", type=Path, default=SCRIPT_DIR,
                        help="Folder of the kit (default: the folder of this script).")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"CLIP checkpoint (default: {DEFAULT_MODEL}).")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available).")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the split (default: 0).")
    parser.add_argument("--overwrite-splits", action="store_true",
                        help="Rebuild splits.csv even if it exists (the students' splits change!).")
    parser.add_argument("--limit-per-class", type=int, default=None,
                        help="Copy only this number of tiles per class (dry runs only).")
    args = parser.parse_args(argv)

    kit_dir = args.kit_dir.expanduser().resolve()
    kit_dir.mkdir(parents=True, exist_ok=True)
    os.environ["EUROSAT_KIT_DIR"] = str(kit_dir)  # read by the functions of eurosat_kit
    if args.limit_per_class:
        print(f"Dry run: {args.limit_per_class} tiles per class. Do not give this kit to the students.")

    # The kit folder must contain the module of the students.
    module = Path(kit.__file__).resolve()
    if module.parent != kit_dir:
        shutil.copy2(module, kit_dir / module.name)

    if args.source is not None:
        copy_images(args.source.expanduser().resolve(), kit_dir, args.limit_per_class)
    else:
        print("[1/4] No --source: using the images already in the kit.")

    if args.overwrite_splits or not (kit_dir / kit.SPLITS_FILE).is_file():
        make_splits(kit_dir, args.seed)
    else:
        print(f"[2/4] {kit_dir / kit.SPLITS_FILE} exists: kept (use --overwrite-splits to rebuild it).")

    if encoder is None:
        import torch

        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"      Device: {device}")
    else:
        device = args.device or "cpu"
    embed_all_splits(kit_dir, args.model, args.batch_size, device, encoder=encoder)
    sanity_checks()
    print(f"\nKit ready in {kit_dir}. Add 00_getting_started.ipynb, zip the folder and share it.")


if __name__ == "__main__":
    main()
