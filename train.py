"""Train the multi-target Paddy Doctor classifier."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from fastai.vision.all import (
    CategoryBlock,
    DataBlock,
    ImageBlock,
    RandomSplitter,
    Resize,
    aug_transforms,
    error_rate,
    get_image_files,
    parent_label,
    set_seed,
    vision_learner,
)


SEED = 42
DEFAULT_ARCH = "convnext_small_in22k"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=None,
        help="dataset root containing train.csv and train_images/",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None,
        help="writable directory where model.pkl is exported",
    )
    parser.add_argument(
        "--arch", default=DEFAULT_ARCH,
        help="fastai/timm model architecture (default: %(default)s)",
    )
    parser.add_argument(
        "--epochs", type=int, default=5,
        help="number of fine-tuning cycles (default: %(default)s)",
    )
    parser.add_argument(
        "--img-size", type=int, default=128,
        help="square image size used by the transforms (default: %(default)s)",
    )
    parser.add_argument(
        "--subset", type=int, default=None, metavar="N",
        help="use exactly N images before the train/validation split",
    )
    parser.add_argument(
        "--cpu", action="store_true",
        help="force CPU training and disable half precision",
    )
    return parser.parse_args()


def default_data_dir() -> Path:
    local = Path("data")
    kaggle = Path("/kaggle/input/paddy-disease-classification")
    return local if (local / "train.csv").exists() else kaggle


def default_out_dir() -> Path:
    return Path("outputs") if Path("data/train.csv").exists() else Path("/kaggle/working")


def build_dataloaders(data_dir: Path, img_size: int, subset: int | None):
    csv_path = data_dir / "train.csv"
    image_dir = data_dir / "train_images"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing metadata file: {csv_path}")
    if not image_dir.exists():
        raise FileNotFoundError(f"Missing image directory: {image_dir}")

    df = pd.read_csv(csv_path, index_col="image_id")
    image_files = [p for p in get_image_files(image_dir) if p.name in df.index]
    if not image_files:
        raise RuntimeError(f"No images matched image_id values in {csv_path}")
    if subset is not None:
        if subset < 2 or subset > len(image_files):
            raise ValueError(f"--subset must be between 2 and {len(image_files)}")
        generator = torch.Generator().manual_seed(SEED)
        order = torch.randperm(len(image_files), generator=generator).tolist()[:subset]
        image_files = [image_files[i] for i in order]

    def get_variety(path: Path) -> str:
        return str(df.loc[path.name, "variety"])

    print(f"Images: {len(image_files)}")
    print(f"Disease counts: {dict(sorted(Counter(parent_label(p) for p in image_files).items()))}")
    print(f"Variety counts: {dict(sorted(Counter(get_variety(p) for p in image_files).items()))}")

    block = DataBlock(
        blocks=(ImageBlock, CategoryBlock, CategoryBlock),
        n_inp=1,
        get_items=lambda items: items,
        get_y=[parent_label, get_variety],
        splitter=RandomSplitter(0.2, seed=SEED),
        item_tfms=Resize(img_size),
        batch_tfms=aug_transforms(size=img_size, min_scale=0.75),
    )
    dls = block.dataloaders(image_files, bs=64, num_workers=0)
    print(f"Disease vocab: {dls.vocab[0]}")
    print(f"Variety vocab: {dls.vocab[1]}")
    return dls


def make_losses(disease_count: int):
    def disease_loss(pred, disease, variety):
        return F.cross_entropy(pred[:, :disease_count], disease)

    def variety_loss(pred, disease, variety):
        return F.cross_entropy(pred[:, disease_count:], variety)

    def combined_loss(pred, disease, variety):
        return disease_loss(pred, disease, variety) + variety_loss(pred, disease, variety)

    def disease_error(pred, disease, variety):
        return error_rate(pred[:, :disease_count], disease)

    def variety_error(pred, disease, variety):
        return error_rate(pred[:, disease_count:], variety)

    return combined_loss, disease_error, variety_error, disease_loss, variety_loss


def main() -> None:
    args = parse_args()
    set_seed(SEED, reproducible=True)
    data_dir = args.data_dir or default_data_dir()
    out_dir = args.out_dir or default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    dls = build_dataloaders(data_dir, args.img_size, args.subset)
    disease_count = len(dls.vocab[0])
    variety_count = len(dls.vocab[1])
    combined_loss, disease_error, variety_error, disease_loss, variety_loss = make_losses(disease_count)

    learn = vision_learner(
        dls,
        args.arch,
        pretrained=True,
        loss_func=combined_loss,
        metrics=(disease_error, variety_error, disease_loss, variety_loss),
        n_out=disease_count + variety_count,
    )
    if args.cpu:
        learn.model.to("cpu")
    else:
        learn = learn.to_fp16()

    print(f"Training {args.arch} for {args.epochs} epoch(s)")
    learn.fine_tune(args.epochs, 0.01)

    results = learn.validate()
    print(f"Validation disease error rate: {results[1]:.4f}")
    print(f"Validation variety error rate: {results[2]:.4f}")

    model_path = out_dir / "model.pkl"
    learn.export(model_path)
    print(f"Exported model: {model_path}")


if __name__ == "__main__":
    main()
