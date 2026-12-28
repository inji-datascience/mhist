"""MHIST data loading: annotations, splits, dataset, transforms.

Annotation columns (tab-separated in the official download):
    Image Name | Majority Vote Label | Number of Annotators who Selected SSA (Out of 7) | Partition
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

N_ANNOTATORS = 7
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_annotations(path):
    """Read the annotation file and add derived columns.

    Derived columns:
        y       1 = SSA, 0 = HP (majority vote)
        p_ssa   fraction of the 7 pathologists who chose SSA (the "soft label")
        agree   fraction who agreed with the majority, in [0.5, 1.0]
    """
    df = None
    for sep in ("\t", ","):
        cand = pd.read_csv(path, sep=sep)
        if cand.shape[1] == 4:
            df = cand
            break
    if df is None:
        raise ValueError(f"Expected 4 columns in {path}; check the file format.")

    df.columns = ["image", "label_str", "n_ssa", "partition"]
    for c in ("image", "label_str", "partition"):
        df[c] = df[c].astype(str).str.strip()
    df["label_str"] = df["label_str"].str.upper()
    df["partition"] = df["partition"].str.lower()
    df["n_ssa"] = df["n_ssa"].astype(int)

    unknown = set(df["label_str"]) - {"HP", "SSA"}
    if unknown:
        raise ValueError(f"Unexpected labels: {unknown}")
    unknown = set(df["partition"]) - {"train", "test"}
    if unknown:
        raise ValueError(f"Unexpected partitions: {unknown}")

    df["y"] = (df["label_str"] == "SSA").astype(int)
    mismatch = int(((df["n_ssa"] >= 4).astype(int) != df["y"]).sum())
    if mismatch:
        print(f"WARNING: {mismatch} rows where majority label != (n_ssa >= 4).")

    df["p_ssa"] = df["n_ssa"] / N_ANNOTATORS
    df["agree"] = np.maximum(df["p_ssa"], 1 - df["p_ssa"])
    return df.reset_index(drop=True)


def describe(df):
    for part in ("train", "test"):
        d = df[df["partition"] == part]
        print(f"{part}: n={len(d)}  SSA={int(d['y'].sum())}  HP={int((1 - d['y']).sum())}")


def make_splits(df, val_frac=0.15, split_seed=0):
    """Official train/test partition, plus a validation set carved out of train.

    The validation set is used for checkpoint selection and for fitting the
    temperature. The test set is never used for any decision.
    Note: MHIST has no patient IDs, so the train/val split is by image.
    """
    train_all = df[df["partition"] == "train"]
    test = df[df["partition"] == "test"].reset_index(drop=True)
    train, val = train_test_split(
        train_all, test_size=val_frac, stratify=train_all["y"], random_state=split_seed
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test


class RandomRotate90:
    def __call__(self, img):
        k = random.randint(0, 3)
        return img.rotate(90 * k) if k else img


def train_transform():
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            RandomRotate90(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def eval_transform():
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class MHISTDataset(Dataset):
    """Returns (image, hard label, soft label, agreement) for each image."""

    def __init__(self, df, image_dir, train):
        self.image_dir = Path(image_dir)
        self.names = df["image"].tolist()
        self.y = df["y"].values.astype(np.float32)
        self.p = df["p_ssa"].values.astype(np.float32)
        self.agree = df["agree"].values.astype(np.float32)
        self.tf = train_transform() if train else eval_transform()

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        img = Image.open(self.image_dir / self.names[i]).convert("RGB")
        return self.tf(img), self.y[i], self.p[i], self.agree[i]
