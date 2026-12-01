"""
data/dataset.py
==============
Dataset loaders for Medical VQA benchmarks:
  - SLAKE   : bilingual, radiology (CT / MRI / X-ray), 642 images, 14 028 QA pairs
  - VQA-RAD : radiology, 315 images, 3 515 QA pairs
  - PathVQA : pathology, ~5 000 images, 32 000 QA pairs
  - PMC-VQA  : large-scale, 149 000 images, 227 000 QA pairs

Each sample returns a dict:
  {
    "image_id"   : str,
    "image"      : PIL.Image (RGB),
    "question"   : str,
    "answer"     : str,
    "answer_type": str,   # "CLOSED" | "OPEN"
    "question_type": str, # e.g. "PLANE", "ORGAN", "ABNORMALITY", ...
    "bbox"       : list[float] | None,  # [x1, y1, x2, y2] normalized [0,1]
    "mask_path"  : str | None,          # path to segmentation mask (if available)
    "split"      : str,                 # "train" | "val" | "test"
    "dataset"    : str,
  }
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from PIL import Image
try:
    from torch.utils.data import Dataset
except ImportError:
    # torch not installed — provide a minimal Dataset base class for CPU smoke test
    class Dataset:  # type: ignore
        def __len__(self): raise NotImplementedError
        def __getitem__(self, idx): raise NotImplementedError


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class MedVQADataset(Dataset):
    """Abstract base class for all Medical-VQA datasets."""

    ANSWER_TYPE_CLOSED = "CLOSED"
    ANSWER_TYPE_OPEN   = "OPEN"

    def __init__(self, root: str, split: str, image_size: Optional[tuple] = None):
        self.root       = Path(root)
        self.split      = split
        self.image_size = image_size     # (H, W) or None to keep original
        self.samples: List[Dict[str, Any]] = []
        self._load()

    def _load(self):
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx].copy()
        img    = Image.open(sample["image_path"]).convert("RGB")
        if self.image_size is not None:
            img = img.resize((self.image_size[1], self.image_size[0]), Image.BICUBIC)
        sample["image"] = img
        return sample

    # ── utilities ────────────────────────────────────────────────────────────
    @staticmethod
    def normalize_answer(answer: str) -> str:
        """Lower-case, strip punctuation, collapse whitespace."""
        import re, string
        answer = answer.lower().strip()
        answer = re.sub(r"[%s]" % re.escape(string.punctuation), "", answer)
        answer = re.sub(r"\s+", " ", answer)
        return answer

    @staticmethod
    def answer_type(answer: str) -> str:
        yes_no = {"yes", "no"}
        return MedVQADataset.ANSWER_TYPE_CLOSED if answer.lower().strip() in yes_no else \
               MedVQADataset.ANSWER_TYPE_OPEN


# ---------------------------------------------------------------------------
# SLAKE
# ---------------------------------------------------------------------------

class SLAKEDataset(MedVQADataset):
    """
    SLAKE: A Semantically-Labeled Knowledge-Enhanced Dataset for Medical VQA.
    Download: https://www.med-vqa.com/slake/

    Directory layout expected::

        SLAKE/
          imgs/
            xmlab0/source.jpg
            xmlab0/mask0.png
            ...
          train.json
          validate.json
          test.json
    """

    SPLIT_FILES = {
        "train": "train.json",
        "val":   "validation.json",   # SLAKE uses "validation.json" (not "validate.json")
        "test":  "test.json",
    }

    def __init__(
        self,
        root: str,
        split: str = "test",
        lang: str = "en",
        image_size: Optional[tuple] = None,
    ):
        self.lang = lang
        super().__init__(root, split, image_size)

    def _load(self):
        fname = self.SPLIT_FILES.get(self.split)
        if fname is None:
            raise ValueError(f"Unknown split '{self.split}'. Choose from {list(self.SPLIT_FILES)}")

        json_path = self.root / fname
        if not json_path.exists():
            raise FileNotFoundError(f"SLAKE annotation file not found: {json_path}")

        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)

        for entry in data:
            # Language filter
            if self.lang != "both" and entry.get("q_lang", "en") != self.lang:
                continue

            img_name  = entry["img_name"]           # e.g. "xmlab0/source.jpg"
            img_path  = self.root / "imgs" / img_name

            # Mask path (optional)
            mask_path = None
            if "mask" in entry:
                mask_path = str(self.root / "imgs" / entry["mask"])

            # Bounding box (normalized [0,1] in SLAKE)
            bbox = entry.get("bbox", None)

            self.samples.append({
                "image_id"     : entry.get("img_id", img_name),
                "image_path"   : str(img_path),
                "question"     : entry["question"],
                "answer"       : str(entry["answer"]),
                "answer_type"  : entry.get("answer_type", self.answer_type(str(entry["answer"]))),
                "question_type": entry.get("content_type", ""),
                "bbox"         : bbox,
                "mask_path"    : mask_path,
                "split"        : self.split,
                "dataset"      : "slake",
            })


# ---------------------------------------------------------------------------
# VQA-RAD
# ---------------------------------------------------------------------------

class VQARADDataset(MedVQADataset):
    """
    VQA-RAD: Radiology VQA from MedPix.
    Download: https://osf.io/89kps/

    Directory layout expected::

        VQA_RAD/
          VQA_RAD Dataset Public.json
          VQA_RAD Image Folder/
            synpic100.jpg
            ...
    """

    def _load(self):
        json_path = self.root / "VQA_RAD Dataset Public.json"
        if not json_path.exists():
            raise FileNotFoundError(f"VQA-RAD annotation not found: {json_path}")

        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)

        image_dir = self.root / "VQA_RAD Image Folder"

        for entry in data:
            # VQA-RAD uses "phrase_type" and stores split in a "split" field
            entry_split = entry.get("phrase_type", "").lower()
            # Map to train / test
            if self.split == "test" and "test" not in entry_split and \
               entry.get("image_organ") is not None:
                pass  # keep all; filter below
            if "split" in entry:
                if entry["split"].lower() != self.split:
                    continue

            img_name = entry["image_name"]
            img_path = image_dir / img_name
            answer   = str(entry.get("answer", ""))

            self.samples.append({
                "image_id"     : str(entry.get("qid", img_name)),
                "image_path"   : str(img_path),
                "question"     : entry["question"],
                "answer"       : answer,
                "answer_type"  : entry.get("answer_type", self.answer_type(answer)).upper(),
                "question_type": entry.get("question_type", ""),
                "bbox"         : None,
                "mask_path"    : None,
                "split"        : self.split,
                "dataset"      : "vqa_rad",
            })


# ---------------------------------------------------------------------------
# PathVQA
# ---------------------------------------------------------------------------

class PathVQADataset(MedVQADataset):
    """
    PathVQA: 30 000+ questions from pathology textbooks.
    Download: https://github.com/UCSD-AI4H/PathVQA

    Directory layout expected::

        PathVQA/
          pvqa/
            images/
              train/  val/  test/
            qas/
              train_vqa.pkl  val_vqa.pkl  test_vqa.pkl
    """

    def _load(self):
        import pickle

        pkl_path = self.root / "pvqa" / "qas" / f"{self.split}_vqa.pkl"
        if not pkl_path.exists():
            raise FileNotFoundError(f"PathVQA annotation not found: {pkl_path}")

        with open(pkl_path, "rb") as f:
            data = pickle.load(f)   # list of dicts with 'image', 'question', 'answer'

        img_dir = self.root / "pvqa" / "images" / self.split

        for entry in data:
            img_name = entry["image"]
            # PathVQA stores names without extension; try .jpg then .png
            img_path = img_dir / (img_name + ".jpg")
            if not img_path.exists():
                img_path = img_dir / (img_name + ".png")

            answer = str(entry["answer"])

            self.samples.append({
                "image_id"     : img_name,
                "image_path"   : str(img_path),
                "question"     : entry["question"],
                "answer"       : answer,
                "answer_type"  : self.answer_type(answer),
                "question_type": "",
                "bbox"         : None,
                "mask_path"    : None,
                "split"        : self.split,
                "dataset"      : "pathvqa",
            })


# ---------------------------------------------------------------------------
# PMC-VQA
# ---------------------------------------------------------------------------

class PMCVQADataset(MedVQADataset):
    """
    PMC-VQA: Large-scale Medical VQA from PubMed Central.
    Download: https://huggingface.co/datasets/xmcmic/PMC-VQA

    Directory layout expected::

        PMC_VQA/
          images/
            ...
          train.csv
          test.csv
          (validate.csv)
    """

    def _load(self):
        import csv

        split_file = "test.csv" if self.split == "test" else \
                     "validate.csv" if self.split == "val" else "train.csv"
        csv_path = self.root / split_file
        if not csv_path.exists():
            raise FileNotFoundError(f"PMC-VQA annotation not found: {csv_path}")

        img_dir = self.root / "images"

        with open(csv_path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_path = img_dir / row["Figure_path"]
                answer   = str(row.get("Answer", row.get("answer", "")))

                self.samples.append({
                    "image_id"     : row.get("Figure_path", ""),
                    "image_path"   : str(img_path),
                    "question"     : row.get("Question", row.get("question", "")),
                    "answer"       : answer,
                    "answer_type"  : self.answer_type(answer),
                    "question_type": row.get("Question_type", ""),
                    "bbox"         : None,
                    "mask_path"    : None,
                    "split"        : self.split,
                    "dataset"      : "pmc_vqa",
                })


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

DATASET_REGISTRY: Dict[str, type] = {
    "slake"   : SLAKEDataset,
    "vqa_rad" : VQARADDataset,
    "pathvqa" : PathVQADataset,
    "pmc_vqa" : PMCVQADataset,
}


def build_dataset(
    dataset_name: str,
    root: str,
    split: str,
    image_size: Optional[tuple] = None,
    **kwargs,
) -> MedVQADataset:
    """
    Factory function.

    Example::

        ds = build_dataset("slake", "./data/SLAKE", split="test", lang="en")
    """
    name = dataset_name.lower()
    if name not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset '{dataset_name}'. "
                         f"Choose from: {list(DATASET_REGISTRY)}")
    return DATASET_REGISTRY[name](root=root, split=split, image_size=image_size, **kwargs)
