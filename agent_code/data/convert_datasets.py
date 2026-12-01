#!/usr/bin/env python
"""
Convert VQA-RAD, PathVQA and PMC-VQA (HuggingFace copies, see
reproducibility/models_manifest.json) into the SLAKE-style layout used by the
runner / evaluator / SFT scripts:

    data/<NAME>/{train,validation,test}.json   +   data/<NAME>/imgs/<file>

Each entry: qid, img_name, question, answer, answer_type (CLOSED for yes/no or
multiple-choice, else OPEN), content_type, base_type ("vqa"), q_lang ("en"),
modality, location.

  * VQA-RAD  (flaviagiammarino/vqa-rad): official train / test. No validation
    split exists -> 10 % of the TRAIN *images* are held out as validation
    (grouped by image, so no image is shared with train).
  * PathVQA  (flaviagiammarino/path-vqa): official train / validation / test.
  * PMC-VQA  (xmcmic/PMC-VQA): multiple choice. train_2.csv / test_2.csv
    (images_2.zip, the cleaned v2 release) are used; 5 % of train_2 images are
    held out as validation. The question text lists the options, the reference
    answer is the text of the correct option.

    python data/convert_datasets.py --which vqa_rad path_vqa pmc_vqa
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"


def answer_type(ans: str, mc: bool = False) -> str:
    return "CLOSED" if mc or str(ans).strip().lower() in ("yes", "no") else "OPEN"


def save(out_dir: Path, splits: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        json.dump(items, open(out_dir / f"{name}.json", "w"), indent=1, ensure_ascii=False)
        print(f"  {out_dir.name}/{name}.json: {len(items)} QA, "
              f"{len({x['img_name'] for x in items})} images, "
              f"closed={sum(x['answer_type']=='CLOSED' for x in items)}")


def from_parquet(name: str, raw_dir: Path, out_dir: Path, split_map: dict, val_frac=None, seed=0):
    import pandas as pd
    (out_dir / "imgs").mkdir(parents=True, exist_ok=True)
    splits, qid = {}, 0
    for hf_split, our_split in split_map.items():
        files = sorted(glob.glob(str(raw_dir / "data" / f"{hf_split}-*.parquet")))
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        items = []
        for _, row in df.iterrows():
            b = row["image"]["bytes"]
            h = hashlib.md5(b).hexdigest()[:16]
            img_name = f"{h}.jpg"
            p = out_dir / "imgs" / img_name
            if not p.exists():
                from PIL import Image
                Image.open(io.BytesIO(b)).convert("RGB").save(p, quality=95)
            ans = str(row["answer"]).strip()
            items.append({
                "qid": qid, "img_name": img_name, "question": str(row["question"]).strip(),
                "answer": ans, "answer_type": answer_type(ans), "content_type": "",
                "base_type": "vqa", "q_lang": "en", "modality": "", "location": "",
            })
            qid += 1
        splits[our_split] = items
    if val_frac:
        imgs = sorted({x["img_name"] for x in splits["train"]})
        random.Random(seed).shuffle(imgs)
        held = set(imgs[: int(len(imgs) * val_frac)])
        splits["validation"] = [x for x in splits["train"] if x["img_name"] in held]
        splits["train"] = [x for x in splits["train"] if x["img_name"] not in held]
    # leakage report: images shared between test and train
    tr = {x["img_name"] for x in splits["train"]}
    te = {x["img_name"] for x in splits["test"]}
    print(f"  [{name}] test images also in train: {len(te & tr)} / {len(te)}")
    save(out_dir, splits)


def _strip_choice(c: str, L: str) -> str:
    import re
    c = str(c).strip()
    c = re.sub(rf"^\(?{L}\)?\s*[:.)]\s*", "", c)
    return c.strip().rstrip(".").strip()


def pmc_vqa(raw_dir: Path, out_dir: Path, n_train=20000, n_val=1000, seed=0):
    """train / validation from train_2.csv (v2 images in figures/), test =
    test_clean.csv (2,000 manually cleaned questions, v1 images in images/)."""
    import os
    import pandas as pd
    (out_dir / "imgs").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    qid = 0

    def make(row, img_dir, label):
        nonlocal qid
        fig = str(row["Figure_path"]).strip()
        src = raw_dir / img_dir / fig
        if not src.exists():
            return None
        dst = out_dir / "imgs" / fig
        if not dst.exists() and not dst.is_symlink():
            os.symlink(src, dst)
        choices = [_strip_choice(row[f"Choice {L}"], L) for L in "ABCD"]
        if label not in "ABCD" or not label:
            return None
        q = str(row["Question"]).strip()
        q = q + "\nChoices: " + " ".join(f"({L}) {c}" for L, c in zip("ABCD", choices))
        it = {"qid": qid, "img_name": fig, "question": q, "answer": choices["ABCD".index(label)],
              "answer_type": "CLOSED", "content_type": "", "base_type": "vqa", "q_lang": "en",
              "modality": "", "location": "", "choices": choices, "answer_label": label}
        qid += 1
        return it

    tr = pd.read_csv(raw_dir / "train_2.csv")
    imgs = sorted(set(tr["Figure_path"].astype(str).str.strip()))
    rng.shuffle(imgs)
    held = set(imgs[: int(0.05 * len(imgs))])
    train_rows = tr[~tr["Figure_path"].astype(str).str.strip().isin(held)].sample(
        n=min(n_train, len(tr)), random_state=seed)
    val_rows = tr[tr["Figure_path"].astype(str).str.strip().isin(held)].sample(
        n=n_val, random_state=seed)
    splits = {"train": [], "validation": [], "test": []}
    for _, r in train_rows.iterrows():
        it = make(r, "figures", str(r["Answer"]).strip()[:1].upper()); it and splits["train"].append(it)
    for _, r in val_rows.iterrows():
        it = make(r, "figures", str(r["Answer"]).strip()[:1].upper()); it and splits["validation"].append(it)
    te = pd.read_csv(raw_dir / "test_clean.csv")
    for _, r in te.iterrows():
        it = make(r, "images", str(r["Answer_label"]).strip()[:1].upper()); it and splits["test"].append(it)
    print(f"  [PMC-VQA] test_clean usable: {len(splits['test'])} / {len(te)}")
    save(out_dir, splits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", nargs="+", default=["vqa_rad", "path_vqa", "pmc_vqa"])
    args = ap.parse_args()
    if "vqa_rad" in args.which:
        from_parquet("VQA-RAD", RAW / "vqa-rad", ROOT / "VQA_RAD",
                     {"train": "train", "test": "test"}, val_frac=0.10)
    if "path_vqa" in args.which:
        from_parquet("PathVQA", RAW / "path-vqa", ROOT / "PathVQA",
                     {"train": "train", "validation": "validation", "test": "test"})
    if "pmc_vqa" in args.which:
        pmc_vqa(RAW / "pmc-vqa", ROOT / "PMC_VQA")


if __name__ == "__main__":
    main()
