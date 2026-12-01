"""
models/exemplars.py
===================
[repro-v2] Answer-space alignment via retrieved in-context exemplars.

Error analysis of the v1 reproduction showed that most wrong answers to
non-spatial questions were *vocabulary* mismatches with the benchmark's
label space rather than wrong perception, e.g.
    "axial" vs "Transverse Plane", "Respiratory" vs "Chest",
    "T2 weighted" vs "T2", "Lungs" vs "Lung", "Coronal" vs "Coronal Plane".

To stay training-free, no parameters are updated. Instead, for every question
the k most similar (question, answer) pairs of the *training split* are shown
to the frozen answer generator as text-only exemplars. Pairs that belong to the
same image as the query are excluded (SLAKE re-uses images across splits), so
no answer for the query image can leak into the prompt.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

_TOK = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "is", "are", "in", "of", "this", "image", "picture", "does",
         "do", "what", "which", "to", "be", "it", "on", "or", "there"}


def _tokens(text: str) -> List[str]:
    toks = [t for t in _TOK.findall(text.lower())]
    # unigrams (without stop words) + bigrams (with them, to keep templates)
    uni = [t for t in toks if t not in _STOP]
    bi = [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
    return uni + bi


class ExemplarRetriever:
    def __init__(self, train_json: str, lang: str = "en", k: int = 8):
        data = json.load(open(train_json, encoding="utf-8"))
        self.items = [d for d in data if d.get("q_lang", "en") == lang]
        self.k = k
        docs = [_tokens(d["question"]) for d in self.items]
        df = Counter(t for doc in docs for t in set(doc))
        n = len(docs)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self.vocab = {t: i for i, t in enumerate(self.idf)}
        self.mat = np.zeros((n, len(self.vocab)), dtype=np.float32)
        for i, doc in enumerate(docs):
            for t, c in Counter(doc).items():
                self.mat[i, self.vocab[t]] = c * self.idf[t]
        self.mat /= np.linalg.norm(self.mat, axis=1, keepdims=True) + 1e-8

    def _vec(self, q: str) -> np.ndarray:
        v = np.zeros(len(self.vocab), dtype=np.float32)
        for t, c in Counter(_tokens(q)).items():
            if t in self.vocab:
                v[self.vocab[t]] = c * self.idf[t]
        return v / (np.linalg.norm(v) + 1e-8)

    def retrieve(self, question: str, exclude_img: Optional[str] = None) -> List[Tuple[str, str]]:
        sims = self.mat @ self._vec(question)
        out, seen = [], set()
        for i in np.argsort(-sims):
            d = self.items[i]
            if exclude_img is not None and d["img_name"] == exclude_img:
                continue
            key = (d["question"].strip().lower(), str(d["answer"]).strip().lower())
            if key in seen:
                continue
            seen.add(key)
            out.append((d["question"], str(d["answer"])))
            if len(out) >= self.k:
                break
        return out

    # ── [repro-v4, OPT-IN] visually similar training images ────────────────
    # NOTE: this exploits SLAKE's cross-split redundancy (adjacent slices of
    # the same scans appear in train and test). It uses training *labels*
    # non-parametrically (nearest neighbours). It is disabled by default and
    # must be reported separately from the training-free main result.

    def enable_visual(self, img_root: str, size: int = 32):
        from PIL import Image
        self._img_root = Path(img_root)
        self._vsize = size
        names = sorted({d["img_name"] for d in self.items})
        self._vnames = names
        self._vmat = np.stack([self._img_emb(n) for n in names])
        self._by_img = {}
        for i, d in enumerate(self.items):
            self._by_img.setdefault(d["img_name"], []).append(i)

    def _img_emb(self, name: str) -> np.ndarray:
        from PIL import Image
        a = np.asarray(Image.open(self._img_root / name).convert("L").resize(
            (self._vsize, self._vsize)), dtype=np.float32).ravel()
        a -= a.mean()
        return a / (np.linalg.norm(a) + 1e-6)

    def retrieve_visual(self, question: str, img_name: str, k: int = 3,
                        min_img_sim: float = 0.5, min_q_sim: float = 0.5) -> List[Tuple[str, str]]:
        q = self._vec(question)
        sims = self._vmat @ self._img_emb(img_name)
        out = []
        for j in np.argsort(-sims):
            if sims[j] < min_img_sim or len(out) >= k:
                break
            if self._vnames[j] == img_name:
                continue
            idx = self._by_img[self._vnames[j]]
            qs = self.mat[idx] @ q
            b = int(np.argmax(qs))
            if qs[b] >= min_q_sim:
                d = self.items[idx[b]]
                out.append((d["question"], str(d["answer"])))
        return out

    @staticmethod
    def format_visual(exemplars: List[Tuple[str, str]]) -> str:
        if not exemplars:
            return ""
        lines = ["Answers to similar questions on visually similar training images "
                 "(different images; they may differ from this one):"]
        lines += [f"Q: {q}\nA: {a}" for q, a in exemplars]
        return "\n".join(lines) + "\n\n"

    @staticmethod
    def format(exemplars: List[Tuple[str, str]]) -> str:
        if not exemplars:
            return ""
        lines = ["Answer-format examples from other images (use the same vocabulary and style; "
                 "they are NOT about this image):"]
        lines += [f"Q: {q}\nA: {a}" for q, a in exemplars]
        return "\n".join(lines) + "\n\n"
