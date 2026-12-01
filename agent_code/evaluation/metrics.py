"""
evaluation/metrics.py
=====================
All evaluation metrics described in the paper (Appendix C):

  Answer correctness:
    - Accuracy (Eq. 25) — exact-match for closed-ended questions
    - BERTScore, BLEU, ROUGE-L — for open-ended questions

  Spatial reasoning:
    - Per-relation accuracy Acc_r (Eq. 26)
    - Macro-averaged spatial accuracy mAcc_spatial (Eq. 27)

  Grounding quality:
    - IoU, Dice, Pointing-game accuracy (Eq. 28)

  Evidence consistency:
    - AEC  — Answer–Evidence Consistency (Eq. 29)
    - GAA  — Grounded Answer Accuracy (Eq. 30)

  Agent efficiency:
    - PESR — Program Execution Success Rate (Eq. 31)
    - TSR  — Tool Success Rate
    - ECR  — Evidence Completion Rate (Eq. 32)
    - Coverage / Selective Risk / AURC (Eq. 33–34)
"""

from __future__ import annotations

import re
import string
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Text normalisation
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """Lower-case, strip punctuation & articles, collapse spaces."""
    text = text.lower().strip()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[%s]" % re.escape(string.punctuation), "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# Medical synonym mapping for answer normalisation
MEDICAL_SYNONYMS: Dict[str, str] = {
    "opacity"        : "opacity",
    "abnormal shadow": "opacity",
    "pulmonary shadow": "opacity",
    "yes"            : "yes",
    "no"             : "no",
    "true"           : "yes",
    "false"          : "no",
    "present"        : "yes",
    "absent"         : "no",
}


def normalize_answer(answer: str) -> str:
    text = normalize_text(answer)
    return MEDICAL_SYNONYMS.get(text, text)


# ---------------------------------------------------------------------------
# Accuracy  (Eq. 25)
# ---------------------------------------------------------------------------

def compute_accuracy(
    predictions: List[str],
    references:  List[str],
) -> float:
    """
    Acc = (1/N) Σ 𝟙[Â_i = A_i]  (Eq. 25)

    Both prediction and reference are normalised before comparison.
    """
    assert len(predictions) == len(references), "Length mismatch"
    correct = sum(
        normalize_answer(p) == normalize_answer(r)
        for p, r in zip(predictions, references)
    )
    return correct / max(len(predictions), 1)


# ---------------------------------------------------------------------------
# BERTScore, BLEU, ROUGE-L
# ---------------------------------------------------------------------------

def compute_bert_score(
    predictions: List[str],
    references:  List[str],
    model_type: str = "distilbert-base-uncased",
    batch_size: int = 32,
) -> Dict[str, float]:
    """Return mean Precision, Recall, F1 from BERTScore."""
    try:
        from bert_score import score as bert_score_fn
        P, R, F = bert_score_fn(
            predictions, references,
            model_type = model_type,
            batch_size = batch_size,
            verbose    = False,
        )
        return {
            "bert_precision": float(P.mean()),
            "bert_recall"   : float(R.mean()),
            "bert_f1"       : float(F.mean()),
        }
    except ImportError:
        print("[Metrics] bert-score not installed. Skipping BERTScore.")
        return {"bert_precision": 0.0, "bert_recall": 0.0, "bert_f1": 0.0}


def compute_bleu(
    predictions: List[str],
    references:  List[str],
) -> float:
    """BLEU-4 score using sacrebleu / nltk."""
    try:
        from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
        smoothing = SmoothingFunction().method1
        ref_tokenised = [[r.split()] for r in references]
        hyp_tokenised = [p.split() for p in predictions]
        return corpus_bleu(ref_tokenised, hyp_tokenised,
                           smoothing_function=smoothing)
    except Exception:
        return 0.0


def compute_rouge_l(
    predictions: List[str],
    references:  List[str],
) -> float:
    """ROUGE-L F1."""
    try:
        from rouge_score import rouge_scorer
        scorer  = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        scores  = [scorer.score(r, p)["rougeL"].fmeasure
                   for p, r in zip(predictions, references)]
        return float(np.mean(scores))
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Per-relation spatial accuracy  (Eq. 26–27)
# ---------------------------------------------------------------------------

def compute_spatial_accuracy(
    predictions:    List[str],
    references:     List[str],
    relation_types: List[str],
) -> Dict[str, float]:
    """
    Compute per-relation accuracy Acc_r and macro-averaged mAcc_spatial.

    Returns a dict:  {"location": 0.87, "laterality": 0.91, ..., "macro_avg": 0.82}
    """
    per_relation: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for pred, ref, rel in zip(predictions, references, relation_types):
        per_relation[rel].append((pred, ref))

    result = {}
    for rel, pairs in per_relation.items():
        preds = [p for p, _ in pairs]
        refs  = [r for _, r in pairs]
        result[rel] = compute_accuracy(preds, refs)

    if result:
        result["macro_avg"] = float(np.mean(list(result.values())))
    else:
        result["macro_avg"] = 0.0
    return result


# ---------------------------------------------------------------------------
# Grounding metrics  (Eq. 28)
# ---------------------------------------------------------------------------

def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Intersection over Union for binary masks."""
    if pred_mask is None or gt_mask is None:
        return 0.0
    inter = np.logical_and(pred_mask > 0, gt_mask > 0).sum()
    union = np.logical_or( pred_mask > 0, gt_mask > 0).sum()
    return float(inter / (union + 1e-6))


def compute_dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Dice coefficient for binary masks."""
    if pred_mask is None or gt_mask is None:
        return 0.0
    inter = np.logical_and(pred_mask > 0, gt_mask > 0).sum()
    denom = (pred_mask > 0).sum() + (gt_mask > 0).sum()
    return float(2 * inter / (denom + 1e-6))


def compute_pointing_game(
    pred_bbox: np.ndarray,
    gt_bbox:   np.ndarray,
    highest_confidence_point: Optional[np.ndarray] = None,
) -> bool:
    """
    Pointing-game: highest-confidence point in pred_bbox is inside gt_bbox.
    If highest_confidence_point is None, uses the centroid of pred_bbox.
    """
    if pred_bbox is None or gt_bbox is None:
        return False
    if highest_confidence_point is None:
        # Use centroid of predicted bbox
        point = np.array([
            (pred_bbox[0] + pred_bbox[2]) / 2,
            (pred_bbox[1] + pred_bbox[3]) / 2,
        ])
    else:
        point = highest_confidence_point

    inside = (gt_bbox[0] <= point[0] <= gt_bbox[2] and
              gt_bbox[1] <= point[1] <= gt_bbox[3])
    return bool(inside)


def compute_grounding_metrics(
    pred_masks: List[Optional[np.ndarray]],
    gt_masks:   List[Optional[np.ndarray]],
    pred_bboxes: List[Optional[np.ndarray]] = None,
    gt_bboxes:   List[Optional[np.ndarray]] = None,
) -> Dict[str, float]:
    """Aggregate IoU, Dice, and pointing-game accuracy over a dataset split."""
    ious   = []
    dices  = []
    points = []

    for i in range(len(pred_masks)):
        pm = pred_masks[i]
        gm = gt_masks[i]
        if pm is not None and gm is not None:
            ious.append(compute_iou(pm, gm))
            dices.append(compute_dice(pm, gm))

        if pred_bboxes is not None and gt_bboxes is not None:
            pb = pred_bboxes[i]
            gb = gt_bboxes[i]
            if pb is not None and gb is not None:
                points.append(1.0 if compute_pointing_game(pb, gb) else 0.0)

    return {
        "iou"           : float(np.mean(ious))   if ious   else 0.0,
        "dice"          : float(np.mean(dices))  if dices  else 0.0,
        "pointing_game" : float(np.mean(points)) if points else 0.0,
    }


# ---------------------------------------------------------------------------
# Answer–Evidence Consistency  (Eq. 29)
# ---------------------------------------------------------------------------

def compute_aec(
    predicted_relations: List[str],
    executed_relations:  List[str],
) -> float:
    """
    AEC = (1/N_ans) Σ 𝟙[Rel(Â_i) = Execute(Π_i, G_i)]

    predicted_relations : spatial claim extracted from the generated answer
    executed_relations  : relation returned by DeterministicExecutor
    """
    assert len(predicted_relations) == len(executed_relations)
    correct = sum(
        normalize_answer(p) == normalize_answer(e)
        for p, e in zip(predicted_relations, executed_relations)
    )
    return correct / max(len(predicted_relations), 1)


# ---------------------------------------------------------------------------
# Grounded Answer Accuracy  (Eq. 30)
# ---------------------------------------------------------------------------

def compute_gaa(
    predictions:        List[str],
    references:         List[str],
    evidence_valid:     List[bool],
) -> float:
    """
    GAA = (1/N) Σ 𝟙[Â_i = A_i] · 𝟙[E_i is valid]
    """
    assert len(predictions) == len(references) == len(evidence_valid)
    correct = sum(
        (normalize_answer(p) == normalize_answer(r)) and ev
        for p, r, ev in zip(predictions, references, evidence_valid)
    )
    return correct / max(len(predictions), 1)


# ---------------------------------------------------------------------------
# Program Execution Success Rate  (Eq. 31)
# ---------------------------------------------------------------------------

def compute_pesr(executable_flags: List[bool]) -> float:
    """
    PESR = (1/N) Σ 𝟙[Π_i is syntactically valid and executable]
    """
    return float(np.mean(executable_flags)) if executable_flags else 0.0


# ---------------------------------------------------------------------------
# Tool Success Rate
# ---------------------------------------------------------------------------

def compute_tsr(tool_success_flags: List[bool]) -> float:
    """Fraction of tool calls that returned valid structured outputs."""
    return float(np.mean(tool_success_flags)) if tool_success_flags else 0.0


# ---------------------------------------------------------------------------
# Evidence Completion Rate  (Eq. 32)
# ---------------------------------------------------------------------------

def compute_ecr(
    required_sets: List[List[str]],
    acquired_sets: List[List[str]],
) -> float:
    """
    ECR = (1/N) Σ 𝟙[D_{Q_i} ⊆ D_{G_i}]

    For each sample, check whether all required evidence items were acquired.
    """
    complete = sum(
        all(item in acquired for item in required)
        for required, acquired in zip(required_sets, acquired_sets)
    )
    return complete / max(len(required_sets), 1)


# ---------------------------------------------------------------------------
# Coverage & Selective Risk  (Eq. 33–34)
# ---------------------------------------------------------------------------

def compute_coverage(confidence_scores: List[float], threshold: float) -> float:
    """Coverage(τ) = (1/N) Σ 𝟙[C_i ≥ τ]"""
    return float(np.mean([c >= threshold for c in confidence_scores]))


def compute_selective_risk(
    confidence_scores: List[float],
    correct_flags:     List[bool],
    threshold: float,
) -> float:
    """
    Risk(τ) = Σ 𝟙[C_i ≥ τ]·𝟙[Â_i ≠ A_i] / Σ 𝟙[C_i ≥ τ]
    """
    answered = [(c, ok) for c, ok in zip(confidence_scores, correct_flags)
                if c >= threshold]
    if not answered:
        return 0.0
    errors = sum(1 for _, ok in answered if not ok)
    return errors / len(answered)


def compute_aurc(
    confidence_scores: List[float],
    correct_flags:     List[bool],
    n_points: int = 100,
) -> float:
    """
    Area Under the Risk–Coverage Curve (lower is better).
    """
    thresholds = np.linspace(0.0, 1.0, n_points)
    risks      = []
    covers     = []
    for tau in thresholds:
        cov  = compute_coverage(confidence_scores, tau)
        risk = compute_selective_risk(confidence_scores, correct_flags, tau)
        covers.append(cov)
        risks.append(risk)
    # Integrate using the trapezoidal rule over coverage axis
    covers_arr = np.array(covers)
    risks_arr  = np.array(risks)
    idx = np.argsort(covers_arr)
    _trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(_trapz(risks_arr[idx], covers_arr[idx]))


# ---------------------------------------------------------------------------
# Aggregate evaluation function
# ---------------------------------------------------------------------------

def evaluate_all(results: List[Dict]) -> Dict[str, float]:
    """
    Compute all metrics from a list of per-sample result dicts.

    Each dict should contain:
        prediction, reference, answer_type, relation_type,
        pred_mask (optional), gt_mask (optional),
        pred_bbox (optional), gt_bbox (optional),
        predicted_relation (optional), executed_relation (optional),
        evidence_valid (bool), program_executable (bool),
        tool_calls (list of success bools),
        required_evidence (list), acquired_evidence (list),
        confidence (float),
    """
    preds        = [r["prediction"]  for r in results]
    refs         = [r["reference"]   for r in results]
    confs        = [r.get("confidence", 0.5) for r in results]
    correct      = [normalize_answer(p) == normalize_answer(r)
                    for p, r in zip(preds, refs)]

    metrics: Dict[str, float] = {}

    # Answer correctness
    metrics["accuracy"] = compute_accuracy(preds, refs)

    # Text generation quality (open-ended only)
    open_idx = [i for i, r in enumerate(results)
                if r.get("answer_type", "OPEN").upper() == "OPEN"]
    if open_idx:
        open_preds = [preds[i] for i in open_idx]
        open_refs  = [refs[i]  for i in open_idx]
        bs = compute_bert_score(open_preds, open_refs)
        metrics.update(bs)
        metrics["bleu"]    = compute_bleu(open_preds, open_refs)
        metrics["rouge_l"] = compute_rouge_l(open_preds, open_refs)

    # Spatial accuracy
    rel_types = [r.get("relation_type", "unknown") for r in results]
    spatial_m = compute_spatial_accuracy(preds, refs, rel_types)
    for k, v in spatial_m.items():
        metrics[f"spatial_{k}"] = v

    # Grounding metrics
    pred_masks  = [r.get("pred_mask")  for r in results]
    gt_masks    = [r.get("gt_mask")    for r in results]
    pred_bboxes = [r.get("pred_bbox")  for r in results]
    gt_bboxes   = [r.get("gt_bbox")    for r in results]
    if any(m is not None for m in gt_masks):
        g_metrics = compute_grounding_metrics(pred_masks, gt_masks, pred_bboxes, gt_bboxes)
        metrics.update(g_metrics)

    # AEC
    pred_rels = [r.get("predicted_relation", "") for r in results]
    exec_rels = [r.get("executed_relation",  "") for r in results]
    if any(pred_rels):
        metrics["aec"] = compute_aec(pred_rels, exec_rels)

    # GAA
    ev_valid = [r.get("evidence_valid", True) for r in results]
    metrics["gaa"] = compute_gaa(preds, refs, ev_valid)

    # PESR, TSR
    metrics["pesr"] = compute_pesr([r.get("program_executable", True) for r in results])
    all_tool_flags  = []
    for r in results:
        all_tool_flags.extend(r.get("tool_success_flags", []))
    if all_tool_flags:
        metrics["tsr"] = compute_tsr(all_tool_flags)

    # ECR
    req_sets = [r.get("required_evidence", []) for r in results]
    acq_sets = [r.get("acquired_evidence",  []) for r in results]
    metrics["ecr"] = compute_ecr(req_sets, acq_sets)

    # Abstention / coverage
    metrics["coverage_0.5"] = compute_coverage(confs, 0.5)
    metrics["coverage_0.75"]= compute_coverage(confs, 0.75)
    metrics["selective_risk_0.5"]  = compute_selective_risk(confs, correct, 0.5)
    metrics["selective_risk_0.75"] = compute_selective_risk(confs, correct, 0.75)
    metrics["aurc"] = compute_aurc(confs, correct)

    return metrics
