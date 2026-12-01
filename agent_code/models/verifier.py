"""
models/verifier.py
==================
Evidence-Aware Verifier

Before generating a final answer, the verifier checks:
  1. Evidence completeness   C_comp  (Eq. 17)
  2. Geometric consistency   C_geo   (margin of the geometric decision)
  3. Tool agreement          C_agree (IoU between two tools' masks, Eq. 18)
  4. Conflict detection      C_conflict

The final confidence score (Eq. 20):
    C = w_p·C_per + w_g·C_geo + w_a·C_agree + w_c·C_comp - w_f·C_conflict

Decision (Eq. 21):
    C ≥ τ_high  → ANSWER
    τ_low < C < τ_high → REPLAN
    C ≤ τ_low   → ABSTAIN

Paper reference: Section 3.4 — Evidence Verification and Answer Generation
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from .spatial_graph import EntityNode, EvidenceType, SpatialEdge, SpatialEvidenceGraph


# ---------------------------------------------------------------------------
# Verification decision
# ---------------------------------------------------------------------------

class VerifierDecision(str, enum.Enum):
    ANSWER  = "ANSWER"    # C ≥ τ_high
    REPLAN  = "REPLAN"    # τ_low < C < τ_high
    ABSTAIN = "ABSTAIN"   # C ≤ τ_low


@dataclass
class VerificationResult:
    decision         : VerifierDecision
    confidence       : float
    # Component scores
    perception_conf  : float = 0.0
    geometric_conf   : float = 0.0
    agreement_conf   : float = 0.0
    completeness_conf: float = 0.0
    conflict_score   : float = 0.0
    # Failure details (used for replanning)
    missing_evidence : List[str] = field(default_factory=list)
    disputed_entities: List[str] = field(default_factory=list)
    conflicts        : List[str] = field(default_factory=list)
    # Supporting evidence string for the answer generator
    evidence_summary : str = ""


# ---------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------

class EvidenceVerifier:
    """
    Evaluates evidence quality and decides whether to answer, replan, or abstain.

    Parameters
    ----------
    weights : dict
        Confidence score weights {perception, geometric, agreement, completeness, conflict}
    threshold_high : float
        τ_high – answer threshold
    threshold_low : float
        τ_low  – abstain threshold
    agreement_threshold : float
        τ_agree – minimum IoU for tool agreement (Eq. 18)
    """

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        threshold_high: float      = 0.75,
        threshold_low: float       = 0.35,
        agreement_threshold: float = 0.50,
    ):
        default_w = {
            "perception"   : 0.25,
            "geometric"    : 0.30,
            "agreement"    : 0.20,
            "completeness" : 0.15,
            "conflict"     : 0.10,
        }
        self.w                   = {**default_w, **(weights or {})}
        self.threshold_high      = threshold_high
        self.threshold_low       = threshold_low
        self.agreement_threshold = agreement_threshold

    # ── Main entry point ─────────────────────────────────────────────────────

    def verify(
        self,
        graph: SpatialEvidenceGraph,
        required_evidence: List[str],
        reasoning_result: Any,
    ) -> VerificationResult:
        """
        Run all checks and return a VerificationResult.

        Parameters
        ----------
        graph            : the spatial evidence graph after tool execution
        required_evidence: list of evidence items specified in the spatial program
        reasoning_result : the value returned by the DeterministicExecutor
        """
        # 1. Evidence completeness
        C_comp, missing = self._completeness(graph, required_evidence)

        # 2. Geometric confidence (margin of the final decision)
        C_geo = self._geometric_confidence(reasoning_result)

        # 3. Tool agreement
        C_agree, disputed = self._tool_agreement(graph)

        # 4. Perception confidence (average tool confidence)
        C_per = self._perception_confidence(graph)

        # 5. Conflict detection
        C_conflict, conflicts = self._conflict_detection(graph)

        # 6. Composite score (Eq. 20)
        C = (
            self.w["perception"]    * C_per
            + self.w["geometric"]   * C_geo
            + self.w["agreement"]   * C_agree
            + self.w["completeness"]* C_comp
            - self.w["conflict"]    * C_conflict
        )
        C = float(np.clip(C, 0.0, 1.0))

        # 7. Decision (Eq. 21)
        if len(missing) > 0 and C_comp < 0.5:
            # Critical evidence missing → force replan
            decision = VerifierDecision.REPLAN
        elif C >= self.threshold_high:
            decision = VerifierDecision.ANSWER
        elif C <= self.threshold_low:
            decision = VerifierDecision.ABSTAIN
        else:
            decision = VerifierDecision.REPLAN

        # Build evidence summary
        evidence_summary = self._build_evidence_summary(graph, reasoning_result)

        return VerificationResult(
            decision          = decision,
            confidence        = C,
            perception_conf   = C_per,
            geometric_conf    = C_geo,
            agreement_conf    = C_agree,
            completeness_conf = C_comp,
            conflict_score    = C_conflict,
            missing_evidence  = missing,
            disputed_entities = disputed,
            conflicts         = conflicts,
            evidence_summary  = evidence_summary,
        )

    # ── Component checks ─────────────────────────────────────────────────────

    def _completeness(
        self,
        graph: SpatialEvidenceGraph,
        required_evidence: List[str],
    ) -> Tuple[float, List[str]]:
        """
        C_comp = Σ_d w_d·𝟙[d ∈ D_t] / Σ_d w_d   (Eq. 17)

        All evidence items are treated with uniform weight here.
        Returns (score, list_of_missing_items).
        """
        if not required_evidence:
            return 1.0, []

        all_categories = {e.category.lower() for e in graph.entities()}
        missing = []

        for item in required_evidence:
            item_lower = item.lower().replace(" ", "_")
            # Check if any entity with this category exists in the graph
            found = any(
                item_lower in cat.lower()
                for cat in all_categories
            )
            if not found:
                missing.append(item)

        score = (len(required_evidence) - len(missing)) / len(required_evidence)
        return float(score), missing

    def _geometric_confidence(self, reasoning_result: Any) -> float:
        """
        Geometric confidence: how decisive is the spatial comparison.
        For distance comparisons: margin = |d1 - d2| / max(d1, d2).
        For categorical results: 1.0 if unambiguous, 0.5 if boundary.
        """
        if reasoning_result is None:
            return 0.0

        if isinstance(reasoning_result, dict):
            val = reasoning_result.get("value", {})
            if isinstance(val, dict):
                # Comparison: two distances
                d1 = val.get("d1", None)
                d2 = val.get("d2", None)
                if d1 is not None and d2 is not None:
                    denom = max(d1, d2, 1e-6)
                    margin = abs(d1 - d2) / denom
                    # Normalize margin to [0, 1]
                    return float(min(margin * 5.0, 1.0))
                # Score-based
                score = val.get("score", None)
                if score is not None:
                    return float(np.clip(score, 0.0, 1.0))

        # Confidence field
        if hasattr(reasoning_result, "confidence"):
            return float(reasoning_result.confidence)

        return 0.6     # moderate default

    def _tool_agreement(
        self,
        graph: SpatialEvidenceGraph,
    ) -> Tuple[float, List[str]]:
        """
        C_agree(i) = IoU(M_i^(1), M_i^(2))   for entities seen by multiple tools.
        (Eq. 18)

        Returns (mean_agreement_score, list_of_disputed_entity_ids).
        """
        # Group entities by category
        from collections import defaultdict
        by_category: Dict[str, List[EntityNode]] = defaultdict(list)
        for e in graph.entities():
            by_category[e.category].append(e)

        agree_scores = []
        disputed     = []

        for cat, nodes in by_category.items():
            if len(nodes) < 2:
                continue
            # Compare first two (primary tools)
            m1 = nodes[0].mask
            m2 = nodes[1].mask

            if m1 is not None and m2 is not None:
                # Align shapes
                if m1.shape != m2.shape:
                    from skimage.transform import resize
                    m2 = resize(m2.astype(float), m1.shape, order=0,
                                preserve_range=True).astype(np.uint8)
                inter = int(np.logical_and(m1 > 0, m2 > 0).sum())
                union = int(np.logical_or(m1 > 0, m2 > 0).sum())
                iou   = inter / (union + 1e-6)
            elif nodes[0].bbox is not None and nodes[1].bbox is not None:
                # BBox IoU fallback
                b1, b2 = nodes[0].bbox, nodes[1].bbox
                ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
                ix2 = min(b1[2], b2[2]); iy2 = min(b1[3], b2[3])
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    a1 = (b1[2]-b1[0]) * (b1[3]-b1[1])
                    a2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
                    iou = inter / (a1 + a2 - inter + 1e-6)
                else:
                    iou = 0.0
            else:
                continue

            agree_scores.append(iou)
            if iou < self.agreement_threshold:
                disputed.append(nodes[0].entity_id)

        if not agree_scores:
            return 1.0, []

        return float(np.mean(agree_scores)), disputed

    def _perception_confidence(self, graph: SpatialEvidenceGraph) -> float:
        """Average detection confidence across all tool observations."""
        confs = [e.confidence for e in graph.entities()]
        return float(np.mean(confs)) if confs else 0.0

    def _conflict_detection(
        self,
        graph: SpatialEvidenceGraph,
    ) -> Tuple[float, List[str]]:
        """
        Detect conflicts: two COMPUTED edges with the same (src, tgt, relation)
        but inconsistent values (e.g. INSIDE vs OUTSIDE).
        """
        from collections import defaultdict
        edge_map: Dict[Tuple, List[Any]] = defaultdict(list)

        for e in graph.edges():
            if e.evidence_type != EvidenceType.COMPUTED:
                continue
            key = (e.source_id, e.target_id, e.relation_type)
            edge_map[key].append(e.value)

        conflicts = []
        n_conflict = 0

        for key, values in edge_map.items():
            if len(values) < 2:
                continue
            # Check label consistency for categorical values
            labels = []
            for v in values:
                if isinstance(v, dict):
                    labels.append(v.get("label", ""))
                elif isinstance(v, str):
                    labels.append(v)
            if len(set(labels)) > 1:
                n_conflict += 1
                conflicts.append(f"{key[0]}-{key[1]}: {labels}")

        total = max(len(edge_map), 1)
        conflict_rate = n_conflict / total
        return float(conflict_rate), conflicts

    # ── Evidence summary ─────────────────────────────────────────────────────

    @staticmethod
    def _build_evidence_summary(
        graph: SpatialEvidenceGraph,
        reasoning_result: Any,
    ) -> str:
        """Build a human-readable evidence string for the answer generator."""
        # [repro] Positions are reported in normalised image coordinates with
        # an explicit image side, which the answer generator can use directly
        # (raw pixel boxes were hard for the LLM to interpret).
        lines = []
        for e in graph.entities():
            if e.bbox is not None and e.image_shape is not None:
                H, W = e.image_shape
                x1, y1, x2, y2 = [float(v) for v in e.bbox]
                cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
                hs = "image left" if cx < 0.45 else "image right" if cx > 0.55 else "center"
                vs = "top" if cy < 0.45 else "bottom" if cy > 0.55 else "middle"
                lines.append(
                    f"  - '{e.category}' via {e.source_tool} (conf {e.confidence:.2f}): "
                    f"box x[{x1/W:.2f}-{x2/W:.2f}] y[{y1/H:.2f}-{y2/H:.2f}], "
                    f"centre ({cx:.2f}, {cy:.2f}) -> {hs}, {vs}"
                    + (", mask available" if e.mask is not None else "")
                )
            elif e.bbox is None:
                lines.append(f"  - '{e.category}' via {e.source_tool} (image-level, conf {e.confidence:.2f})")
        if not lines:
            lines.append("  (no entity could be localized)")
        return "\n".join(lines)
