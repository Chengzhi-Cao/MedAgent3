"""
models/executor.py
==================
Deterministic Spatial Executor

Computes all spatial relations (containment, overlap, direction, distance,
comparison) from the entities stored in a SpatialEvidenceGraph using
deterministic geometric operations — no neural-network inference.

Paper references: Equations (11)–(16), Section 3.3
"""

from __future__ import annotations

import uuid
from typing import Dict, List, Optional, Tuple

import numpy as np

from .spatial_graph import (
    DirectionLabel,
    EntityNode,
    EvidenceType,
    RelationType,
    SpatialEdge,
    SpatialEvidenceGraph,
)


# ---------------------------------------------------------------------------
# Low-level geometry helpers
# ---------------------------------------------------------------------------

def _mask_intersection(m1: np.ndarray, m2: np.ndarray) -> int:
    return int(np.logical_and(m1 > 0, m2 > 0).sum())


def _mask_union(m1: np.ndarray, m2: np.ndarray) -> int:
    return int(np.logical_or(m1 > 0, m2 > 0).sum())


def _bbox_intersection_area(b1: np.ndarray, b2: np.ndarray) -> float:
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def _bbox_area(b: np.ndarray) -> float:
    return max(0.0, (b[2] - b[0]) * (b[3] - b[1]))


def _mask_or_bbox_inside_score(
    entity_i: EntityNode,
    entity_j: EntityNode,
    epsilon: float = 1e-6,
) -> float:
    """
    Containment score  s_inside(i, j) = |M_i ∩ M_j| / (|M_i| + ε)   (Eq. 11)

    Uses masks when available; falls back to bounding-box approximation.
    """
    if entity_i.mask is not None and entity_j.mask is not None:
        # Ensure same shape
        if entity_i.mask.shape != entity_j.mask.shape:
            # Resize j mask to i mask shape
            from skimage.transform import resize
            mj = resize(entity_j.mask.astype(float), entity_i.mask.shape,
                        order=0, preserve_range=True).astype(np.uint8)
        else:
            mj = entity_j.mask
        intersect = _mask_intersection(entity_i.mask, mj)
        area_i    = int((entity_i.mask > 0).sum())
        return intersect / (area_i + epsilon)

    # Fall back to bbox
    if entity_i.bbox is not None and entity_j.bbox is not None:
        inter = _bbox_intersection_area(entity_i.bbox, entity_j.bbox)
        area_i = _bbox_area(entity_i.bbox)
        return inter / (area_i + epsilon)

    return 0.0


def _overlap_score(
    entity_i: EntityNode,
    entity_j: EntityNode,
    epsilon: float = 1e-6,
) -> float:
    """
    Overlap / IoU score  s_overlap(i, j) = |M_i ∩ M_j| / |M_i ∪ M_j|  (Eq. 12)
    """
    if entity_i.mask is not None and entity_j.mask is not None:
        if entity_i.mask.shape != entity_j.mask.shape:
            from skimage.transform import resize
            mj = resize(entity_j.mask.astype(float), entity_i.mask.shape,
                        order=0, preserve_range=True).astype(np.uint8)
        else:
            mj = entity_j.mask
        inter = _mask_intersection(entity_i.mask, mj)
        union = _mask_union(entity_i.mask, mj)
        return inter / (union + epsilon)

    if entity_i.bbox is not None and entity_j.bbox is not None:
        inter = _bbox_intersection_area(entity_i.bbox, entity_j.bbox)
        ai    = _bbox_area(entity_i.bbox)
        aj    = _bbox_area(entity_j.bbox)
        union = ai + aj - inter
        return inter / (union + epsilon)

    return 0.0


def _boundary_distance(
    entity_i: EntityNode,
    entity_j: EntityNode,
) -> float:
    """
    Minimum boundary distance  d(i, j)  (Eq. 13).
    Uses mask boundary when available; bounding-box boundary as fallback.
    """
    def _bbox_closest_point(b: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Closest point on bbox boundary to query point q."""
        return np.array([
            np.clip(q[0], b[0], b[2]),
            np.clip(q[1], b[1], b[3]),
        ])

    if entity_i.mask is not None and entity_j.mask is not None:
        # Compute mask boundaries using erosion
        from scipy.ndimage import binary_erosion
        edge_i = entity_i.mask.astype(bool) & ~binary_erosion(entity_i.mask.astype(bool))
        edge_j = entity_j.mask.astype(bool) & ~binary_erosion(entity_j.mask.astype(bool))
        pts_i  = np.argwhere(edge_i)   # (N, 2) in (row, col) = (y, x)
        pts_j  = np.argwhere(edge_j)

        if len(pts_i) == 0 or len(pts_j) == 0:
            return _boundary_distance_bbox(entity_i, entity_j)

        # Approximate minimum distance: sample up to 500 boundary pixels each
        rng = np.random.default_rng(0)
        idx_i = rng.choice(len(pts_i), min(500, len(pts_i)), replace=False)
        idx_j = rng.choice(len(pts_j), min(500, len(pts_j)), replace=False)
        pi    = pts_i[idx_i][:, ::-1].astype(float)   # convert to (x, y)
        pj    = pts_j[idx_j][:, ::-1].astype(float)

        # Brute-force pairwise min distance (small sets, fast enough)
        from scipy.spatial.distance import cdist
        dmat = cdist(pi, pj)
        return float(dmat.min())

    return _boundary_distance_bbox(entity_i, entity_j)


def _boundary_distance_bbox(
    entity_i: EntityNode,
    entity_j: EntityNode,
) -> float:
    """Fallback bbox boundary distance."""
    if entity_i.bbox is None or entity_j.bbox is None:
        return float("inf")
    ci = np.array([(entity_i.bbox[0] + entity_i.bbox[2]) / 2,
                   (entity_i.bbox[1] + entity_i.bbox[3]) / 2])
    b  = entity_j.bbox
    cj_clamped = np.array([np.clip(ci[0], b[0], b[2]),
                           np.clip(ci[1], b[1], b[3])])
    return float(np.linalg.norm(ci - cj_clamped))


def _normalized_distance(
    raw_distance: float,
    reference_width: float,
    epsilon: float = 1e-6,
) -> float:
    """Normalise distance by anatomical reference width  (Eq. 14)."""
    return raw_distance / (reference_width + epsilon)


def _directional_relation(
    entity_i: EntityNode,
    entity_j: EntityNode,
    delta_x: float = 0.05,
    delta_y: float = 0.05,
) -> Dict:
    """
    Compute directional relation  r^x_ij  and  r^y_ij  (Eq. 15).

    Uses anatomical coordinates (norm_coords) when available;
    falls back to bbox centroid in pixel space.
    """
    if entity_i.norm_coords is not None and entity_j.norm_coords is not None:
        xi, yi = entity_i.norm_coords
        xj, yj = entity_j.norm_coords
    elif entity_i.bbox is not None and entity_j.bbox is not None:
        xi, yi = entity_i.centroid()
        xj, yj = entity_j.centroid()
    else:
        return {"horizontal": DirectionLabel.ALIGNED, "vertical": DirectionLabel.ALIGNED}

    # Horizontal
    if xi < xj - delta_x:
        h = DirectionLabel.LEFT_OF
    elif xi > xj + delta_x:
        h = DirectionLabel.RIGHT_OF
    else:
        h = DirectionLabel.ALIGNED

    # Vertical (image y increases downward, so smaller y = higher in image)
    if yi < yj - delta_y:
        v = DirectionLabel.ABOVE
    elif yi > yj + delta_y:
        v = DirectionLabel.BELOW
    else:
        v = DirectionLabel.ALIGNED

    return {"horizontal": h, "vertical": v}


# ---------------------------------------------------------------------------
# Deterministic Spatial Executor
# ---------------------------------------------------------------------------

class DeterministicExecutor:
    """
    Computes spatial relations between all pairs of entities in the graph
    and stores them back as COMPUTED edges.

    Paper: Section 3.3 — the control plane enforces evidence requirements,
    executes geometric operations, and derives R from G.
    """

    def __init__(
        self,
        threshold_inside: float = 0.70,
        threshold_near:   float = 0.15,
        direction_margin: float = 0.05,
        epsilon:          float = 1e-6,
    ):
        self.threshold_inside = threshold_inside
        self.threshold_near   = threshold_near
        self.direction_margin = direction_margin
        self.epsilon          = epsilon

    # ── Public API ──────────────────────────────────────────────────────────

    def execute(self, graph: SpatialEvidenceGraph) -> SpatialEvidenceGraph:
        """
        Populate the graph with COMPUTED edges for all entity pairs.
        Returns the same graph (mutated in place).
        """
        entities = graph.entities()
        n = len(entities)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                self._compute_pair(graph, entities[i], entities[j])
        return graph

    def compute_query(
        self,
        graph: SpatialEvidenceGraph,
        query_relation: str,
        entity_a: str,
        entity_b: str,
    ) -> Optional[Dict]:
        """
        Answer a specific spatial query given two entity IDs.

        Returns a dict with keys: relation, value, confidence.
        Returns None if the entities are not in the graph.
        """
        ei = graph.get_entity(entity_a)
        ej = graph.get_entity(entity_b)
        if ei is None or ej is None:
            return None

        rel = query_relation.lower()

        if rel in ("containment", "inside", "contains"):
            score = _mask_or_bbox_inside_score(ei, ej, self.epsilon)
            label = "inside" if score > self.threshold_inside else "outside"
            return {"relation": rel, "value": label, "score": score, "confidence": ei.confidence}

        if rel in ("overlap", "iou"):
            score = _overlap_score(ei, ej, self.epsilon)
            return {"relation": rel, "value": score, "confidence": ei.confidence}

        if rel in ("direction", "directional"):
            d = _directional_relation(ei, ej, self.direction_margin, self.direction_margin)
            return {"relation": rel, "value": d, "confidence": ei.confidence}

        if rel in ("distance", "proximity"):
            raw   = _boundary_distance(ei, ej)
            w_ref = self._reference_width(graph)
            norm  = _normalized_distance(raw, w_ref, self.epsilon)
            label = "near" if norm < self.threshold_near else "far"
            return {"relation": rel, "value": {"normalized": norm, "label": label},
                    "confidence": ei.confidence}

        if rel in ("comparison", "closer", "farther"):
            return self._compare_distances(graph, ei, entity_b)

        # [repro-fix] The original executor returned None for location,
        # laterality and counting queries — the majority of spatial questions
        # in SLAKE — so the verifier always saw C_geo = 0 for them.
        if rel in ("location", "laterality", "position", "where"):
            return self._locate(graph, ei, ej if entity_b != entity_a else None)

        if rel in ("counting", "count", "number"):
            # [repro-v3] count *distinct* regions: detections of the same
            # category from different tools / replanning steps that overlap
            # (IoU > 0.3) are merged before counting.
            same = [e for e in graph.find_by_category(ei.category) if e.bbox is not None]
            same.sort(key=lambda e: -e.confidence)
            clusters: List[EntityNode] = []
            for e in same:
                if all(_overlap_score(e, c, self.epsilon) <= 0.3 for c in clusters):
                    clusters.append(e)
            n_box = len(clusters)
            # [repro-v5] paired structures (kidneys, lungs, femoral heads) are
            # often grounded by ONE box; count connected components of the
            # union of their segmentation masks as well.
            n_cc = 0
            masks = [e.mask for e in same if e.mask is not None]
            if masks:
                from scipy.ndimage import label as _cc_label
                union = np.zeros_like(masks[0], dtype=bool)
                for m in masks:
                    if m.shape == union.shape:
                        union |= m > 0
                lab, n = _cc_label(union)
                if n:
                    sizes = np.bincount(lab.ravel())[1:]
                    n_cc = int((sizes >= 0.1 * sizes.max()).sum())
            count = max(n_box, n_cc)
            return {"relation": "counting", "value": {"count": count, "n_boxes": n_box,
                    "n_mask_components": n_cc,
                    "score": float(np.mean([e.confidence for e in clusters])) if clusters else 0.0},
                    "confidence": ei.confidence}

        if rel in ("size", "size_comparison", "larger", "smaller", "bigger"):
            return self._compare_size(ei, ej)

        return None

    # ── Size comparison (mask area, bbox area as fallback) ───────────────────

    @staticmethod
    def _area(e: EntityNode) -> float:
        if e.mask is not None:
            return float((e.mask > 0).sum())
        return float(e.area())

    def _compare_size(self, ei: EntityNode, ej: EntityNode) -> Optional[Dict]:
        """[repro-v3] Which of two entities is larger (Eq. 16 composition of
        localisation + area measurement + numerical comparison)."""
        ai, aj = self._area(ei), self._area(ej)
        if ai <= 0 or aj <= 0:
            return None
        larger, smaller = (ei.category, ej.category) if ai >= aj else (ej.category, ei.category)
        margin = abs(ai - aj) / max(ai, aj)
        return {"relation": "size_comparison",
                "value": {"larger": larger, "smaller": smaller,
                          f"area_{ei.category}": round(ai), f"area_{ej.category}": round(aj),
                          "score": float(np.clip(0.5 + margin, 0.0, 1.0))},
                "confidence": min(ei.confidence, ej.confidence)}

    # ── Anatomical location (image-frame and reference-frame) ───────────────

    def _side(self, v: float, labels: Tuple[str, str, str]) -> str:
        if v < 0.5 - self.direction_margin:
            return labels[0]
        if v > 0.5 + self.direction_margin:
            return labels[2]
        return labels[1]

    def _locate(
        self,
        graph: SpatialEvidenceGraph,
        ei: EntityNode,
        ref: Optional[EntityNode],
    ) -> Optional[Dict]:
        """
        Location of entity i expressed (a) in normalised image coordinates and
        (b) relative to a reference structure (e.g. which part of the lung).
        Geometric confidence = distance of the centroid from the decision
        boundary (normalised to [0, 1]).
        """
        if ei.bbox is None or ei.image_shape is None:
            return None
        H, W = ei.image_shape
        if ei.mask is not None and ei.mask.any():
            ys, xs = np.nonzero(ei.mask)
            cx, cy = xs.mean(), ys.mean()
        else:
            cx, cy = ei.centroid()
        x, y = cx / W, cy / H
        value = {
            "image_x": round(float(x), 3), "image_y": round(float(y), 3),
            "horizontal": self._side(x, ("image left", "center", "image right")),
            "vertical":   self._side(y, ("top", "middle", "bottom")),
        }
        margin = abs(x - 0.5) * 2.0
        # [repro-v3] anatomical location: the localized structure that contains
        # the target (Eq. 11 containment score), e.g. "abnormality inside liver".
        best, best_s = None, 0.0
        for other in graph.entities():
            if other.category == ei.category or other.bbox is None:
                continue
            s = _mask_or_bbox_inside_score(ei, other, self.epsilon)
            if s > best_s:
                best, best_s = other, s
        if best is not None and best_s >= 0.5:
            value["inside"] = best.category
            value["inside_score"] = round(float(best_s), 3)
        if ref is not None and ref.bbox is not None and ref.entity_id != ei.entity_id:
            rx1, ry1, rx2, ry2 = ref.bbox
            rx = (cx - rx1) / max(rx2 - rx1, 1e-6)
            ry = (cy - ry1) / max(ry2 - ry1, 1e-6)
            value[f"within_{ref.category}"] = {
                "horizontal": self._side(rx, ("left part", "central part", "right part")),
                "vertical":   self._side(ry, ("upper part", "middle part", "lower part")),
            }
        value["score"] = float(np.clip(0.5 + 0.5 * margin, 0.0, 1.0))
        return {"relation": "location", "value": value, "confidence": ei.confidence}

    # ── Internal helpers ────────────────────────────────────────────────────

    def _compute_pair(
        self,
        graph: SpatialEvidenceGraph,
        ei: EntityNode,
        ej: EntityNode,
    ):
        """Add COMPUTED edges for one (i, j) pair."""
        eps     = self.epsilon
        ref_w   = self._reference_width(graph)

        # --- Containment ---
        inside_score = _mask_or_bbox_inside_score(ei, ej, eps)
        graph.add_edge(SpatialEdge(
            edge_id       = str(uuid.uuid4()),
            source_id     = ei.entity_id,
            target_id     = ej.entity_id,
            relation_type = RelationType.CONTAINMENT,
            value         = {"score": inside_score,
                             "label": "inside" if inside_score > self.threshold_inside else "outside"},
            confidence    = min(ei.confidence, ej.confidence),
            evidence_type = EvidenceType.COMPUTED,
        ))

        # --- Overlap / IoU ---
        iou = _overlap_score(ei, ej, eps)
        graph.add_edge(SpatialEdge(
            edge_id       = str(uuid.uuid4()),
            source_id     = ei.entity_id,
            target_id     = ej.entity_id,
            relation_type = RelationType.OVERLAP,
            value         = iou,
            confidence    = min(ei.confidence, ej.confidence),
            evidence_type = EvidenceType.COMPUTED,
        ))

        # --- Directional ---
        dirs = _directional_relation(ei, ej, self.direction_margin, self.direction_margin)
        graph.add_edge(SpatialEdge(
            edge_id       = str(uuid.uuid4()),
            source_id     = ei.entity_id,
            target_id     = ej.entity_id,
            relation_type = RelationType.DIRECTION,
            value         = {k: v.value for k, v in dirs.items()},
            confidence    = min(ei.confidence, ej.confidence),
            evidence_type = EvidenceType.COMPUTED,
        ))

        # --- Distance ---
        raw  = _boundary_distance(ei, ej)
        norm = _normalized_distance(raw, ref_w, eps)
        graph.add_edge(SpatialEdge(
            edge_id       = str(uuid.uuid4()),
            source_id     = ei.entity_id,
            target_id     = ej.entity_id,
            relation_type = RelationType.DISTANCE,
            value         = {"raw_pixels": raw, "normalized": norm,
                             "label": "near" if norm < self.threshold_near else "far"},
            confidence    = min(ei.confidence, ej.confidence),
            evidence_type = EvidenceType.COMPUTED,
        ))

    def _reference_width(self, graph: SpatialEvidenceGraph) -> float:
        """
        Use the widest entity bounding box as the anatomical reference width w_anat.
        Falls back to 1.0 if no bbox is available.
        """
        widths = []
        for e in graph.entities():
            if e.bbox is not None:
                widths.append(e.bbox[2] - e.bbox[0])
        return max(widths) if widths else 1.0

    def _compare_distances(
        self,
        graph: SpatialEvidenceGraph,
        entity_a: EntityNode,
        ref_id: str,
    ) -> Optional[Dict]:
        """
        For comparison queries: which of several candidates is closer to ref?
        Returns the entity_id of the closer candidate and their distances.
        """
        ref = graph.get_entity(ref_id)
        if ref is None:
            return None
        ref_w = self._reference_width(graph)
        raw   = _boundary_distance(entity_a, ref)
        norm  = _normalized_distance(raw, ref_w, self.epsilon)
        return {"relation": "distance", "value": {"normalized": norm},
                "confidence": entity_a.confidence}
