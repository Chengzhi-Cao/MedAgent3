"""
models/spatial_graph.py
=======================
Spatial Evidence Graph  G = (V, E)

Each NODE v_i represents a localized anatomical entity:
    v_i = (category, bbox, mask, normalized_coords, confidence, source_tool)

Each EDGE e_ij represents a spatial relationship between two entities:
    e_ij = (v_i, relation_type, v_j, value, confidence, source)

Relations are either:
  - OBSERVED   : directly returned by a perception tool
  - COMPUTED   : derived by the DeterministicExecutor
  - HYPOTHETICAL: proposed by the LLM planner but not yet verified

Paper references: Equations (7)–(10), Section 3.3
"""

from __future__ import annotations

import enum
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class RelationType(str, enum.Enum):
    """Spatial relation types supported by the executor."""
    CONTAINMENT  = "containment"   # inside / contains
    OVERLAP      = "overlap"       # IoU-based
    DIRECTION    = "direction"     # left-of / right-of / above / below / aligned
    DISTANCE     = "distance"      # normalized boundary distance
    COMPARISON   = "comparison"    # closer / farther (comparative)
    COUNTING     = "counting"      # count of entities matching criteria


class EvidenceType(str, enum.Enum):
    OBSERVED     = "observed"
    COMPUTED     = "computed"
    HYPOTHETICAL = "hypothetical"


class DirectionLabel(str, enum.Enum):
    LEFT_OF  = "left_of"
    RIGHT_OF = "right_of"
    ABOVE    = "above"
    BELOW    = "below"
    ALIGNED  = "aligned"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class EntityNode:
    """
    A node in the spatial evidence graph.

    Corresponds to Eq. (8):  v_i = (c_i, b_i, m_i, z_i, p_i, s_i)
    """
    entity_id   : str                    # unique node id
    category    : str                    # canonical entity category (normalized)
    bbox        : Optional[np.ndarray]   # [x1, y1, x2, y2]  pixel coordinates
    mask        : Optional[np.ndarray]   # H×W binary mask (uint8)
    # Normalized anatomical coordinates (Eq. 9)
    norm_coords : Optional[np.ndarray]   # [x_anat, y_anat]
    confidence  : float = 1.0
    source_tool : str   = "unknown"
    # Raw image shape for de-normalization
    image_shape : Optional[Tuple[int, int]] = None  # (H, W)

    def centroid(self) -> Optional[np.ndarray]:
        """Return centroid of the bounding box in pixel coordinates."""
        if self.bbox is None:
            return None
        x1, y1, x2, y2 = self.bbox
        return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])

    def area(self) -> float:
        """Bounding-box area in pixels²."""
        if self.bbox is None:
            return 0.0
        x1, y1, x2, y2 = self.bbox
        return max(0.0, (x2 - x1) * (y2 - y1))


@dataclass
class SpatialEdge:
    """
    An edge in the spatial evidence graph.

    Corresponds to Eq. (10):  e_ij = (v_i, r_ij, v_j, u_ij, p_ij, s_ij)
    """
    edge_id       : str
    source_id     : str             # entity_id of v_i
    target_id     : str             # entity_id of v_j
    relation_type : RelationType
    value         : Any             # scalar, label string, or dict
    confidence    : float = 1.0
    evidence_type : EvidenceType = EvidenceType.COMPUTED
    source_tool   : str = "executor"


# ---------------------------------------------------------------------------
# Spatial Evidence Graph
# ---------------------------------------------------------------------------

class SpatialEvidenceGraph:
    """
    Container for all spatial entities and their relationships.

    Usage::

        g = SpatialEvidenceGraph()

        # Add a detected lung node
        g.add_entity(EntityNode(
            entity_id="lung_right",
            category="right_lung",
            bbox=np.array([50, 60, 300, 400]),
            mask=mask_array,
            norm_coords=np.array([0.3, 0.5]),
            confidence=0.92,
            source_tool="anatomy_segmenter",
        ))

        # Add a computed distance edge
        g.add_edge(SpatialEdge(
            edge_id="e1",
            source_id="opacity_1",
            target_id="pleural_boundary",
            relation_type=RelationType.DISTANCE,
            value=0.08,
            confidence=0.95,
            evidence_type=EvidenceType.COMPUTED,
        ))
    """

    def __init__(self):
        self._entities: Dict[str, EntityNode] = {}
        self._edges:    Dict[str, SpatialEdge] = {}
        # Keep insertion order for reproducibility
        self._entity_order: List[str] = []
        self._edge_order:   List[str] = []

    # ── Entity API ──────────────────────────────────────────────────────────

    def add_entity(self, node: EntityNode) -> str:
        """Add or overwrite an entity node. Returns entity_id."""
        if node.entity_id not in self._entities:
            self._entity_order.append(node.entity_id)
        self._entities[node.entity_id] = node
        return node.entity_id

    def get_entity(self, entity_id: str) -> Optional[EntityNode]:
        return self._entities.get(entity_id)

    def entities(self) -> List[EntityNode]:
        return [self._entities[k] for k in self._entity_order if k in self._entities]

    def find_by_category(self, category: str) -> List[EntityNode]:
        """Return all entities whose category matches (case-insensitive)."""
        cat = category.lower()
        return [e for e in self.entities() if e.category.lower() == cat]

    # ── Edge API ────────────────────────────────────────────────────────────

    def add_edge(self, edge: SpatialEdge) -> str:
        if edge.edge_id not in self._edges:
            self._edge_order.append(edge.edge_id)
        self._edges[edge.edge_id] = edge
        return edge.edge_id

    def get_edge(self, edge_id: str) -> Optional[SpatialEdge]:
        return self._edges.get(edge_id)

    def edges(self) -> List[SpatialEdge]:
        return [self._edges[k] for k in self._edge_order if k in self._edges]

    def find_edges(
        self,
        source_id: Optional[str] = None,
        target_id: Optional[str] = None,
        relation_type: Optional[RelationType] = None,
    ) -> List[SpatialEdge]:
        result = []
        for e in self.edges():
            if source_id is not None and e.source_id != source_id:
                continue
            if target_id is not None and e.target_id != target_id:
                continue
            if relation_type is not None and e.relation_type != relation_type:
                continue
            result.append(e)
        return result

    # ── Utility ─────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._entities)

    def summary(self) -> str:
        return (f"SpatialEvidenceGraph("
                f"{len(self._entities)} entities, "
                f"{len(self._edges)} edges)")

    def to_dict(self) -> dict:
        """Serialise to a JSON-compatible dict."""
        return {
            "entities": [
                {
                    "entity_id"   : e.entity_id,
                    "category"    : e.category,
                    "bbox"        : e.bbox.tolist() if e.bbox is not None else None,
                    "norm_coords" : e.norm_coords.tolist() if e.norm_coords is not None else None,
                    "confidence"  : e.confidence,
                    "source_tool" : e.source_tool,
                }
                for e in self.entities()
            ],
            "edges": [
                {
                    "edge_id"      : ed.edge_id,
                    "source_id"    : ed.source_id,
                    "target_id"    : ed.target_id,
                    "relation_type": ed.relation_type.value,
                    "value"        : ed.value if not isinstance(ed.value, np.ndarray)
                                     else ed.value.tolist(),
                    "confidence"   : ed.confidence,
                    "evidence_type": ed.evidence_type.value,
                    "source_tool"  : ed.source_tool,
                }
                for ed in self.edges()
            ],
        }

    def to_networkx(self):
        """Convert to a NetworkX DiGraph (requires networkx)."""
        if not HAS_NETWORKX:
            raise ImportError("networkx is not installed. Run: pip install networkx")
        G = nx.DiGraph()
        for e in self.entities():
            G.add_node(e.entity_id, **{
                "category"  : e.category,
                "confidence": e.confidence,
                "source"    : e.source_tool,
            })
        for ed in self.edges():
            G.add_edge(ed.source_id, ed.target_id, **{
                "relation"  : ed.relation_type.value,
                "value"     : ed.value,
                "confidence": ed.confidence,
                "evidence"  : ed.evidence_type.value,
            })
        return G


# ---------------------------------------------------------------------------
# Coordinate normalisation helpers (Eq. 9)
# ---------------------------------------------------------------------------

def normalize_anatomical_coords(
    bbox: np.ndarray,
    apex_y: float,
    diaphragm_y: float,
    image_width: float,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """
    Normalise raw bounding-box centre to anatomical coordinates.

    For chest radiographs:
        y_anat = (y - y_apex) / (y_diaphragm - y_apex + ε)
        x_anat = (x - 0) / (image_width + ε)   (simple normalisation)

    Args:
        bbox        : [x1, y1, x2, y2] pixel coordinates
        apex_y      : y-coordinate of lung apex (pixels)
        diaphragm_y : y-coordinate of diaphragm (pixels)
        image_width : image width in pixels
        epsilon     : numerical stability

    Returns:
        norm_coords : [x_anat, y_anat]
    """
    x_centre = (bbox[0] + bbox[2]) / 2.0
    y_centre = (bbox[1] + bbox[3]) / 2.0

    x_anat = x_centre / (image_width + epsilon)
    y_anat = (y_centre - apex_y) / (diaphragm_y - apex_y + epsilon)

    return np.array([x_anat, y_anat], dtype=np.float32)
