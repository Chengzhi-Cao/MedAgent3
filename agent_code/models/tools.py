"""
models/tools.py
===============
Frozen Perception Tool Wrappers

Each tool wraps an external frozen model and returns a standardised
observation:  o_t = (category, bbox, mask, confidence, source_tool)   (Eq. 6)

Tools implemented:
  - AnatomySegmenter     : text -> box (GroundingDINO) -> mask (MedSAM, box prompt)
  - AbnormalityDetector  : detect/localise lesions (GroundingDINO)
  - PhraseGrounder       : open-vocabulary region grounding (GroundingDINO)
  - PromptedSegmenter    : SAM with bbox prompt for precise masks
  - OrientationAnalyzer  : determine image laterality / view (AP / PA / lateral)

All tools accept  (PIL.Image, text_prompt, **kwargs)  and return a list of
EntityNode objects ready to be inserted into the SpatialEvidenceGraph.

[repro-fix] The original wrappers could never load real weights:
  * SAM was given a HuggingFace repo id ("facebook/sam-vit-huge") as a local
    checkpoint *file* for the `segment_anything` package;
  * GroundingDINO was called with `model_config_path=None`;
  * the AnatomySegmenter without a box prompt returned an all-zero mask.
Every failure silently fell back to a *dummy* fixed box covering the image
centre, so the whole agent ran on fake evidence. This version uses the
native `transformers` implementations of GroundingDINO and SAM / MedSAM, and
raises instead of silently returning dummy evidence.

Paper reference: Section 3.2 — Dynamic Tool Orchestration
"""

from __future__ import annotations

import abc
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .spatial_graph import EntityNode


# ---------------------------------------------------------------------------
# Shared model cache (several tools share the same frozen weights)
# ---------------------------------------------------------------------------

_MODEL_CACHE: Dict[Tuple[str, str, str], Any] = {}

# [repro-v5] A single anatomical structure / lesion never covers most of the
# image; such boxes (frequent "whole-frame" VLM / GroundingDINO outputs) are
# rejected as malformed observations (Sec. 3.2: invalid outputs are rejected).
MAX_REGION_FRAC = 0.75


def _load_grounding_dino(model_path: str, device: str):
    key = ("gdino", model_path, device)
    if key not in _MODEL_CACHE:
        import torch
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        proc  = AutoProcessor.from_pretrained(model_path)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(model_path).to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        _MODEL_CACHE[key] = (proc, model)
        print(f"[tools] GroundingDINO loaded from {model_path}")
    return _MODEL_CACHE[key]


def _load_sam(model_path: str, device: str):
    key = ("sam", model_path, device)
    if key not in _MODEL_CACHE:
        from transformers import SamModel, SamProcessor
        proc  = SamProcessor.from_pretrained(model_path)
        model = SamModel.from_pretrained(model_path).to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        _MODEL_CACHE[key] = (proc, model)
        print(f"[tools] SAM loaded from {model_path}")
    return _MODEL_CACHE[key]


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / (ua + 1e-6))


def grounding_dino_detect(
    image: Image.Image,
    prompt: str,
    model_path: str,
    device: str,
    box_threshold: float,
    text_threshold: float,
    max_dets: int = 3,
) -> List[Tuple[np.ndarray, float, str]]:
    """Run GroundingDINO; return [(xyxy pixel box, score, phrase)] after NMS,
    sorted by score (desc)."""
    import torch
    proc, model = _load_grounding_dino(model_path, device)
    text = prompt.lower().strip().rstrip(".") + "."
    inputs = proc(images=image, text=text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    W, H = image.size
    res = proc.post_process_grounded_object_detection(
        outputs, inputs.input_ids,
        box_threshold=box_threshold, text_threshold=text_threshold,
        target_sizes=[(H, W)],
    )[0]
    dets = []
    labels = res.get("text_labels", res.get("labels", []))
    for box, score, lab in zip(res["boxes"].cpu().numpy(), res["scores"].cpu().numpy(), labels):
        box = box.astype(np.float32)
        box[[0, 2]] = np.clip(box[[0, 2]], 0, W - 1)
        box[[1, 3]] = np.clip(box[[1, 3]], 0, H - 1)
        # Discard degenerate boxes and "whole-image" boxes (GroundingDINO
        # often returns the full frame for unrecognised medical terms).
        area_frac = (box[2] - box[0]) * (box[3] - box[1]) / float(W * H)
        if box[2] <= box[0] or box[3] <= box[1] or area_frac > MAX_REGION_FRAC:
            continue
        dets.append((box, float(score), str(lab)))
    dets.sort(key=lambda d: -d[1])
    kept: List[Tuple[np.ndarray, float, str]] = []
    for d in dets:
        if all(_box_iou(d[0], k[0]) < 0.5 for k in kept):
            kept.append(d)
        if len(kept) >= max_dets:
            break
    return kept


def sam_segment_box(
    image: Image.Image,
    box: np.ndarray,
    model_path: str,
    device: str,
) -> Tuple[np.ndarray, float]:
    """Box-prompted SAM / MedSAM. Returns (H x W uint8 mask, predicted IoU score)."""
    import torch
    proc, model = _load_sam(model_path, device)
    inputs = proc(image, input_boxes=[[box.tolist()]], return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**inputs, multimask_output=False)
    masks = proc.image_processor.post_process_masks(
        out.pred_masks.cpu(), inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
    )[0]                                   # (1, 1, H, W) bool
    mask  = masks[0, 0].numpy().astype(np.uint8)
    score = float(out.iou_scores.reshape(-1)[0].item())   # predicted mask IoU
    return mask, float(np.clip(score, 0.0, 1.0))


# ---------------------------------------------------------------------------
# VLM grounding (frozen Qwen2.5-VL, shared with the planner)
# ---------------------------------------------------------------------------

# [repro-v2] GroundingDINO (trained on natural images) rarely fires on CT / MRI
# / X-ray terms ("liver", "nodule", "atelectasis"). Qwen2.5-VL has native box
# grounding; it is used here as an additional *frozen* grounding model. It
# re-uses the planner's weights, so it costs no extra GPU memory. The planner
# object is injected by build_agent via set_vlm().
_VLM = {"planner": None}


def set_vlm(planner) -> None:
    _VLM["planner"] = planner


VLM_GROUND_PROMPT = (
    'Locate every "{query}" in this medical image. Output the bounding boxes in JSON '
    'format: [{{"bbox_2d": [x1, y1, x2, y2], "label": "{query}"}}]. '
    'If "{query}" is not visible in the image, output [].'
)


def vlm_ground(image: Image.Image, query: str, max_dets: int = 3) -> List[Tuple[np.ndarray, float, str]]:
    """Ground `query` with the frozen Qwen2.5-VL. Returns [(xyxy box, score, label)]."""
    import json as _json
    import re as _re
    planner = _VLM["planner"]
    if planner is None:
        raise RuntimeError("VLM grounder used before set_vlm()")
    from qwen_vl_utils import smart_resize
    W, H = image.size
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": VLM_GROUND_PROMPT.format(query=query.replace("_", " "))},
    ]}]
    raw = planner._call_model(msgs, max_new_tokens=160)
    # Qwen2.5-VL predicts absolute coordinates on the resized input image
    rh, rw = smart_resize(H, W, factor=28, min_pixels=4 * 28 * 28, max_pixels=16384 * 28 * 28)
    sx, sy = W / rw, H / rh
    m = _re.search(r"\[.*\]", raw, _re.DOTALL)
    try:
        items = _json.loads(m.group()) if m else []
    except Exception:
        items = [{"bbox_2d": [float(v) for v in b]} for b in
                 _re.findall(r"\[\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*\]", raw)]
    dets = []
    for it in items if isinstance(items, list) else []:
        b = it.get("bbox_2d") if isinstance(it, dict) else None
        if not b or len(b) != 4:
            continue
        box = np.array([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], dtype=np.float32)
        box[[0, 2]] = np.clip(box[[0, 2]], 0, W - 1)
        box[[1, 3]] = np.clip(box[[1, 3]], 0, H - 1)
        area_frac = (box[2] - box[0]) * (box[3] - box[1]) / float(W * H)
        if box[2] <= box[0] or box[3] <= box[1] or area_frac > MAX_REGION_FRAC:
            continue
        # The VLM gives no calibrated score; a fixed prior confidence is used and
        # cross-tool agreement / mask quality are handled by the verifier.
        dets.append((box, 0.6, str(it.get("label", query))))
    kept = []
    for d in dets:
        if all(_box_iou(d[0], k[0]) < 0.5 for k in kept):
            kept.append(d)
    return kept[:max_dets]


def propose_boxes(image, query, source, gdino_path, device, box_thr, text_thr, max_dets):
    """Box proposals from the configured grounding source: 'vlm', 'gdino', or
    'vlm+gdino' (VLM first, GroundingDINO as fallback when the VLM finds nothing)."""
    dets: List[Tuple[np.ndarray, float, str]] = []
    if source in ("vlm", "vlm+gdino") and _VLM["planner"] is not None:
        dets = vlm_ground(image, query, max_dets)
    if not dets and source in ("gdino", "vlm+gdino"):
        dets = grounding_dino_detect(image, query, gdino_path, device, box_thr, text_thr, max_dets)
    return dets


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class PerceptionTool(abc.ABC):
    """Abstract base for all frozen perception tools."""

    name: str = "base_tool"

    def __init__(self, model_path: str, device: str = "cuda", **kwargs):
        self.model_path = model_path
        self.device     = device
        self._model     = None          # lazy-loaded

    def _ensure_loaded(self):
        if self._model is None:
            self._load_model()

    @abc.abstractmethod
    def _load_model(self):
        """Load the underlying model weights."""

    @abc.abstractmethod
    def run(self, image: Image.Image, prompt: str, **kwargs) -> List[EntityNode]:
        """Run the tool and return a list of EntityNode observations."""

    def _make_node(
        self,
        category: str,
        bbox: Optional[np.ndarray],
        mask: Optional[np.ndarray],
        confidence: float,
        image_shape: Optional[Tuple[int, int]] = None,
    ) -> EntityNode:
        return EntityNode(
            entity_id   = f"{self.name}_{uuid.uuid4().hex[:8]}",
            category    = category,
            bbox        = bbox,
            mask        = mask,
            norm_coords = None,     # filled after anatomical normalisation
            confidence  = confidence,
            source_tool = self.name,
            image_shape = (mask.shape[0], mask.shape[1]) if mask is not None else image_shape,
        )


# ---------------------------------------------------------------------------
# Phrase Grounder / Abnormality Detector  (GroundingDINO)
# ---------------------------------------------------------------------------

class PhraseGrounder(PerceptionTool):
    """
    Open-vocabulary phrase grounding (GroundingDINO, frozen).
    model_path: HF repo id or local directory of a transformers GroundingDINO checkpoint.
    """

    name = "phrase_grounder"

    def __init__(
        self,
        model_path: str  = "IDEA-Research/grounding-dino-base",
        device: str      = "cuda",
        box_threshold: float  = 0.30,
        text_threshold: float = 0.25,
        max_detections: int   = 3,
        box_source: str       = "gdino",
    ):
        super().__init__(model_path, device)
        self.box_threshold  = box_threshold
        self.text_threshold = text_threshold
        self.max_detections = max_detections
        self.box_source     = box_source

    def _load_model(self):
        _load_grounding_dino(self.model_path, self.device)
        self._model = "loaded"

    def run(self, image: Image.Image, prompt: str, **kwargs) -> List[EntityNode]:
        self._ensure_loaded()
        image = image.convert("RGB")
        W, H = image.size
        dets = propose_boxes(
            image, prompt, self.box_source, self.model_path, self.device,
            self.box_threshold, self.text_threshold, self.max_detections,
        )
        return [
            self._make_node(prompt, box, None, score, image_shape=(H, W))
            for box, score, _ in dets
        ]


class AbnormalityDetector(PhraseGrounder):
    """Lesion / abnormality localisation — GroundingDINO with lesion prompts."""
    name = "abnormality_detector"


# ---------------------------------------------------------------------------
# Anatomy Segmenter  (GroundingDINO box -> MedSAM mask)
# ---------------------------------------------------------------------------

class AnatomySegmenter(PerceptionTool):
    """
    Segments a named anatomical structure.  SAM-family models need a spatial
    prompt, so the text query is first grounded to a box (GroundingDINO) and
    the box is then segmented with MedSAM (box-prompted medical SAM).
    """

    name = "anatomy_segmenter"

    def __init__(
        self,
        model_path: str = "wanglab/medsam-vit-base",
        device: str = "cuda",
        confidence_threshold: float = 0.5,
        grounder_path: str = "IDEA-Research/grounding-dino-base",
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
        max_detections: int = 2,
        box_source: str = "gdino",
    ):
        super().__init__(model_path, device)
        self.confidence_threshold = confidence_threshold
        self.grounder_path  = grounder_path
        self.box_threshold  = box_threshold
        self.text_threshold = text_threshold
        self.max_detections = max_detections
        self.box_source     = box_source

    def _load_model(self):
        _load_grounding_dino(self.grounder_path, self.device)
        _load_sam(self.model_path, self.device)
        self._model = "loaded"

    def run(
        self,
        image: Image.Image,
        prompt: str,
        bbox_prompt: Optional[np.ndarray] = None,
        **kwargs,
    ) -> List[EntityNode]:
        self._ensure_loaded()
        image = image.convert("RGB")
        if bbox_prompt is not None:
            boxes = [(np.asarray(bbox_prompt, dtype=np.float32), 1.0)]
        else:
            boxes = [(b, s) for b, s, _ in propose_boxes(
                image, prompt, self.box_source, self.grounder_path, self.device,
                self.box_threshold, self.text_threshold, self.max_detections)]

        results = []
        for box, det_score in boxes:
            mask, seg_score = sam_segment_box(image, box, self.model_path, self.device)
            ys, xs = np.where(mask > 0)
            if len(xs) == 0:
                continue
            conf = float(det_score * seg_score) if bbox_prompt is None else seg_score
            # MedSAM's IoU head is uncalibrated; the threshold is applied to the
            # mask quality only.
            if seg_score < self.confidence_threshold * 0.5:
                continue
            if len(xs) > MAX_REGION_FRAC * mask.size:
                continue
            mbox = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)
            results.append(self._make_node(prompt, mbox, mask, conf))
        return results


# ---------------------------------------------------------------------------
# Prompted Segmenter  (SAM with bbox prompt)
# ---------------------------------------------------------------------------

class PromptedSegmenter(PerceptionTool):
    """
    Takes a bounding box (from a detector) and returns a precise mask using
    SAM's box-prompt mode. If no box is passed, the query is grounded first.
    """

    name = "prompted_segmenter"

    def __init__(
        self,
        model_path: str = "facebook/sam-vit-huge",
        device: str     = "cuda",
        grounder_path: str = "IDEA-Research/grounding-dino-base",
        box_source: str = "gdino",
    ):
        super().__init__(model_path, device)
        self.grounder_path = grounder_path
        self.box_source    = box_source

    def _load_model(self):
        self._segmenter = AnatomySegmenter(
            self.model_path, self.device, grounder_path=self.grounder_path,
            max_detections=1, box_source=self.box_source,
        )
        self._segmenter._load_model()
        self._model = self._segmenter

    def run(
        self,
        image: Image.Image,
        prompt: str,
        bbox_prompt: Optional[np.ndarray] = None,
        **kwargs,
    ) -> List[EntityNode]:
        self._ensure_loaded()
        nodes = self._segmenter.run(image, prompt, bbox_prompt=bbox_prompt)
        for n in nodes:
            n.source_tool = self.name
            n.entity_id   = f"{self.name}_{uuid.uuid4().hex[:8]}"
        return nodes


# ---------------------------------------------------------------------------
# Orientation Analyzer
# ---------------------------------------------------------------------------

class OrientationAnalyzer(PerceptionTool):
    """
    Determines image laterality (left/right) and view (AP/PA/lateral/other)
    from DICOM metadata when available.  For non-DICOM images (e.g. SLAKE
    JPEGs) the view is UNKNOWN and positions are reported in display
    (image) coordinates.
    """

    name = "orientation_analyzer"

    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(model_path="heuristic", device=device)

    def _load_model(self):
        self._model = "heuristic"

    def run(
        self,
        image: Image.Image,
        prompt: str = "",
        dicom_metadata: Optional[Dict] = None,
        **kwargs,
    ) -> List[EntityNode]:
        self._ensure_loaded()
        view = "UNKNOWN"
        if dicom_metadata is not None:
            view_field = dicom_metadata.get("PatientPosition",
                         dicom_metadata.get("ViewPosition", ""))
            if view_field:
                vf = view_field.upper()
                if "AP" in vf:
                    view = "AP"
                elif "PA" in vf:
                    view = "PA"
                elif "LAT" in vf:
                    view = "LATERAL"

        W, H = image.size
        return [EntityNode(
            entity_id   = f"orientation_{uuid.uuid4().hex[:8]}",
            category    = f"image_orientation:{view}",
            bbox        = None,
            mask        = None,
            norm_coords = None,
            confidence  = 0.9 if view != "UNKNOWN" else 0.5,
            source_tool = self.name,
            image_shape = (H, W),
        )]


# ---------------------------------------------------------------------------
# Tool registry & factory
# ---------------------------------------------------------------------------

TOOL_REGISTRY: Dict[str, type] = {
    "anatomy_segmenter"   : AnatomySegmenter,
    "abnormality_detector": AbnormalityDetector,
    "phrase_grounder"     : PhraseGrounder,
    "prompted_segmenter"  : PromptedSegmenter,
    "orientation_analyzer": OrientationAnalyzer,
}


def build_tools(tool_configs: Dict[str, Dict]) -> Dict[str, PerceptionTool]:
    """
    Instantiate all enabled tools from a config dict:
        {tool_name: {enabled, model_path, device, ...}}
    """
    tools = {}
    for name, cfg in tool_configs.items():
        if not cfg.get("enabled", True):
            continue
        cls = TOOL_REGISTRY.get(name)
        if cls is None:
            print(f"[build_tools] Unknown tool '{name}', skipping.")
            continue
        init_kwargs = {k: v for k, v in cfg.items() if k != "enabled"}
        tools[name] = cls(**init_kwargs)
    return tools
