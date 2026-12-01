"""
models/planner.py
=================
Question-Conditioned Planner  (Reasoning Plane — LLM)

Implements two roles described in the paper:

1. **Parser / Planner** (Eq. 3–4):
   Given (I, Q), extract:
       Z_Q = (ε_Q, R_Q, C_Q, Y_Q, D_Q)
   i.e. target entities, queried spatial relation, anatomical constraints,
   expected answer type, and required evidence.
   Then generate an executable spatial program Π = [a_1, …, a_K].

2. **Answer Generator** (Eq. 22):
   Given verified evidence E from the graph, produce a natural-language
   answer A = f_answer(Q, R, E, C; θ_LLM).

3. **Replanner** (Eq. 19):
   Update the plan Π_{t+1} = f_replan(Q, G_t, F_t, B_t) when the
   verifier detects insufficient or conflicting evidence.

The backbone is Qwen2.5-VL (or any causal VLM).
When `trainable=True`, LoRA adapters are applied for fine-tuning.

Paper reference: Section 3.2 — Question-Conditioned Tool Orchestration
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
from PIL import Image


# ---------------------------------------------------------------------------
# Spatial-program schema
# ---------------------------------------------------------------------------

SPATIAL_PROGRAM_SCHEMA = {
    "target_entities"    : ["entity_name"],
    "reference_entities" : ["entity_name"],
    "spatial_relation"   : "relation_type",
    "anatomical_constraints": ["constraint_string"],
    "answer_type"        : "CLOSED | OPEN | COMPARATIVE",
    "required_evidence"  : ["evidence_item"],
    "tool_calls"         : [
        {
            "tool"       : "tool_name",
            "query"      : "text_prompt_for_tool",
            "entity"     : "canonical_entity_name",
            "precondition": "optional_condition",
        }
    ],
}

# Canonical medical vocabulary mapping
SYNONYM_MAP: Dict[str, str] = {
    "opacity"             : "opacity",
    "abnormal shadow"     : "opacity",
    "pulmonary shadow"    : "opacity",
    "right lung"          : "right_lung",
    "left lung"           : "left_lung",
    "pleural boundary"    : "pleural_boundary",
    "pleural line"        : "pleural_boundary",
    "mediastinum"         : "mediastinum",
    "hilum"               : "hilum",
    "cardiomegaly"        : "cardiomegaly",
    "diaphragm"           : "diaphragm",
    "effusion"            : "pleural_effusion",
    "pleural effusion"    : "pleural_effusion",
    "pneumothorax"        : "pneumothorax",
    "consolidation"       : "consolidation",
    "nodule"              : "nodule",
    "mass"                : "mass",
    "carcinoma"           : "malignancy",
    "tumor"               : "malignancy",
    "fracture"            : "fracture",
    "liver"               : "liver",
    "spleen"              : "spleen",
    "kidney"              : "kidney",
    "aorta"               : "aorta",
    "heart"               : "heart",
    "trachea"             : "trachea",
}


def canonicalize_entity(name: str) -> str:
    """Map synonymous medical terms to a canonical form."""
    lower = name.lower().strip()
    return SYNONYM_MAP.get(lower, lower.replace(" ", "_"))


# ---------------------------------------------------------------------------
# Planner prompt templates
# ---------------------------------------------------------------------------

# [repro-fix] The original prompt only showed the abstract schema (with the
# placeholder "tool_name"), so the LLM never knew which tools exist and every
# tool call was skipped. The prompt now enumerates the tool set and the
# relation vocabulary understood by the DeterministicExecutor, with examples.
PARSE_PROMPT_TEMPLATE = """You are the planner of a tool-using medical VQA agent.
Convert the medical question about the image into an executable spatial program (JSON).

Available frozen perception tools (use these exact names):
- "anatomy_segmenter": segment a named organ / anatomical structure (e.g. "liver", "left lung", "heart"). Returns a mask and box.
- "abnormality_detector": localize a lesion or abnormal finding (e.g. "tumor", "nodule", "pneumonia", "effusion", "abnormality"). Returns boxes.
- "phrase_grounder": open-vocabulary localization of any other phrase. Returns boxes.
- "prompted_segmenter": refine an entity that was already localized into a precise mask (same "entity" name).
- "orientation_analyzer": report the image orientation / laterality convention (query "orientation").

"spatial_relation" must be exactly one of:
  "location"    - where is X / which side / which part / which lobe
  "laterality"  - is X on the left or right
  "direction"   - position of X relative to Y (above, below, left of, right of)
  "containment" - is X inside / within Y
  "overlap"     - does X overlap Y
  "proximity"   - is X near / adjacent to Y
  "comparison"  - which of X and Y is larger / closer
  "counting"    - how many X
  "none"        - the question needs no localization (modality, imaging plane, body part shown, organ system, whether a disease is present, colour, shape, organ function ...)
If spatial_relation is "none", "tool_calls" and "required_evidence" must be empty lists.

Output keys: "target_entities" (list), "reference_entities" (list), "spatial_relation" (string),
"anatomical_constraints" (list), "answer_type" ("CLOSED" for yes/no or two-option questions, otherwise "OPEN"),
"required_evidence" (list of entity names that must be localized), "tool_calls" (list of objects with "tool", "query", "entity").

Examples
Q: Where is the liver?
{{"target_entities": ["liver"], "reference_entities": [], "spatial_relation": "location", "anatomical_constraints": [], "answer_type": "OPEN", "required_evidence": ["liver"], "tool_calls": [{{"tool": "anatomy_segmenter", "query": "liver", "entity": "liver"}}]}}
Q: Which side of the lung is abnormal?
{{"target_entities": ["abnormality"], "reference_entities": ["lung"], "spatial_relation": "laterality", "anatomical_constraints": ["lung"], "answer_type": "OPEN", "required_evidence": ["abnormality"], "tool_calls": [{{"tool": "abnormality_detector", "query": "lung abnormality", "entity": "abnormality"}}, {{"tool": "anatomy_segmenter", "query": "lung", "entity": "lung"}}, {{"tool": "orientation_analyzer", "query": "orientation", "entity": "orientation"}}]}}
Q: Is the heart above the liver?
{{"target_entities": ["heart"], "reference_entities": ["liver"], "spatial_relation": "direction", "anatomical_constraints": [], "answer_type": "CLOSED", "required_evidence": ["heart", "liver"], "tool_calls": [{{"tool": "anatomy_segmenter", "query": "heart", "entity": "heart"}}, {{"tool": "anatomy_segmenter", "query": "liver", "entity": "liver"}}]}}
Q: How many kidneys are there in this image?
{{"target_entities": ["kidney"], "reference_entities": [], "spatial_relation": "counting", "anatomical_constraints": [], "answer_type": "OPEN", "required_evidence": ["kidney"], "tool_calls": [{{"tool": "phrase_grounder", "query": "kidney", "entity": "kidney"}}]}}
Q: Which is bigger in this image, kidney or liver?
{{"target_entities": ["kidney", "liver"], "reference_entities": [], "spatial_relation": "comparison", "anatomical_constraints": [], "answer_type": "CLOSED", "required_evidence": ["kidney", "liver"], "tool_calls": [{{"tool": "anatomy_segmenter", "query": "kidney", "entity": "kidney"}}, {{"tool": "anatomy_segmenter", "query": "liver", "entity": "liver"}}]}}
Q: Where is the abnormality located? (abdominal CT showing liver and spleen)
{{"target_entities": ["abnormality"], "reference_entities": [], "spatial_relation": "location", "anatomical_constraints": [], "answer_type": "OPEN", "required_evidence": ["abnormality"], "tool_calls": [{{"tool": "abnormality_detector", "query": "lesion", "entity": "abnormality"}}, {{"tool": "anatomy_segmenter", "query": "liver", "entity": "liver"}}, {{"tool": "anatomy_segmenter", "query": "spleen", "entity": "spleen"}}]}}
Q: What modality is used to take this image?
{{"target_entities": [], "reference_entities": [], "spatial_relation": "none", "anatomical_constraints": [], "answer_type": "OPEN", "required_evidence": [], "tool_calls": []}}

Q: {question}
Output ONLY the JSON object."""

# [repro-fix] The original prompt asked for a free-form "concise" answer and
# produced full sentences, which can never exact-match SLAKE references.
# The answer instruction now matches the standard Medical-VQA answer format.
ANSWER_PROMPT_TEMPLATE = """You are a medical imaging AI assistant. Spatial evidence was computed for this image by frozen perception tools and a deterministic geometry executor.
All positions are given in image coordinates, exactly as the image is displayed (image left / image right, top / bottom).

Verified evidence:
{evidence_summary}

Executor result for the queried relation: {reasoning_result}
Evidence confidence: {confidence:.2f}

Use the evidence for spatial aspects of the answer (side, position, containing organ, size, count); do not contradict it.
An entity that the tools could not localize is NOT evidence that it is absent; in that case rely on the image.
{exemplars}Question: {question}
Answer the question using a single word or phrase."""

DIRECT_PROMPT_TEMPLATE = """{exemplars}{question}
Answer the question using a single word or phrase."""


def parse_options(question: str) -> Optional[Tuple[str, List[str], int, int]]:
    """[repro-v8] Parse explicit answer options of a choice question, e.g.
    "Which plane is the image scanned, transverse plane or coronal plane?"
    -> ["transverse plane", "coronal plane"]. Returns (question, options,
    start, end) where [start:end] is the option span, or None."""
    q = question.strip()
    if not q.endswith("?"):
        return None
    body = q[:-1]
    for m in re.finditer(r",", body):
        tail = body[m.end():]
        if re.search(r"\bor\b", tail):
            opts = [o.strip() for o in re.split(r"\s*,\s*|\s+or\s+", tail) if o.strip()]
            if 2 <= len(opts) <= 4 and all(len(o.split()) <= 4 for o in opts) \
                    and not any(o.lower() in ("not", "no", "yes") for o in opts):
                return q, opts, m.end(), len(body)
            return None
    m = re.search(r"\b([\w-]+) or ([\w-]+)$", body)
    if m and not re.match(r"(?i)^(is|are|does|do|can)\b", body):
        return None
    if m and m.group(1).lower() not in ("not", "yes", "no") and m.group(2).lower() not in ("not", "yes", "no") \
            and re.match(r"(?i)^(is|are)\b.*\b(hyper|hypo|t1|t2|high|low)", body):
        return q, [m.group(1), m.group(2)], m.start(), m.end()
    return None


def _jsonable(x):
    try:
        import numpy as _np
    except ImportError:            # pragma: no cover
        _np = None
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if _np is not None and isinstance(x, _np.ndarray):
        return [round(float(v), 3) for v in x.ravel()[:16]]
    if _np is not None and isinstance(x, (_np.floating, _np.integer)):
        x = x.item()
    if isinstance(x, float):
        return round(x, 3)
    if hasattr(x, "value") and not isinstance(x, (str, int, float, bool)):
        return x.value
    return x


def format_reasoning_result(r) -> str:
    """[repro-v10] Canonical text form of the executor result, identical at
    training time (read back from JSON) and inference time (numpy values)."""
    if r is None:
        return "none (the queried entities could not be localized)"
    return json.dumps(_jsonable(r), ensure_ascii=False)


def clean_answer(text: str) -> str:
    """[repro-v2] Reduce a generated answer to the short-answer format: first
    line, no trailing period / quotes, no 'The answer is' preamble."""
    t = (text or "").strip().split("\n")[0].strip()
    t = re.sub(r"^(the\s+)?answer\s*(is|:)\s*", "", t, flags=re.I)
    t = re.sub(r"^a:\s*", "", t, flags=re.I)
    return t.strip().strip('"').strip("'").rstrip(".").strip()

REPLAN_PROMPT_TEMPLATE = """You are the planner of a tool-using medical VQA agent, replanning your perception strategy.
Available tools: "anatomy_segmenter", "abnormality_detector", "phrase_grounder", "prompted_segmenter", "orientation_analyzer".

Original question: {question}
Entities localized so far: {current_evidence}
Missing or conflicting evidence: {failures}
Remaining tool budget: {budget}

Propose new tool calls that resolve the missing evidence (e.g. a different tool, or a synonym / more specific anatomical term).
Each "query" must be a short noun phrase naming the structure or finding (1-4 words, e.g. "left lung", "nodule"), never an instruction sentence.
Output ONLY a JSON object of the form {{"tool_calls": [{{"tool": "...", "query": "...", "entity": "..."}}]}}"""


# ---------------------------------------------------------------------------
# Planner class
# ---------------------------------------------------------------------------

class MedSpacePlanner:
    """
    Question-conditioned planner and answer generator.

    Parameters
    ----------
    model_name_or_path : str
        HuggingFace model ID or local path (default: Qwen2.5-VL-7B-Instruct)
    device : str
    trainable : bool
        If True, apply LoRA adapters (peft must be installed).
    lora_config : dict | None
        LoRA hyperparameters (used when trainable=True).
    load_in_8bit / load_in_4bit : bool
        Quantisation flags.
    """

    def __init__(
        self,
        model_name_or_path: str  = "Qwen/Qwen2.5-VL-7B-Instruct",
        device: str              = "cuda",
        trainable: bool          = False,
        lora_config: Optional[Dict] = None,
        load_in_8bit: bool       = False,
        load_in_4bit: bool       = False,
        max_new_tokens: int      = 512,
        max_memory: Optional[Dict] = None,
    ):
        self.model_name     = model_name_or_path
        self.device         = device
        self.trainable      = trainable
        self.lora_config    = lora_config or {}
        self.load_in_8bit   = load_in_8bit
        self.load_in_4bit   = load_in_4bit
        self.max_new_tokens = max_new_tokens
        self.max_memory     = max_memory

        self._model     = None
        self._processor = None

    # ── Lazy loading ─────────────────────────────────────────────────────────

    def _ensure_loaded(self):
        if self._model is None:
            self._load_model()

    def _load_model(self):
        from transformers import AutoConfig, AutoProcessor, BitsAndBytesConfig

        # [repro-fix] The original code always used Qwen2VLForConditionalGeneration,
        # which is the Qwen2-VL class and cannot load Qwen2.5-VL (the backbone
        # used in the paper). Pick the class from the checkpoint's model_type.
        model_type = AutoConfig.from_pretrained(self.model_name).model_type
        if model_type == "qwen2_5_vl":
            from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls
        else:
            from transformers import Qwen2VLForConditionalGeneration as ModelCls

        quantization_config = None
        if self.load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
        elif self.load_in_8bit:
            quantization_config = BitsAndBytesConfig(load_in_8bit=True)

        print(f"[Planner] Loading {self.model_name} ...")
        model = ModelCls.from_pretrained(
            self.model_name,
            torch_dtype      = torch.bfloat16,
            device_map       = self.device if not (self.load_in_4bit or self.load_in_8bit) else "auto",
            quantization_config = quantization_config,
            # [repro-v6] large backbones (e.g. 32B) are sharded over GPUs
            **({"max_memory": self.max_memory} if self.max_memory else {}),
        )

        if self.trainable:
            self._apply_lora(model)
        else:
            # Freeze all parameters in training-free mode
            for p in model.parameters():
                p.requires_grad_(False)
            model.eval()

        # [repro-v9] optional LoRA answer adapter (trained on SLAKE train only)
        if getattr(self, "answer_adapter", None):
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, self.answer_adapter)
            model.eval()
            print(f"[Planner] answer adapter loaded: {self.answer_adapter}")
        self._processor = AutoProcessor.from_pretrained(self.model_name)
        self._model     = model
        print("[Planner] Model loaded.")

    def _apply_lora(self, model):
        """Apply LoRA adapters for parameter-efficient fine-tuning."""
        from peft import LoraConfig, get_peft_model, TaskType

        default_lora = {
            "r"             : 16,
            "lora_alpha"    : 32,
            "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
            "lora_dropout"  : 0.05,
            "bias"          : "none",
            "task_type"     : TaskType.CAUSAL_LM,
        }
        cfg = {**default_lora, **self.lora_config}
        lora_cfg = LoraConfig(**cfg)
        self._model = get_peft_model(model, lora_cfg)
        self._model.print_trainable_parameters()

    # ── Core inference ────────────────────────────────────────────────────────

    def _adapter_ctx(self, use_adapter: bool):
        """Context manager: disable the LoRA answer adapter for planning /
        replanning / grounding calls (base frozen model), keep it for answers."""
        import contextlib
        if getattr(self, "answer_adapter", None) and not use_adapter:
            return self._model.disable_adapter()
        return contextlib.nullcontext()

    def _call_model(self, messages: List[Dict], max_new_tokens: Optional[int] = None,
                    use_adapter: bool = False) -> str:
        """
        Run one VLM forward pass with the given chat messages.
        Returns the generated text string.
        """
        self._ensure_loaded()
        self.n_llm_calls = getattr(self, "n_llm_calls", 0) + 1
        from qwen_vl_utils import process_vision_info

        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(
            text   = [text],
            images = image_inputs,
            videos = video_inputs,
            padding = True,
            return_tensors = "pt",
        ).to(self._model.device)

        with torch.no_grad(), self._adapter_ctx(use_adapter):
            generated_ids = self._model.generate(
                **inputs,
                max_new_tokens = max_new_tokens or self.max_new_tokens,
                do_sample      = False,
            )

        # Strip the input tokens
        input_len = inputs["input_ids"].shape[1]
        out_ids   = generated_ids[0][input_len:]
        return self._processor.decode(out_ids, skip_special_tokens=True).strip()

    # ── Public API ────────────────────────────────────────────────────────────

    def parse_question(
        self,
        question: str,
        image: Optional[Image.Image] = None,
    ) -> Dict:
        """
        Parse a medical question into a structured spatial program Z_Q.

        Returns
        -------
        dict with keys:
          target_entities, reference_entities, spatial_relation,
          anatomical_constraints, answer_type, required_evidence, tool_calls
        """
        prompt = PARSE_PROMPT_TEMPLATE.format(question=question)

        if image is not None:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text",  "text" : prompt},
                    ],
                }
            ]
        else:
            messages = [{"role": "user", "content": prompt}]

        program_valid = True
        try:
            raw = self._call_model(messages, max_new_tokens=384)
            # Extract JSON from the response
            program = self._extract_json(raw)
            if not isinstance(program, dict):
                raise ValueError("planner output is not a JSON object")
        except Exception as e:
            print(f"[Planner.parse_question] Error: {e}")
            program = self._fallback_program(question)
            program_valid = False

        # Canonicalise entity names (program-level and tool-level, so that the
        # entity written into the graph matches the entity the executor queries)
        for key in ("target_entities", "reference_entities", "required_evidence"):
            vals = program.get(key, []) or []
            if isinstance(vals, str):
                vals = [vals]
            program[key] = [canonicalize_entity(str(e)) for e in vals]
        calls = program.get("tool_calls", []) or []
        program["tool_calls"] = [
            {**c, "entity": canonicalize_entity(str(c.get("entity") or c.get("query", "")))}
            for c in calls if isinstance(c, dict)
        ]
        program["spatial_relation"] = str(program.get("spatial_relation", "none")).lower().strip()
        program["_program_valid"] = program_valid

        return program

    # ── [repro-v8] order-debiased constrained choice ─────────────────────────

    def _option_logprob(self, prompt_text: str, image, option: str) -> float:
        """Mean token log-probability of `option` as the assistant reply."""
        import torch.nn.functional as F
        from qwen_vl_utils import process_vision_info
        content = ([{"type": "image", "image": image}] if image is not None else []) + \
                  [{"type": "text", "text": prompt_text}]
        msgs = [{"role": "user", "content": content}]
        prefix = self._processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        imgs, vids = process_vision_info(msgs)
        enc_p = self._processor(text=[prefix], images=imgs, videos=vids, return_tensors="pt")
        enc = self._processor(text=[prefix + option], images=imgs, videos=vids,
                              return_tensors="pt").to(self._model.device)
        n_p = enc_p["input_ids"].shape[1]
        with torch.no_grad(), self._adapter_ctx(True):
            logits = self._model(**enc).logits[0, :-1].float()
        tgt = enc["input_ids"][0, 1:]
        lp = F.log_softmax(logits, dim=-1).gather(1, tgt[:, None])[:, 0]
        lp = lp[n_p - 1:]
        return float(lp.mean()) if lp.numel() else -1e9

    def choose_option(self, question: str, image, exemplars: str = "") -> Optional[str]:
        """For explicit choice questions ("..., A or B?") score every option by
        its likelihood, averaged over the original and the reversed option
        order (removes the position bias observed in free generation)."""
        # multiple-choice format (PMC-VQA): "<question>\nChoices: (A) x (B) y (C) z (D) w"
        if "\nChoices:" in question:
            base, tail = question.split("\nChoices:", 1)
            opts = [o.strip() for o in re.findall(r"\([A-D]\)\s*(.*?)(?=\s*\([A-D]\)\s|$)", tail.strip())]
            if len(opts) >= 2:
                self._ensure_loaded()
                render_mc = lambda order: base + "\nChoices: " + " ".join(
                    f"({L}) {o}" for L, o in zip("ABCD", order))
                scores = {i: 0.0 for i in range(len(opts))}
                for order_idx in (list(range(len(opts))), list(reversed(range(len(opts))))):
                    prompt = DIRECT_PROMPT_TEMPLATE.format(
                        question=render_mc([opts[i] for i in order_idx]), exemplars=exemplars)
                    for i in range(len(opts)):
                        scores[i] += self._option_logprob(prompt, image, opts[i])
                self.n_llm_calls = getattr(self, "n_llm_calls", 0) + 1
                return opts[max(scores, key=scores.get)]
        parsed = parse_options(question)
        if parsed is None:
            return None
        self._ensure_loaded()
        q, opts, s, e = parsed
        body = q[:-1]
        def render(order):
            if len(order) == 2:
                span = f"{order[0]} or {order[1]}"
            else:
                span = ", ".join(order[:-1]) + f" or {order[-1]}"
            return body[:s] + (" " if body[s - 1:s] == "," else "") + span + body[e:] + "?"
        scores = {o: 0.0 for o in opts}
        for order in (opts, list(reversed(opts))):
            prompt = DIRECT_PROMPT_TEMPLATE.format(question=render(order), exemplars=exemplars)
            for o in opts:
                # score the option as written in the question, capitalised like the references
                scores[o] += self._option_logprob(prompt, image, o[:1].upper() + o[1:])
        self.n_llm_calls = getattr(self, "n_llm_calls", 0) + 1
        best = max(opts, key=lambda o: scores[o])
        return " ".join(w[:1].upper() + w[1:] for w in best.split())

    def direct_answer(self, question: str, image: Optional[Image.Image] = None,
                      exemplars: str = "") -> str:
        """Answer directly with the frozen VLM (no tools). Used for questions the
        planner routes as needing no spatial evidence."""
        if getattr(self, "skip_answers", False):      # evidence-extraction mode
            return ""
        if getattr(self, "constrained_choice", False):
            choice = self.choose_option(question, image, exemplars)
            if choice is not None:
                return choice
        prompt = DIRECT_PROMPT_TEMPLATE.format(question=question, exemplars=exemplars)
        content = ([{"type": "image", "image": image}] if image is not None else []) + \
                  [{"type": "text", "text": prompt}]
        return clean_answer(self._call_model([{"role": "user", "content": content}], max_new_tokens=32,
                                             use_adapter=True))

    def generate_answer(
        self,
        question: str,
        reasoning_result: Any,
        evidence_summary: str,
        confidence: float,
        image: Optional[Image.Image] = None,
        exemplars: str = "",
    ) -> str:
        """
        Generate a natural-language answer from verified evidence.
        Corresponds to Eq. (22): A = f_answer(Q, R, E, C; θ_LLM)
        """
        if getattr(self, "skip_answers", False):      # evidence-extraction mode
            return ""
        prompt = ANSWER_PROMPT_TEMPLATE.format(
            question          = question,
            reasoning_result  = format_reasoning_result(reasoning_result),
            evidence_summary  = evidence_summary,
            confidence        = confidence,
            exemplars         = exemplars,
        )

        if image is not None:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text",  "text" : prompt},
                    ],
                }
            ]
        else:
            messages = [{"role": "user", "content": prompt}]

        return clean_answer(self._call_model(messages, max_new_tokens=32, use_adapter=True))

    def replan(
        self,
        question: str,
        current_evidence: Dict,
        failures: List[str],
        budget: int,
        image: Optional[Image.Image] = None,
    ) -> Dict:
        """
        Generate an updated tool-call plan when evidence is insufficient.
        Corresponds to Eq. (19): Π_{t+1} = f_replan(Q, G_t, F_t, B_t)
        """
        # Only pass the entity list (the full edge list can be thousands of tokens)
        ents = [
            {"entity": e["category"], "tool": e["source_tool"],
             "conf": round(float(e["confidence"]), 2)}
            for e in current_evidence.get("entities", [])
        ]
        prompt = REPLAN_PROMPT_TEMPLATE.format(
            question         = question,
            current_evidence = json.dumps(ents),
            failures         = "; ".join(failures)[:1000],
            budget           = budget,
        )

        if image is not None:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text",  "text" : prompt},
                    ],
                }
            ]
        else:
            messages = [{"role": "user", "content": prompt}]

        try:
            raw     = self._call_model(messages, max_new_tokens=256)
            updated = self._extract_json(raw)
        except Exception:
            updated = {"tool_calls": []}
        calls = updated.get("tool_calls", []) if isinstance(updated, dict) else []
        updated = {"tool_calls": [
            {**c, "entity": canonicalize_entity(str(c.get("entity") or c.get("query", "")))}
            for c in (calls or []) if isinstance(c, dict)
        ]}
        return updated

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_json(text: str) -> Dict:
        """Extract the first JSON object from a free-form text string."""
        # Try to find a JSON block
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group())
        return json.loads(text)

    @staticmethod
    def _fallback_program(question: str) -> Dict:
        """Minimal fallback program when parsing fails."""
        return {
            "target_entities"       : ["unknown"],
            "reference_entities"    : [],
            "spatial_relation"      : "unknown",
            "anatomical_constraints": [],
            "answer_type"           : "OPEN",
            "required_evidence"     : ["localization"],
            "tool_calls"            : [
                {
                    "tool"  : "phrase_grounder",
                    "query" : question,
                    "entity": "unknown",
                }
            ],
        }

    # ── Training utilities ────────────────────────────────────────────────────

    def save_pretrained(self, output_dir: str):
        """Save LoRA adapters (or full model if not LoRA) to disk."""
        self._ensure_loaded()
        self._model.save_pretrained(output_dir)
        self._processor.save_pretrained(output_dir)
        print(f"[Planner] Model saved to {output_dir}")

    def load_lora_weights(self, lora_path: str):
        """Load previously saved LoRA weights."""
        self._ensure_loaded()
        from peft import PeftModel
        self._model = PeftModel.from_pretrained(self._model, lora_path)
        print(f"[Planner] LoRA weights loaded from {lora_path}")

    def train_mode(self):
        if self._model is not None:
            self._model.train()

    def eval_mode(self):
        if self._model is not None:
            self._model.eval()
