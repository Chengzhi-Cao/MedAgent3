"""
models/agent.py
===============
MedSpaceAgent — Main Agent Loop

Implements the full pipeline described in the paper:

    (I, Q)  →P→  Π  →T→  O  →G→  G  →R→  R  →V→  (A, E, C)

1. Planner    (P): parse question → spatial program Π
2. Tool exec  (T): invoke frozen perception tools → observations O
3. Graph build(G): store observations in SpatialEvidenceGraph G
4. Executor   (R): compute spatial relations deterministically
5. Verifier   (V): check evidence completeness & consistency → decision

If REPLAN: update plan and loop (up to max_tool_calls).
If ABSTAIN: return a "cannot reliably answer" response.

Paper reference: Section 3 — full pipeline, Equations (1)–(24)
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from .executor import DeterministicExecutor
from .planner  import MedSpacePlanner
from .spatial_graph import (
    EntityNode,
    EvidenceType,
    SpatialEvidenceGraph,
    normalize_anatomical_coords,
)
from .tools    import PerceptionTool, build_tools
from .verifier import EvidenceVerifier, VerifierDecision, VerificationResult


# ---------------------------------------------------------------------------
# Agent state
# ---------------------------------------------------------------------------

@dataclass
class AgentState:
    """
    S_t = (Q, Π_t, O_t, G_t, B_t)   (Eq. 2)
    """
    question         : str
    plan             : Dict                              # Π_t
    observations     : List[Dict] = field(default_factory=list)   # O_t
    graph            : SpatialEvidenceGraph = field(default_factory=SpatialEvidenceGraph)
    budget_remaining : int = 8                           # B_t
    step             : int = 0


# ---------------------------------------------------------------------------
# Agent output
# ---------------------------------------------------------------------------

@dataclass
class AgentOutput:
    """
    Y = (A, E, Π, H, C, D)   (Eq. 23)
    """
    answer              : str
    evidence_summary    : str
    plan                : Dict
    tool_history        : List[Dict]
    confidence          : float
    decision            : VerifierDecision
    graph               : SpatialEvidenceGraph
    # Timing
    inference_latency_s : float = 0.0
    n_tool_calls        : int   = 0
    n_replan_steps      : int   = 0
    # [repro] extra bookkeeping for evaluation
    routed_direct       : bool  = False   # planner routed question to the VLM (no spatial evidence needed)
    forced_answer       : str   = ""      # answer that would be produced without abstention
    reasoning_result    : Any   = None
    n_llm_calls         : int   = 0
    direct_answer       : str   = ""      # [repro-v5] frozen-VLM answer without evidence
    evidence_answer     : str   = ""      # answer produced from the spatial evidence
    gated               : bool  = False   # final answer fell back to direct_answer


# ---------------------------------------------------------------------------
# MedSpaceAgent
# ---------------------------------------------------------------------------

class MedSpaceAgent:
    """
    Training-free tool-grounded agent for Medical VQA.

    Parameters
    ----------
    planner        : MedSpacePlanner
    tools          : dict of {tool_name: PerceptionTool}
    executor       : DeterministicExecutor
    verifier       : EvidenceVerifier
    max_tool_calls : int   — total tool-call budget (B_0)
    max_replan     : int   — maximum replanning iterations
    """

    ABSTAIN_RESPONSE = (
        "I cannot reliably determine the answer from the available evidence. "
        "The spatial relationships could not be verified with sufficient confidence."
    )

    def __init__(
        self,
        planner        : MedSpacePlanner,
        tools          : Dict[str, PerceptionTool],
        executor       : DeterministicExecutor,
        verifier       : EvidenceVerifier,
        max_tool_calls : int = 8,
        max_replan     : int = 3,
        exemplar_retriever = None,
        answer_gate: Optional[float] = None,
    ):
        self.planner        = planner
        self.tools          = tools
        self.executor       = executor
        self.verifier       = verifier
        self.max_tool_calls = max_tool_calls
        self.max_replan     = max_replan
        self.exemplar_retriever = exemplar_retriever
        self.answer_gate        = answer_gate
        self._last_ex           = ""

    # ── Main inference entry ─────────────────────────────────────────────────

    def answer(
        self,
        image: Image.Image,
        question: str,
        image_id: Optional[str] = None,
    ) -> AgentOutput:
        """
        [repro-v5] Evidence-gated answering. The spatial pipeline runs as in
        the paper; in addition the frozen VLM's direct answer is computed for
        tool-routed questions. If `answer_gate` is set, the evidence-based
        answer is used only when the verifier's evidence confidence C reaches
        the gate (and the verifier decided ANSWER); otherwise the direct answer
        is returned (instead of abstaining). The gate value is selected on the
        validation split.
        """
        out = self._answer_core(image, question, image_id)
        if out.routed_direct:
            out.direct_answer = out.evidence_answer = out.answer
            return out
        out.evidence_answer = out.answer if out.decision != VerifierDecision.ABSTAIN else out.forced_answer
        out.direct_answer = self.planner.direct_answer(question, image, exemplars=self._last_ex)
        out.n_llm_calls += 1
        if self.answer_gate is not None and (
            out.decision != VerifierDecision.ANSWER or out.confidence < self.answer_gate
        ):
            out.answer = out.direct_answer
            out.gated = True
        return out

    def _answer_core(
        self,
        image: Image.Image,
        question: str,
        image_id: Optional[str] = None,
    ) -> AgentOutput:
        """
        Full agent inference for one (image, question) pair.

        Returns AgentOutput containing the answer, evidence, confidence, etc.
        """
        t0           = time.perf_counter()
        tool_history = []
        n_replan     = 0
        llm_calls0   = getattr(self.planner, "n_llm_calls", 0)
        # [repro-v2] retrieved answer-format exemplars (same image excluded)
        ex = ""
        if self.exemplar_retriever is not None:
            ex = self.exemplar_retriever.format(
                self.exemplar_retriever.retrieve(question, exclude_img=image_id))
            if getattr(self.exemplar_retriever, "_vnames", None) is not None and image_id:
                # [repro-v4, opt-in] nearest-neighbour exemplars from visually similar images
                ex = self.exemplar_retriever.format_visual(
                    self.exemplar_retriever.retrieve_visual(question, image_id)) + ex
        self._last_ex = ex

        # ── Step 1: Parse question into spatial program ──────────────────
        program = self.planner.parse_question(question, image)
        state   = AgentState(
            question         = question,
            plan             = program,
            budget_remaining = self.max_tool_calls,
        )

        # ── Tool routing: questions that need no spatial evidence ────────
        # The planner marks questions about modality / plane / organ system /
        # presence of disease etc. with spatial_relation == "none". No spatial
        # program is executed for them; the frozen VLM answers directly
        # (Sec. 3.2: actions are only taken for missing *required* evidence).
        if program.get("spatial_relation", "none") in ("none", "", "unknown") \
                or not program.get("tool_calls"):
            ans = self.planner.direct_answer(question, image, exemplars=ex)
            return AgentOutput(
                answer              = ans,
                evidence_summary    = "",
                plan                = program,
                tool_history        = tool_history,
                confidence          = 0.5,
                decision            = VerifierDecision.ANSWER,
                graph               = state.graph,
                inference_latency_s = time.perf_counter() - t0,
                n_tool_calls        = 0,
                n_replan_steps      = 0,
                routed_direct       = True,
                forced_answer       = ans,
                n_llm_calls         = getattr(self.planner, "n_llm_calls", 0) - llm_calls0,
            )

        # ── Iterative perception + verification loop ─────────────────────
        for _ in range(self.max_replan + 1):
            # Execute tool calls from the current plan
            new_calls = self._execute_plan(state, image, tool_history)
            state.step       += 1
            state.budget_remaining -= new_calls

            # Run the deterministic executor on the graph
            self.executor.execute(state.graph)

            # Compute the reasoning result for the queried relation
            reasoning_result = self._compute_query_result(state)

            # Verify evidence
            vresult = self.verifier.verify(
                graph            = state.graph,
                required_evidence = program.get("required_evidence", []),
                reasoning_result  = reasoning_result,
            )

            # [repro-v3] Eq. 19: replanning is driven by F_t (missing,
            # conflicting or disputed evidence). With complete, consistent
            # evidence the agent answers instead of spending the budget on
            # redundant tool calls (which also polluted counting results).
            if vresult.decision == VerifierDecision.REPLAN and not (
                vresult.missing_evidence or vresult.conflicts or vresult.disputed_entities
            ) and vresult.confidence > self.verifier.threshold_low:
                vresult.decision = VerifierDecision.ANSWER

            if vresult.decision == VerifierDecision.ANSWER:
                break

            if vresult.decision == VerifierDecision.ABSTAIN:
                # For the "w/o abstention" analysis, record what the answer
                # generator would have said from the same evidence.
                forced = self.planner.generate_answer(
                    question=question, reasoning_result=reasoning_result,
                    evidence_summary=vresult.evidence_summary,
                    confidence=vresult.confidence, image=image, exemplars=ex,
                )
                return AgentOutput(
                    answer              = self.ABSTAIN_RESPONSE,
                    evidence_summary    = vresult.evidence_summary,
                    plan                = state.plan,
                    tool_history        = tool_history,
                    confidence          = vresult.confidence,
                    decision            = VerifierDecision.ABSTAIN,
                    graph               = state.graph,
                    inference_latency_s = time.perf_counter() - t0,
                    n_tool_calls        = sum(h["status"] == "success" for h in tool_history),
                    n_replan_steps      = n_replan,
                    forced_answer       = forced,
                    reasoning_result    = reasoning_result,
                    n_llm_calls         = getattr(self.planner, "n_llm_calls", 0) - llm_calls0,
                )

            # REPLAN
            if state.budget_remaining <= 0 or n_replan >= self.max_replan:
                # Budget exhausted → answer with current confidence
                break

            updated_plan = self.planner.replan(
                question         = question,
                current_evidence = state.graph.to_dict(),
                failures         = vresult.missing_evidence + vresult.conflicts,
                budget           = state.budget_remaining,
                image            = image,
            )
            # Merge new tool calls into the plan
            state.plan["tool_calls"] = updated_plan.get("tool_calls", [])
            n_replan += 1

        # [repro-fix] Paper Sec. 3.4 / Eq. 21: "critical missing evidence
        # prevents the system from generating a final answer" and C <= tau_low
        # -> ABSTAIN. The original code forced REPLAN whenever evidence was
        # missing and, once the budget ran out, answered anyway (even with no
        # localized entity at all). Apply the abstention rule after replanning.
        if vresult.decision == VerifierDecision.REPLAN and (
            (vresult.missing_evidence and vresult.completeness_conf < 0.5)
            or vresult.confidence <= self.verifier.threshold_low
        ):
            vresult.decision = VerifierDecision.ABSTAIN
            forced = self.planner.generate_answer(
                question=question, reasoning_result=reasoning_result,
                evidence_summary=vresult.evidence_summary,
                confidence=vresult.confidence, image=image, exemplars=ex,
            )
            return AgentOutput(
                answer              = self.ABSTAIN_RESPONSE,
                evidence_summary    = vresult.evidence_summary,
                plan                = program,
                tool_history        = tool_history,
                confidence          = vresult.confidence,
                decision            = VerifierDecision.ABSTAIN,
                graph               = state.graph,
                inference_latency_s = time.perf_counter() - t0,
                n_tool_calls        = sum(h["status"] == "success" for h in tool_history),
                n_replan_steps      = n_replan,
                forced_answer       = forced,
                reasoning_result    = reasoning_result,
                n_llm_calls         = getattr(self.planner, "n_llm_calls", 0) - llm_calls0,
            )

        # ── Step 5: Generate answer from verified evidence ───────────────
        if vresult.decision == VerifierDecision.ABSTAIN:
            final_answer = self.ABSTAIN_RESPONSE
        else:
            final_answer = self.planner.generate_answer(
                question          = question,
                reasoning_result  = reasoning_result,
                evidence_summary  = vresult.evidence_summary,
                confidence        = vresult.confidence,
                image             = image,
                exemplars         = ex,
            )

        # A REPLAN decision that exits the loop because the budget / replan
        # limit is exhausted is reported as ANSWER (answer with current
        # confidence), as in the original control flow.
        decision = VerifierDecision.ANSWER if vresult.decision == VerifierDecision.REPLAN \
            else vresult.decision
        return AgentOutput(
            answer              = final_answer,
            evidence_summary    = vresult.evidence_summary,
            plan                = program,
            tool_history        = tool_history,
            confidence          = vresult.confidence,
            decision            = decision,
            graph               = state.graph,
            inference_latency_s = time.perf_counter() - t0,
            n_tool_calls        = sum(h["status"] == "success" for h in tool_history),
            n_replan_steps      = n_replan,
            forced_answer       = final_answer,
            reasoning_result    = reasoning_result,
            n_llm_calls         = getattr(self.planner, "n_llm_calls", 0) - llm_calls0,
        )

    # ── Tool execution ───────────────────────────────────────────────────────

    def _execute_plan(
        self,
        state: AgentState,
        image: Image.Image,
        tool_history: List[Dict],
    ) -> int:
        """
        Execute all tool calls in state.plan["tool_calls"].
        Stores EntityNodes in the graph and logs to tool_history.
        Returns the number of tool calls made.
        """
        calls_made = 0
        tool_calls = state.plan.get("tool_calls", [])

        for call in tool_calls:
            if state.budget_remaining - calls_made <= 0:
                break

            tool_name = call.get("tool", "")
            query     = call.get("query", "")
            entity    = call.get("entity", query)

            tool = self.tools.get(tool_name)
            if tool is None:
                tool_history.append({
                    "tool": tool_name, "query": query,
                    "status": "skipped", "reason": "tool not available",
                })
                continue

            try:
                nodes = tool.run(image, query)
            except Exception as e:
                tool_history.append({
                    "tool": tool_name, "query": query,
                    "status": "error", "reason": str(e),
                })
                continue

            # Validate and store observations
            valid_nodes = [n for n in nodes if self._validate_node(n)]
            for node in valid_nodes:
                # Rename category to the canonical entity name from the program
                node.category = entity
                state.graph.add_entity(node)

            tool_history.append({
                "tool"       : tool_name,
                "query"      : query,
                "entity"     : entity,
                "n_detections": len(valid_nodes),
                "status"     : "success",
            })
            calls_made += 1

        return calls_made

    # ── Query execution ──────────────────────────────────────────────────────

    def _compute_query_result(self, state: AgentState) -> Optional[Dict]:
        """
        Compute the final spatial relation value for the queried pair.
        Returns a dict with the relation result, or None if entities missing.
        """
        program  = state.plan
        targets  = program.get("target_entities", [])
        refs     = program.get("reference_entities", [])
        relation = program.get("spatial_relation", "")

        if not targets:
            return None

        # Find target entity in the graph
        target_nodes = state.graph.find_by_category(targets[0])
        if not target_nodes:
            return None

        # [repro-v3] size comparison ("which is bigger, kidney or liver?"):
        # previously routed to the distance operator, which returned d = 0.
        import re as _re
        size_q = bool(_re.search(r"\b(bigger|larger|smaller|largest|smallest|size)\b",
                                 state.question.lower()))
        if relation in ("comparison", "size", "size_comparison") and size_q:
            cands = list(targets) + [r for r in refs if r not in targets]
            if len(cands) >= 2:
                n1 = state.graph.find_by_category(cands[0])
                n2 = state.graph.find_by_category(cands[1])
                if n1 and n2:
                    pick = lambda ns: max(ns, key=lambda n: n.confidence)
                    return self.executor.compute_query(
                        state.graph, "size", pick(n1).entity_id, pick(n2).entity_id)
            return None

        # For comparison queries: compare multiple targets against one reference
        if relation in ("comparison", "closer", "farther", "distance") and len(refs) > 0:
            ref_nodes = state.graph.find_by_category(refs[0])
            if not ref_nodes:
                return None

            # If there are multiple targets, compare them
            if len(targets) >= 2:
                t2_nodes = state.graph.find_by_category(targets[1])
                if t2_nodes:
                    r1 = self.executor.compute_query(
                        state.graph, "distance", target_nodes[0].entity_id,
                        ref_nodes[0].entity_id,
                    )
                    r2 = self.executor.compute_query(
                        state.graph, "distance", t2_nodes[0].entity_id,
                        ref_nodes[0].entity_id,
                    )
                    if r1 and r2:
                        d1 = r1["value"]["normalized"]
                        d2 = r2["value"]["normalized"]
                        closer = targets[0] if d1 < d2 else targets[1]
                        return {
                            "relation": "comparison",
                            "value"   : {"closer": closer, "d1": d1, "d2": d2},
                            "confidence": min(r1["confidence"], r2["confidence"]),
                        }

            return self.executor.compute_query(
                state.graph, relation,
                target_nodes[0].entity_id,
                ref_nodes[0].entity_id if ref_nodes else target_nodes[0].entity_id,
            )

        # Single-entity queries (location, laterality, containment, overlap, direction)
        if refs:
            ref_nodes = state.graph.find_by_category(refs[0])
            ref_id    = ref_nodes[0].entity_id if ref_nodes else target_nodes[0].entity_id
        else:
            ref_id = target_nodes[0].entity_id

        return self.executor.compute_query(
            state.graph, relation,
            target_nodes[0].entity_id,
            ref_id,
        )

    # ── Validation ───────────────────────────────────────────────────────────

    @staticmethod
    def _validate_node(node: EntityNode) -> bool:
        """
        Reject malformed tool outputs:
          - no bbox and no mask
          - bbox with zero or negative area
          - confidence below minimum threshold
        """
        if node.bbox is None and node.mask is None:
            # [repro-fix] image-level observations (orientation / view) carry
            # no region but are valid evidence; the original check discarded
            # every orientation_analyzer output.
            return node.category.startswith("image_orientation") and node.confidence > 0
        if node.bbox is not None:
            x1, y1, x2, y2 = node.bbox
            if x2 <= x1 or y2 <= y1:
                return False
        if node.confidence <= 0:
            return False
        return True


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def build_agent(cfg: Dict) -> MedSpaceAgent:
    """
    Build a fully configured MedSpaceAgent from a config dict.

    Args:
        cfg: parsed YAML config (see configs/config.yaml)

    Returns:
        MedSpaceAgent instance
    """
    model_cfg   = cfg.get("model", {})
    tool_cfg    = cfg.get("tools", {})
    graph_cfg   = cfg.get("graph", {})
    exec_cfg    = cfg.get("executor", {})
    verify_cfg  = cfg.get("verifier", {})

    planner = MedSpacePlanner(
        model_name_or_path = model_cfg.get("planner_model", "Qwen/Qwen2.5-VL-7B-Instruct"),
        device             = cfg.get("experiment", {}).get("device", "cuda"),
        trainable          = model_cfg.get("trainable", False),
        lora_config        = model_cfg.get("lora", {}),
        load_in_8bit       = model_cfg.get("load_in_8bit", False),
        load_in_4bit       = model_cfg.get("load_in_4bit", False),
        max_memory         = model_cfg.get("max_memory"),
    )
    # [repro-v8] order-debiased constrained decoding for explicit choice questions
    planner.constrained_choice = bool(model_cfg.get("constrained_choice", False))
    # [repro-v9] LoRA answer adapter (null = frozen, training-free)
    planner.answer_adapter = model_cfg.get("answer_adapter")

    # Build tools (exclude non-tool keys like max_tool_calls)
    tool_only_cfg = {
        k: v for k, v in tool_cfg.items()
        if isinstance(v, dict) and "enabled" in v
    }
    tools = build_tools(tool_only_cfg)
    # [repro-v2] the frozen planner VLM doubles as a medical grounding model.
    # [repro-v6] optionally a *separate* frozen VLM is used for grounding
    # (dual-backbone: e.g. medical Lingshu planner + Qwen2.5-VL grounder).
    from .tools import set_vlm
    g_cfg = tool_cfg.get("vlm_grounder", {}) or {}
    if g_cfg.get("model_path"):
        grounder = MedSpacePlanner(
            model_name_or_path = g_cfg["model_path"],
            device             = g_cfg.get("device", cfg.get("experiment", {}).get("device", "cuda")),
        )
        set_vlm(grounder)
    else:
        set_vlm(planner)

    thresholds = graph_cfg.get("thresholds", {})
    executor = DeterministicExecutor(
        threshold_inside = thresholds.get("inside", 0.70),
        threshold_near   = thresholds.get("near",   0.15),
        direction_margin = thresholds.get("direction_margin", 0.05),
        # [repro-fix] YAML parses "1e-6" (no decimal point) as a string
        epsilon          = float(graph_cfg.get("epsilon", 1e-6)),
    )

    verifier = EvidenceVerifier(
        weights             = verify_cfg.get("weights", {}),
        threshold_high      = verify_cfg.get("threshold_high", 0.75),
        threshold_low       = verify_cfg.get("threshold_low", 0.35),
        agreement_threshold = verify_cfg.get("agreement_threshold", 0.50),
    )

    return MedSpaceAgent(
        planner        = planner,
        tools          = tools,
        executor       = executor,
        verifier       = verifier,
        max_tool_calls = tool_cfg.get("max_tool_calls", 8),
        max_replan     = 3,
        exemplar_retriever = _build_retriever(cfg),
        answer_gate    = (float(verify_cfg["answer_gate"])
                          if verify_cfg.get("answer_gate") is not None else None),
    )


def _build_retriever(cfg: Dict):
    ex_cfg = cfg.get("exemplars", {}) or {}
    if not ex_cfg.get("enabled", False):
        return None
    from pathlib import Path
    from .exemplars import ExemplarRetriever
    root = Path(cfg["data"]["slake"]["root"])
    r = ExemplarRetriever(str(root / ex_cfg.get("source_file", "train.json")),
                          lang=cfg["data"]["slake"].get("lang", "en"),
                          k=int(ex_cfg.get("k", 8)))
    if ex_cfg.get("visual", False):      # [repro-v4] opt-in, report separately
        r.enable_visual(str(root / "imgs"))
    return r
