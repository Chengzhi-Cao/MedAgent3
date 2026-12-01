#!/usr/bin/env python
"""
eval_slake_repro.py — compute MedSpaceAgent metrics on SLAKE from the JSONL
shards written by run_slake_repro.py.

Protocol (paper, Appendix B / C):
  * SLAKE English test split; knowledge-based (KG / kvqa) questions excluded
    (913 of 1061). Numbers on all 1061 questions are reported as well.
  * Primary metric: normalised exact-match accuracy (lower-case, punctuation
    and articles removed, synonym map). BERTScore as complementary metric.
  * Spatial accuracy on the Position subset (SLAKE has no released
    "manually verified spatial subset"), per relation type + macro average.
  * Agent metrics: PESR, TSR, ECR, coverage / selective risk / AURC,
    abstention rate, tool calls, replans, LLM calls, latency.

    python eval_slake_repro.py --pred_dir outputs/slake_repro/agent
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from evaluation.metrics import (normalize_answer, compute_bert_score, compute_aurc,
                                compute_coverage, compute_selective_risk)


def load(pred_dir):
    recs = {}
    for f in sorted(glob.glob(str(Path(pred_dir) / "*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            recs[r["qid"]] = r
    return list(recs.values())


def em(pred, ref):
    return normalize_answer(pred) == normalize_answer(ref)


def spatial_category(q: str) -> str:
    """Map a SLAKE Position question to the paper's spatial taxonomy."""
    q = q.lower()
    if re.search(r"\bhow many\b", q):
        return "counting"
    if re.search(r"\b(left|right|side|hemisphere)\b", q):
        return "laterality"
    if re.search(r"\b(above|below|under|beneath|relative|top of|bottom of)\b", q):
        return "direction"
    if re.search(r"\b(inside|within|contain)\b", q):
        return "containment"
    if re.search(r"\b(closer|larger|bigger|smaller|compare)\b", q):
        return "comparison"
    return "location"


def side_of(text: str):
    t = text.lower()
    l, r = bool(re.search(r"\bleft\b", t)), bool(re.search(r"\bright\b", t))
    return "left" if l and not r else "right" if r and not l else None


def acc(rs, key="prediction"):
    return float(np.mean([em(r[key], r["reference"]) for r in rs])) if rs else float("nan")


def report(rs, name, bert=True):
    m = {"n": len(rs)}
    m["accuracy"] = acc(rs)
    m["accuracy_closed"] = acc([r for r in rs if r["answer_type"] == "CLOSED"])
    m["accuracy_open"]   = acc([r for r in rs if r["answer_type"] == "OPEN"])
    m["n_closed"] = sum(r["answer_type"] == "CLOSED" for r in rs)
    m["n_open"]   = sum(r["answer_type"] == "OPEN" for r in rs)
    # LLaVA-Med style open-ended recall (reference tokens contained in prediction)
    def recall(r):
        ref = set(normalize_answer(r["reference"]).split())
        pred = set(normalize_answer(r["prediction"]).split())
        return len(ref & pred) / max(len(ref), 1)
    m["open_recall"] = float(np.mean([recall(r) for r in rs if r["answer_type"] == "OPEN"]))
    # w/o abstention: answer that would have been produced from the same evidence
    m["accuracy_without_abstention"] = acc(rs, "forced_answer")
    if bert:
        preds = [normalize_answer(r["prediction"]) or "none" for r in rs]
        refs  = [normalize_answer(r["reference"]) or "none" for r in rs]
        m.update({k: v for k, v in compute_bert_score(preds, refs).items() if k == "bert_f1"})

    # spatial subset (Position questions)
    pos = [r for r in rs if r["content_type"] == "Position"]
    per = defaultdict(list)
    for r in pos:
        per[spatial_category(r["question"])].append(r)
    m["spatial"] = {k: {"n": len(v), "acc": acc(v)} for k, v in sorted(per.items())}
    m["spatial_acc_micro"] = acc(pos)
    m["spatial_acc_macro"] = float(np.mean([v["acc"] for v in m["spatial"].values()])) if per else float("nan")

    # per content type
    by_ct = defaultdict(list)
    for r in rs:
        by_ct[r["content_type"]].append(r)
    m["by_content_type"] = {k: {"n": len(v), "acc": acc(v)} for k, v in sorted(by_ct.items())}

    # agent behaviour
    dec = Counter(r["decision"] for r in rs)
    m["decisions"] = dict(dec)
    m["abstain_rate"]  = dec.get("ABSTAIN", 0) / len(rs)
    m["routed_direct_rate"] = float(np.mean([bool(r.get("routed_direct")) for r in rs]))
    tool_rs = [r for r in rs if not r.get("routed_direct") and r["decision"] != "ERROR"]
    m["n_tool_questions"] = len(tool_rs)
    m["accuracy_tool_questions"] = acc(tool_rs)
    m["accuracy_routed_questions"] = acc([r for r in rs if r.get("routed_direct")])
    m["pesr"] = float(np.mean([bool(r.get("program_executable")) for r in rs]))
    calls = [h for r in tool_rs for h in r.get("tool_history", []) if h.get("status") != "skipped"]
    m["tsr"] = float(np.mean([h.get("status") == "success" and h.get("n_detections", 0) > 0
                              for h in calls])) if calls else float("nan")
    def ecr_ok(r):
        req = [x.lower() for x in (r.get("plan") or {}).get("required_evidence", []) or []]
        got = [e["category"].lower() for e in r.get("entities", [])]
        return all(any(q in g for g in got) for q in req)
    m["ecr"] = float(np.mean([ecr_ok(r) for r in tool_rs])) if tool_rs else float("nan")
    # AEC on laterality-type answers: side claimed in the answer vs. side computed by executor
    aec = []
    for r in tool_rs:
        rr = r.get("reasoning_result")
        if r["decision"] != "ANSWER" or not isinstance(rr, dict) or not isinstance(rr.get("value"), dict):
            continue
        h = rr["value"].get("horizontal")
        ex_side = {"image left": "left", "image right": "right"}.get(h)
        ans_side = side_of(r["prediction"])
        if ex_side and ans_side:
            aec.append(ex_side == ans_side)
    m["aec_laterality"] = float(np.mean(aec)) if aec else float("nan")
    m["n_aec"] = len(aec)
    confs   = [float(r.get("confidence", 0)) for r in tool_rs]
    correct = [em(r["forced_answer"], r["reference"]) for r in tool_rs]
    if tool_rs:
        m["aurc_tool_questions"] = compute_aurc(confs, correct)
        m["coverage@0.5"] = compute_coverage(confs, 0.5)
        m["risk@0.5"] = compute_selective_risk(confs, correct, 0.5)
    m["avg_tool_calls"]  = float(np.mean([r.get("n_tool_calls", 0) for r in rs]))
    m["avg_tool_calls_tool_questions"] = float(np.mean([r.get("n_tool_calls", 0) for r in tool_rs])) if tool_rs else 0
    m["avg_replans"]     = float(np.mean([r.get("n_replan_steps", 0) for r in rs]))
    m["avg_llm_calls"]   = float(np.mean([r.get("n_llm_calls", 0) for r in rs]))
    m["avg_latency_s"]   = float(np.mean([r.get("latency_s", 0) for r in rs]))
    m["errors"] = dec.get("ERROR", 0)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", default=str(ROOT / "outputs" / "slake_repro" / "agent"))
    ap.add_argument("--no_bert", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--gate", type=float, default=None,
                    help="[v5] evidence gate: tool questions use evidence_answer only if "
                         "decision==ANSWER and confidence>=gate, else direct_answer")
    ap.add_argument("--gate_sweep", action="store_true",
                    help="print accuracy for a range of gate values (use on VALIDATION only)")
    args = ap.parse_args()

    rs = load(args.pred_dir)
    def apply_gate(rs, g):
        for r in rs:
            if r.get("routed_direct") or "direct_answer" not in r:
                continue
            ok = r["decision"] == "ANSWER" and float(r.get("confidence", 0)) >= g
            r["prediction"] = r["evidence_answer"] if ok else r["direct_answer"]
            r["forced_answer"] = r["prediction"]
            r["decision"] = "ANSWER" if r["decision"] == "ABSTAIN" and not ok else r["decision"]
        return rs
    if args.gate_sweep:
        import copy
        base = [r for r in rs if r["base_type"] != "kvqa"]
        print("gate  acc(no-KG)  tool-acc")
        for g in [0.0, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 9.9]:
            x = apply_gate(copy.deepcopy(base), g)
            t_ = [r for r in x if not r.get("routed_direct")]
            print(f"{g:4.2f}  {acc(x):.4f}     {acc(t_):.4f}")
        return
    if args.gate is not None:
        rs = apply_gate(rs, args.gate)
    main_set = [r for r in rs if r["base_type"] != "kvqa"]
    res = {
        "paper_protocol_no_KG": report(main_set, "no_KG", bert=not args.no_bert),
        "all_english_test":     report(rs, "all", bert=not args.no_bert),
    }
    m = res["paper_protocol_no_KG"]
    print(f"\n==== MedSpaceAgent on SLAKE (EN test, KG excluded, n={m['n']}) ====")
    for k in ["accuracy", "bert_f1", "accuracy_closed", "accuracy_open", "open_recall",
              "spatial_acc_macro", "spatial_acc_micro", "accuracy_without_abstention",
              "abstain_rate", "routed_direct_rate", "accuracy_tool_questions",
              "accuracy_routed_questions", "aec_laterality", "pesr", "tsr", "ecr",
              "aurc_tool_questions", "avg_tool_calls", "avg_tool_calls_tool_questions",
              "avg_replans", "avg_llm_calls", "avg_latency_s", "errors"]:
        v = m.get(k)
        print(f"  {k:<32s} {v:.4f}" if isinstance(v, float) else f"  {k:<32s} {v}")
    print("  spatial:", json.dumps(m["spatial"]))
    print("  by content type:", json.dumps(m["by_content_type"]))
    print(f"  all 1061 EN: acc={res['all_english_test']['accuracy']:.4f}")
    out = args.out or str(Path(args.pred_dir) / "metrics.json")
    json.dump(res, open(out, "w"), indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
