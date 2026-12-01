#!/usr/bin/env python
"""
run_slake_repro.py — SLAKE reproduction runner (sharded, resumable)

    # full MedSpaceAgent on shard 0 of 4
    python run_slake_repro.py --mode agent  --shard 0 --num_shards 4
    # Direct-VQA baseline with the same frozen Qwen2.5-VL-7B backbone
    python run_slake_repro.py --mode direct --shard 0 --num_shards 1

Writes one JSON line per question to
    outputs/slake_repro/<mode>/shard{k}of{n}.jsonl
All 1061 English test questions are run; KG (kvqa) questions are excluded
at evaluation time (see eval_slake_repro.py), as described in Appendix B.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def to_jsonable(x):
    import numpy as np
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist() if x.size <= 16 else f"<array {x.shape}>"
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if hasattr(x, "value") and not isinstance(x, (str, int, float)):
        return x.value
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["agent", "direct"], required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N questions of the shard")
    ap.add_argument("--output_dir", default=str(ROOT / "outputs" / "slake_repro"))
    ap.add_argument("--layout", choices=["single", "split"], default="single")
    ap.add_argument("--evidence_only", action="store_true",
                    help="[v10] run planning + tools + executor + verifier, skip answer generation "
                         "(used to build evidence-grounded SFT data on the TRAIN split)")
    ap.add_argument("--override", nargs="*", default=[],
                    help="config overrides, e.g. model.planner_model=/path tools.vlm_grounder.model_path=/path")
    args = ap.parse_args()

    import torch
    from data import build_dataset

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # [repro-v6] layouts: "single" = everything on one GPU; "split" = the
    # planner on cuda:0 (or sharded over both GPUs if model.device_map == auto),
    # perception tools and the optional separate VLM grounder on cuda:1.
    import torch as _t
    split = args.layout == "split" and _t.cuda.device_count() >= 2
    tool_dev = "cuda:1" if split else "cuda:0"
    cfg["experiment"]["device"] = "auto" if cfg["model"].get("device_map") == "auto" else "cuda:0"
    for t in cfg["tools"].values():
        if isinstance(t, dict) and "device" in t:
            t["device"] = tool_dev
    if isinstance(cfg["tools"].get("vlm_grounder"), dict):
        cfg["tools"]["vlm_grounder"]["device"] = tool_dev
    if args.override:
        for kv in args.override:
            k, v = kv.split("=", 1)
            node = cfg
            ks = k.split(".")
            for kk in ks[:-1]:
                node = node.setdefault(kk, {})
            node[ks[-1]] = yaml.safe_load(v)
    print("[run] planner:", cfg["model"]["planner_model"], "| grounder:",
          (cfg["tools"].get("vlm_grounder") or {}).get("model_path", "planner"),
          "| layout:", "split" if split else "single", flush=True)

    ds = build_dataset("slake", root=cfg["data"]["slake"]["root"], split=args.split,
                       image_size=tuple(cfg["data"]["image_size"]), lang="en")
    # keep the original SLAKE fields needed for evaluation
    raw = json.load(open(Path(cfg["data"]["slake"]["root"]) / ds.SPLIT_FILES[args.split]))
    raw = {e["qid"]: e for e in raw if e["q_lang"] == "en"}
    qids = list(raw.keys())
    assert len(qids) == len(ds.samples)

    idx = [i for i in range(len(ds)) if i % args.num_shards == args.shard]
    if args.limit:
        idx = idx[: args.limit]

    out_dir = Path(args.output_dir) / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"shard{args.shard}of{args.num_shards}.jsonl"
    done = set()
    if out_path.exists():
        for line in open(out_path):
            try:
                _r = json.loads(line)
                if _r.get("decision") != "ERROR":      # retry failed questions
                    done.add(_r["qid"])
            except Exception:
                pass
    todo = [i for i in idx if qids[i] not in done]
    print(f"[run] mode={args.mode} shard={args.shard}/{args.num_shards} "
          f"total={len(idx)} done={len(done)} todo={len(todo)} -> {out_path}", flush=True)

    if args.mode == "agent":
        from models import build_agent
        agent = build_agent(cfg)
        planner = agent.planner
        if args.evidence_only:
            planner.skip_answers = True
    else:
        from models import MedSpacePlanner
        planner = MedSpacePlanner(cfg["model"]["planner_model"], device="cuda:0")
        agent = None

    t_start = time.time()
    with open(out_path, "a", encoding="utf-8") as fout:
        for n, i in enumerate(todo):
            s = ds[i]
            e = raw[qids[i]]
            rec = {
                "qid": e["qid"], "img_name": e["img_name"], "question": e["question"],
                "reference": str(e["answer"]), "answer_type": e["answer_type"],
                "content_type": e["content_type"], "base_type": e["base_type"],
                "modality": e["modality"], "location": e["location"],
            }
            t0 = time.perf_counter()
            try:
                if agent is None:
                    rec["prediction"] = planner.direct_answer(s["question"], s["image"])
                    rec.update(decision="ANSWER", confidence=1.0, routed_direct=True,
                               forced_answer=rec["prediction"], n_tool_calls=0,
                               n_replan_steps=0, n_llm_calls=1, program_executable=True)
                else:
                    out = agent.answer(s["image"], s["question"], image_id=e["img_name"])
                    rec.update(
                        prediction=out.answer,
                        direct_answer=out.direct_answer,
                        evidence_answer=out.evidence_answer,
                        gated=out.gated,
                        forced_answer=out.forced_answer,
                        decision=out.decision.value,
                        confidence=round(float(out.confidence), 4),
                        routed_direct=out.routed_direct,
                        n_tool_calls=out.n_tool_calls,
                        n_replan_steps=out.n_replan_steps,
                        n_llm_calls=out.n_llm_calls,
                        program_executable=bool(out.plan.get("_program_valid", True)),
                        plan={k: out.plan.get(k) for k in
                              ("target_entities", "reference_entities", "spatial_relation",
                               "answer_type", "required_evidence", "tool_calls")},
                        tool_history=out.tool_history,
                        reasoning_result=to_jsonable(out.reasoning_result),
                        evidence_summary=out.evidence_summary,
                        entities=[{"category": n_.category, "tool": n_.source_tool,
                                   "conf": round(float(n_.confidence), 3),
                                   "bbox": to_jsonable(n_.bbox),
                                   "image_shape": to_jsonable(n_.image_shape)}
                                  for n_ in out.graph.entities()],
                    )
            except Exception as ex:
                traceback.print_exc()
                rec.update(prediction="", forced_answer="", decision="ERROR", confidence=0.0,
                           error=repr(ex), program_executable=False)
            rec["latency_s"] = round(time.perf_counter() - t0, 3)
            fout.write(json.dumps(to_jsonable(rec), ensure_ascii=False) + "\n")
            fout.flush()
            if (n + 1) % 10 == 0 or n == 0:
                el = time.time() - t_start
                print(f"[run] {n+1}/{len(todo)}  {el/(n+1):.1f}s/q  "
                      f"last: Q={rec['question']!r} ref={rec['reference']!r} "
                      f"pred={rec['prediction']!r} dec={rec['decision']}", flush=True)
    print(f"[run] finished in {(time.time()-t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
