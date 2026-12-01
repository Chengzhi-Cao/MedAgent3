#!/usr/bin/env python
"""
Direct-answer prediction with Lingshu-7B + one LoRA adapter from selected_models_20261127.
Same inference settings as the evaluation inside sft_lora.py (448x448 bicubic image,
prompt "<question>\nAnswer the question using a single word or phrase.", greedy,
max_new_tokens 24, batch 16 left-padded, bf16, normalized exact match).

Dataset mode (SLAKE-layout dir with <split>.json and imgs/):
    python predict_direct.py --model vqarad
    python predict_direct.py --model pathvqa --limit 200
    python predict_direct.py --adapter /path/to/adapter --data_dir /path/to/data --split test.json
Single question:
    python predict_direct.py --model slake --image img.jpg --question "Is the lung healthy?"
"""
import argparse, json, re, string, sys, time
from pathlib import Path

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
MODELS = HERE / "model"
DATA = Path("/nfs-stor/chengzhi.cao/MedSpaceAgent/data")
BASE = "/nfs-stor/chengzhi.cao/models/Lingshu-7B"

PRESETS = {   # adapter dir, default dataset dir, accuracy reported for it
    "vqarad":  (MODELS / "VQA-RAD/adapter", DATA / "VQA_RAD", "85.59"),
    "pathvqa": (MODELS / "PathVQA/adapter", DATA / "PathVQA", "76.84"),
    "pmcvqa":  (MODELS / "PMC-VQA/adapter", DATA / "PMC_VQA_mix40", "67.50"),
    "slake":   (MODELS / "SLAKE/adapter", DATA / "SLAKE", "direct-answer mode; 86.4 is the agent pipeline"),
}
PROMPT = "{question}\nAnswer the question using a single word or phrase."


def norm(t):
    t = str(t).lower().strip()
    t = re.sub(r"\b(a|an|the)\b", " ", t)
    t = re.sub("[%s]" % re.escape(string.punctuation), "", t)
    return re.sub(r"\s+", " ", t).strip()


def clean_answer(text):
    t = (text or "").strip().split("\n")[0].strip()
    t = re.sub(r"^(the\s+)?answer\s*(is|:)\s*", "", t, flags=re.I)
    t = re.sub(r"^a:\s*", "", t, flags=re.I)
    return t.strip().strip('"').strip("'").rstrip(".").strip()


def load_model(adapter, base):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from peft import PeftModel
    proc = AutoProcessor.from_pretrained(base)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base, torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model, str(adapter)).eval()
    print(f"[load] base {base}\n[load] adapter {adapter}", flush=True)
    return model, proc


@torch.no_grad()
def predict(model, proc, items, img_dir, bs=16):
    from qwen_vl_utils import process_vision_info
    proc.tokenizer.padding_side = "left"
    out, t0 = [], time.time()
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        msgs = [[{"role": "user", "content": [
            {"type": "image", "image": Image.open(Path(img_dir) / x["img_name"]).convert("RGB")
                .resize((448, 448), Image.BICUBIC)},
            {"type": "text", "text": PROMPT.format(question=x["question"])}]}] for x in chunk]
        txt = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        imgs = [process_vision_info(m)[0][0] for m in msgs]
        enc = proc(text=txt, images=imgs, padding=True, return_tensors="pt").to(model.device)
        gen = model.generate(**enc, max_new_tokens=24, do_sample=False)
        dec = proc.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        out += [clean_answer(p) for p in dec]
        print(f"[pred] {len(out)}/{len(items)}  {time.time() - t0:.0f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(PRESETS), help="one of the four selected adapters")
    ap.add_argument("--adapter", help="any LoRA adapter dir (overrides --model's adapter)")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--data_dir", help="SLAKE-layout dataset dir (default: preset's dataset)")
    ap.add_argument("--split", default="test.json")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (0 = all)")
    ap.add_argument("--keep_kg", action="store_true", help="keep SLAKE knowledge-graph questions (paper excludes them)")
    ap.add_argument("--image"); ap.add_argument("--question")
    ap.add_argument("--out", help="predictions JSONL (default outputs/<model>_<split>.jsonl)")
    ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()
    if not (a.model or a.adapter):
        ap.error("give --model or --adapter")
    adapter = Path(a.adapter) if a.adapter else PRESETS[a.model][0]
    model, proc = load_model(adapter, a.base)

    if a.image:   # single question
        if not a.question:
            ap.error("--image needs --question")
        img = Path(a.image).resolve()
        print("Answer:", predict(model, proc, [{"img_name": img.name, "question": a.question}], img.parent, 1)[0])
        return

    data_dir = Path(a.data_dir) if a.data_dir else PRESETS[a.model][1]
    items = json.load(open(data_dir / a.split, encoding="utf-8"))
    items = [x for x in items if x.get("q_lang", "en") == "en"]
    if not a.keep_kg:
        items = [x for x in items if x.get("base_type") != "kvqa"]
    if a.limit:
        items = items[:a.limit]
    print(f"[data] {data_dir / a.split}: {len(items)} questions", flush=True)
    preds = predict(model, proc, items, data_dir / "imgs", a.bs)

    name = a.model or adapter.parent.name
    out = Path(a.out) if a.out else HERE / "outputs" / f"{name}_{Path(a.split).stem}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    with open(out, "w", encoding="utf-8") as f:
        for x, p in zip(items, preds):
            ok = norm(p) == norm(x.get("answer", "")) if "answer" in x else None
            n_ok += bool(ok)
            f.write(json.dumps({"qid": x.get("qid"), "img_name": x["img_name"], "question": x["question"],
                                "ref": x.get("answer"), "pred": p, "correct": ok}, ensure_ascii=False) + "\n")
    if all("answer" in x for x in items):
        acc = n_ok / len(items)
        ref = PRESETS[a.model][2] if a.model and not a.limit and a.data_dir is None else "-"
        print(f"[result] accuracy {100 * acc:.2f}% ({n_ok}/{len(items)})   reported: {ref}")
        json.dump({"adapter": str(adapter), "data": str(data_dir / a.split), "n": len(items),
                   "accuracy": acc}, open(out.with_suffix(".metrics.json"), "w"), indent=1)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
