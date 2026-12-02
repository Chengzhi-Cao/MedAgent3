# MedAgent: reproducing results

This page contain all code and models to reproduce the following manuscript:
[MEDSPACEAGENT: TRAINING-FREE TOOL GROUNDED SPATIAL REASONING FOR MEDICAL VISUALQUESTIONANSWERING](https://openreview.net/forum?id=mViu5h9uNN)

Code for running the MedSpaceAgent pipeline.

- **Agent pipeline** — planner Lingshu-7B + SLAKE answer adapter (LoRA), grounder Qwen2.5-VL-7B, GroundingDINO / MedSAM / SAM tools, spatial evidence graph and verifier.
- **Direct answer** — Lingshu-7B + LoRA adapter answers the question in one pass, no tools.

## 1. Download the SLAKE dataset

Download SLAKE from the official site: <https://www.med-vqa.com/slake/>
(a mirror is also on Hugging Face: <https://huggingface.co/datasets/BoKelvin/SLAKE>).

Unzip it so the folder looks like this:

```
SLAKE/
├── imgs/              # one sub-folder per image, e.g. imgs/xmlab1/source.jpg
├── train.json
├── validation.json
└── test.json
```

Only English questions are used. Knowledge-graph (`kvqa`) questions are excluded at evaluation time, as in the paper.

## 2. Download the models

**Models:** [Google Drive](https://drive.google.com/drive/folders/1Kn8sBAiuM9H3zuPNgwSOChVD-16Uv1hr?usp=sharing)

Put them under `model/` so the SLAKE adapter ends up at `model/SLAKE/adapter/` (likewise `model/VQA-RAD/adapter`, `model/PathVQA/adapter`, `model/PMC-VQA/adapter` if you use those).

**Base models (Hugging Face)** — download into one models directory, e.g. `models/`:

| Folder name | Hugging Face repo | Used for |
|---|---|---|
| `Lingshu-7B` | `lingshu-medical-mllm/Lingshu-7B` | planner / answer model |
| `Qwen2.5-VL-7B-Instruct` | `Qwen/Qwen2.5-VL-7B-Instruct` | box grounding |
| `grounding-dino-base` | `IDEA-Research/grounding-dino-base` | detection tools |
| `medsam-vit-base` | `wanglab/medsam-vit-base` | anatomy segmentation |
| `sam-vit-huge` | `facebook/sam-vit-huge` | prompted segmentation |

```bash
huggingface-cli download lingshu-medical-mllm/Lingshu-7B --local-dir models/Lingshu-7B
# ...repeat for the other repos
```

The direct-answer mode only needs `Lingshu-7B` + the adapter.

## 3. Environment

Python 3.10, a CUDA GPU, and:

```bash
pip install torch torchvision transformers peft accelerate qwen-vl-utils pyyaml numpy pillow
pip install bert-score   # optional, only needed if you evaluate without --no_bert
```

## 4. Set your paths

The scripts contain absolute paths from our cluster. Before running, change them to your own:

- `run_agent_slake.sh` / `eval_agent_slake.sh`: `H` (this repo), `M` (models directory), `data.slake.root=...` (SLAKE folder), and the `conda activate` line.
- `run_direct.sh`: the `conda activate` line, the `cd` path and the `#SBATCH` options.
- `predict_direct.py`: `DATA` (dataset root) and `BASE` (path to `Lingshu-7B`) at the top of the file.
- `agent_code/configs/config.yaml`: the tool model paths under `tools:` (`grounding-dino-base`, `medsam-vit-base`, `sam-vit-huge`).

## 5. Run

### Agent pipeline on SLAKE (needs 2 GPUs per shard)

```bash
# on a node with 2 GPUs: run everything as one shard
bash run_agent_slake.sh local 0 1

# or on Slurm: submit 2 shards (edit the sbatch partition / qos first)
bash run_agent_slake.sh

# score the predictions -> <OUT>/agent/metrics.json
bash eval_agent_slake.sh
```

Use `SPLIT=val` to run on another split and `OUT=/some/dir` to change the output folder, e.g. `SPLIT=test OUT=outputs/my_run bash run_agent_slake.sh local 0 1`. Results are written as JSONL, one line per question, and runs can be resumed.

Equivalent direct call (from `agent_code/`):

```bash
python run_slake_repro.py --mode agent --layout split --split test --output_dir outputs/agent_slake_test \
  --override model.planner_model=models/Lingshu-7B \
             tools.vlm_grounder.model_path=models/Qwen2.5-VL-7B-Instruct \
             model.answer_adapter=../model/SLAKE/adapter \
             exemplars.enabled=false verifier.answer_gate=0.0 \
             data.slake.root=/path/to/SLAKE
python eval_slake_repro.py --pred_dir outputs/agent_slake_test/agent --no_bert --gate 0.0 \
  --out outputs/agent_slake_test/agent/metrics.json
```

### Direct answer (1 GPU)

```bash
# whole test set; accuracy is printed and saved to outputs/slake_test.metrics.json
python predict_direct.py --model slake --data_dir /path/to/SLAKE

# quick check on the first 200 questions
python predict_direct.py --model slake --data_dir /path/to/SLAKE --limit 200

# single image + question
python predict_direct.py --model slake --image img.jpg --question "Is the lung healthy?"
```

`run_direct.sh` wraps the same command for Slurm: `sbatch run_direct.sh slake`.

## Results

MedSpaceAgent reaches an accuracy of 86.4% on SLAKE, 84.1% on VQA-RAD, 75.8% on PathVQA and 67.5% on PMC-VQA.

## License

See [LICENSE](LICENSE).
