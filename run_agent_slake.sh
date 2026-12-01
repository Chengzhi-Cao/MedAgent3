#!/bin/bash
# SLAKE best model through the full MedSpaceAgent pipeline (planner Lingshu-7B + answer adapter,
# grounder Qwen2.5-VL-7B, GroundingDINO / MedSAM tools, evidence graph, verifier; answer_gate 0.0).
# Exactly the settings of outputs/test_final_ft (test 86.4%). Needs 2 GPUs per shard.
#   bash run_agent_slake.sh                -> submits 2 shards with sbatch, ~30 min, then run eval_agent_slake.sh
#   bash run_agent_slake.sh local 0 1      -> run shard 0 of 1 on the current node (2 GPUs visible)
H=/nfs-stor/chengzhi.cao/predict_selectedv2
M=/nfs-stor/chengzhi.cao/models
SPLIT=${SPLIT:-test}; OUT=${OUT:-$H/outputs/agent_slake_$SPLIT}
ARGS="--mode agent --layout split --split $SPLIT --output_dir $OUT --override \
 model.planner_model=$M/Lingshu-7B tools.vlm_grounder.model_path=$M/Qwen2.5-VL-7B-Instruct \
 model.answer_adapter=$H/model/SLAKE/adapter \
 exemplars.enabled=false verifier.answer_gate=0.0 data.slake.root=/nfs-stor/chengzhi.cao/MedSpaceAgent/data/SLAKE"
if [ "$1" = "local" ]; then
  source /apps/local/anaconda3/etc/profile.d/conda.sh; conda activate /nfs-stor/chengzhi.cao/envs/medspace
  export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
  cd $H/agent_code; python run_slake_repro.py $ARGS --shard ${2:-0} --num_shards ${3:-1}
  exit
fi
mkdir -p $H/logs
for s in 0 1; do
  sbatch -p cscc-gpu-p -q cscc-gpu-qos -J agent_slake --exclude=gpu-05,gpu-06,gpu-07 --gres=gpu:2 -c 8 --mem=30G \
    -t 12:00:00 -o $H/logs/agent_slake_shard${s}_%j.out --wrap "bash $H/run_agent_slake.sh local $s 2"
done
