#!/bin/bash
# Score the agent predictions (paper protocol: English test, KG questions excluded, n=913).
source /apps/local/anaconda3/etc/profile.d/conda.sh; conda activate /nfs-stor/chengzhi.cao/envs/medspace
H=/nfs-stor/chengzhi.cao/predict_selectedv2
OUT=${OUT:-$H/outputs/agent_slake_${SPLIT:-test}}
cd $H/agent_code; python eval_slake_repro.py --pred_dir $OUT/agent --no_bert --gate 0.0 --out $OUT/agent/metrics.json
