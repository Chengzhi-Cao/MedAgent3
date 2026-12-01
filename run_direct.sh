#!/bin/bash
# Direct-answer prediction, 1 GPU.
#   bash run_direct.sh vqarad                      (run on the current GPU node)
#   sbatch run_direct.sh pathvqa                   (submit to Slurm)
#   bash run_direct.sh slake --image x.jpg --question "..."
#SBATCH -p cscc-gpu-p
#SBATCH -q cscc-gpu-qos
#SBATCH -J predict_direct
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 12:00:00
#SBATCH --exclude=gpu-05,gpu-06,gpu-07
#SBATCH -o /nfs-stor/chengzhi.cao/predict_selectedv2/logs/v2_direct_%j.out
source /apps/local/anaconda3/etc/profile.d/conda.sh
conda activate /nfs-stor/chengzhi.cao/envs/medspace
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
cd /nfs-stor/chengzhi.cao/predict_selectedv2
M=$1; shift
python predict_direct.py --model $M "$@"
