#!/bin/bash
#SBATCH -J fixmatch_10
#SBATCH -p A800
#SBATCH -o out/seed1/fixmatch/fixmatch_10-%j.out
#SBATCH -e out/seed1/fixmatch/fixmatch_10-%j.err
#SBATCH -n 12
#SBATCH --gres=gpu:a800:2
#SBATCH --mail-type=end
#SBATCH --mail-user=1810828@tongji.edu.cn
module load cuda/11.8
module load miniconda3/24.1.2
source activate lan-pytorch
python3 fixmatch.py --c config/seed1/fixmatch/fixmatch_10_90.yaml