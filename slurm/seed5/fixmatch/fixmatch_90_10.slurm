#!/bin/bash
#SBATCH -J fixmatch_90
#SBATCH -p A800
#SBATCH -o out/seed5/fixmatch/fixmatch_90-%j.out
#SBATCH -e out/seed5/fixmatch/fixmatch_90-%j.err
#SBATCH -n 12
#SBATCH --gres=gpu:a800:2
#SBATCH --mail-type=end
#SBATCH --mail-user=1810828@tongji.edu.cn
module load cuda/11.8
module load miniconda3/24.1.2
source activate lan-pytorch
python3 fixmatch.py --c config/seed5/fixmatch/fixmatch_90_10.yaml