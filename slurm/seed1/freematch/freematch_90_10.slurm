#!/bin/bash
#SBATCH -J freematch_90
#SBATCH -p A800
#SBATCH -o out/seed1/freematch/freematch-%j.out
#SBATCH -e out/seed1/freematch/freematch-%j.err
#SBATCH -n 12
#SBATCH --gres=gpu:a800:2
#SBATCH --mail-type=end
#SBATCH --mail-user=1810828@tongji.edu.cn
module load cuda/11.8
module load miniconda3/24.1.2
source activate lan-pytorch
python3 freematch_entropy.py --c config/seed1/freematch_entropy/freematch_entropy_90_10.yaml