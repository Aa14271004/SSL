#!/bin/bash
#SBATCH -J freematch_75
#SBATCH -p L40
#SBATCH -o out/seed2/freematch/freematch-%j.out
#SBATCH -e out/seed2/freematch/freematch-%j.err
#SBATCH -n 14
#SBATCH --gres=gpu:l40:2
#SBATCH --mail-type=end
#SBATCH --mail-user=1810828@tongji.edu.cn
module load cuda/11.8
module load miniconda3/24.1.2
source activate lan-pytorch
python3 freematch_entropy.py --c config/seed2/freematch_entropy/freematch_entropy_75_25.yaml