#!/bin/bash
#SBATCH -J mixmatch_75_25
#SBATCH -p L40
#SBATCH -o out/mixmatch/mixmatch_75-%j.out
#SBATCH -e out/mixmatch/mixmatch_75-%j.err
#SBATCH -n 14
#SBATCH --gres=gpu:l40:2
#SBATCH --mail-type=end
#SBATCH --mail-user=1810828@tongji.edu.cn
module load cuda/11.8
module load miniconda3/24.1.2
source activate lan-pytorch
python3 mixmatch.py --c config/mixmatch/mixmatch_75_25.yaml